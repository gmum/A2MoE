"""
Anatomy-Activated Mixture-of-Experts for 3D Medical Vision-Language Pre-training
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock

try:
    from mamba_ssm import Mamba as _CudaMamba
except ImportError as exc:
    _CudaMamba = None
    _MAMBA_IMPORT_ERROR = exc
else:
    _MAMBA_IMPORT_ERROR = None

_HAS_MAMBA_SSM = _CudaMamba is not None


class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        if _CudaMamba is None:
            raise ImportError("AAMoE requires a CUDA-enabled mamba_ssm installation.") from _MAMBA_IMPORT_ERROR
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = _CudaMamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

    def mamba_forward(self, x):
        if not x.is_cuda:
            raise RuntimeError("AAMoE Mamba layers require CUDA input tensors.")
        B, C = x.shape[:2]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x = self.norm(x)
        x = self.mamba(x)
        x = x.transpose(-1, -2).reshape(B, C, *img_dims)

        return x

    def forward(self, x):
        x_skip = x

        out_x_1 = self.mamba_forward(x)

        x_2 = rearrange(x, "b c d w h -> b c w d h")

        out_x_2 = self.mamba_forward(x_2)

        out_x_2 = rearrange(out_x_2, "b c w d h -> b c d w h")

        x_3 = rearrange(x, "b c d w h -> b c h w d")

        out_x_3 = self.mamba_forward(x_3)
        out_x_3 = rearrange(out_x_3, "b c h w d -> b c d w h")

        out = out_x_1 + out_x_2 + out_x_3

        out = out + x_skip

        return out


class MlpChannel(nn.Module):
    def __init__(self, hidden_size, mlp_dim, ):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


def organ_pair_valid_mask_from_label(
    label: torch.Tensor,
    num_classes: int,
    *,
    min_fraction: float = 0.001,
    background_index: int = 0,
) -> torch.Tensor:
    """Return a boolean [B, C-1] mask of sufficiently visible foreground classes.

    The mask selects organ-text pairs for training. OQMSP takes image features
    as input. Output columns follow label ID order with `background_index` omitted.
    """
    h = patch_class_histogram(label, num_classes)
    keep = h >= float(min_fraction)
    organ_ids = [i for i in range(num_classes) if i != background_index]
    return keep[:, organ_ids]


def oqmsp_symmetric_infonce_loss(
    visual_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    *,
    temperature: Union[float, torch.Tensor] = 0.07,
    mask_same_organ_negatives: bool = True,
) -> torch.Tensor:
    """Compute standalone symmetric InfoNCE over valid organ-text pairs.

    Visual and text embeddings have shape [B, O, D]. An optional boolean
    `valid_mask` of shape [B, O] selects pairs. Matched embeddings form the
    positives. `mask_same_organ_negatives` excludes other pairs of the same organ
    from the denominator. The within-organ report objective is trainer-side.
    """
    if visual_embeddings.shape != text_embeddings.shape:
        raise ValueError(
            "visual_embeddings and text_embeddings must have identical [B,O,D] "
            f"shape, got {tuple(visual_embeddings.shape)} vs {tuple(text_embeddings.shape)}"
        )
    if visual_embeddings.dim() != 3:
        raise ValueError("expected [B, O, D] embeddings")

    B, O, D = visual_embeddings.shape
    device = visual_embeddings.device
    if valid_mask is None:
        valid_mask = torch.ones(B, O, dtype=torch.bool, device=device)
    else:
        valid_mask = valid_mask.to(device=device, dtype=torch.bool)
        if valid_mask.shape != (B, O):
            raise ValueError(
                f"valid_mask must have shape {(B, O)}, got {tuple(valid_mask.shape)}"
            )

    flat_valid = valid_mask.reshape(-1)
    if int(flat_valid.sum()) <= 1:
        # Keep the zero loss connected to both embedding branches.
        return (visual_embeddings.sum() + text_embeddings.sum()) * 0.0

    v = F.normalize(visual_embeddings.reshape(B * O, D)[flat_valid], dim=-1)
    t = F.normalize(text_embeddings.reshape(B * O, D)[flat_valid], dim=-1)
    organ_ids = (
        torch.arange(O, device=device).view(1, O).expand(B, O).reshape(-1)[flat_valid]
    )

    if isinstance(temperature, torch.Tensor):
        tau = temperature.to(device=device, dtype=v.dtype).clamp_min(1e-4)
    else:
        tau = v.new_tensor(max(float(temperature), 1e-4))
    logits = torch.matmul(v, t.transpose(0, 1)) / tau
    n = logits.shape[0]
    target = torch.arange(n, device=device)

    if mask_same_organ_negatives:
        same = organ_ids[:, None].eq(organ_ids[None, :])
        eye = torch.eye(n, device=device, dtype=torch.bool)
        logits = logits.masked_fill(same & ~eye, torch.finfo(logits.dtype).min)

    loss_v2t = F.cross_entropy(logits, target)
    loss_t2v = F.cross_entropy(logits.transpose(0, 1), target)
    return 0.5 * (loss_v2t + loss_t2v)


class _OQMSPStageProjector(nn.Module):
    """Project stage features as [K, V] = LayerNorm(Flatten(Conv3D(X)))."""

    def __init__(self, in_channels: int, embed_dim: int, stride: int = 1):
        super().__init__()
        stride = max(1, int(stride))
        self.proj = nn.Conv3d(
            in_channels,
            2 * embed_dim,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm = nn.LayerNorm(2 * embed_dim)
        self.embed_dim = int(embed_dim)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int]]:
        kv_vol = self.proj(x)
        grid_shape = tuple(int(v) for v in kv_vol.shape[2:])
        kv = kv_vol.flatten(2).transpose(1, 2)
        kv = self.norm(kv)
        k, v = kv.split(self.embed_dim, dim=-1)
        return k, v, grid_shape


class _OQMSPAttentionBlock(nn.Module):
    """One OQMSP cross-attention block with a residual feed-forward network.

    In the default `full` mode, q = LayerNorm(Q + s), E = Q + MHA(q, K, V),
    and the output is L2Normalize(E + FFN(E)). The `none` and `gated`
    residual modes are ablations.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        dropout: float = 0.0,
        query_residual_mode: str = "full",
        query_gate_init: float = -4.0,
    ):
        super().__init__()
        mode = str(query_residual_mode).lower().strip()
        if mode not in ("none", "gated", "full"):
            raise ValueError(
                "query_residual_mode must be one of ('none','gated','full'), "
                f"got {query_residual_mode!r}"
            )
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"oqmsp_embed_dim ({embed_dim}) must be divisible by "
                f"oqmsp_num_heads ({num_heads})"
            )
        self.query_residual_mode = mode
        self.query_gate = (
            nn.Parameter(torch.tensor(float(query_gate_init))) if mode == "gated" else None
        )
        self.q_norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        hidden = max(embed_dim, int(round(embed_dim * ffn_ratio)))
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_with_stage: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        residual_q: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn = self.attn(
            self.q_norm(q_with_stage),
            k,
            v,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        # The attention residual uses the shared query before the stage embedding is added.
        q0 = q_with_stage if residual_q is None else residual_q
        if self.query_residual_mode == "full":
            e = q0 + attn_out
        elif self.query_residual_mode == "gated":
            e = attn_out + torch.sigmoid(self.query_gate) * q0
        else:
            e = attn_out
        residual_component = e - attn_out
        self.last_component_norms = (residual_component.detach().float().norm(dim=-1).mean(),
                                     attn_out.detach().float().norm(dim=-1).mean())
        e_hat = e + self.ffn(e)
        return F.normalize(e_hat, dim=-1), attn


class OrganQueryMultiScaleProjector(nn.Module):
    """Mask-free Organ-Query Multi-Scale Projector (OQMSP).

    Shared foreground-organ queries attend to the four MoE-refined encoder
    stages. Learned weights fuse the four stage embeddings. `stage_strides`
    set the spatial sampling resolution of the stage projections.

    The output contains fused and per-stage embeddings, stage weights, the
    contrastive temperature, and stage-consistency loss. Optional stage
    attention grids support external grounding and visualization. The fused
    attention grid is for visualization.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        num_organs: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        ffn_ratio: float = 4.0,
        dropout: float = 0.0,
        stage_strides: Sequence[int] = (4, 2, 1, 1),
        query_residual_mode: str = "full",
        query_gate_init: float = -4.0,
    ):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(f"OQMSP expects four encoder stages, got {len(in_channels)}")
        if len(stage_strides) != 4:
            raise ValueError(f"oqmsp_stage_strides must have length 4, got {stage_strides}")
        if num_organs <= 0:
            raise ValueError(f"num_organs must be > 0, got {num_organs}")

        self.num_organs = int(num_organs)
        self.embed_dim = int(embed_dim)
        self.num_stages = 4

        self.organ_queries = nn.Parameter(torch.empty(self.num_organs, self.embed_dim))
        self.stage_embeddings = nn.Parameter(torch.empty(self.num_stages, self.embed_dim))
        self.scale_logits = nn.Parameter(torch.zeros(self.num_stages))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.07)))

        self.kv_projectors = nn.ModuleList([
            _OQMSPStageProjector(int(c), self.embed_dim, int(stride))
            for c, stride in zip(in_channels, stage_strides)
        ])
        self.blocks = nn.ModuleList([
            _OQMSPAttentionBlock(
                self.embed_dim,
                int(num_heads),
                ffn_ratio=float(ffn_ratio),
                dropout=float(dropout),
                query_residual_mode=query_residual_mode,
                query_gate_init=float(query_gate_init),
            )
            for _ in range(self.num_stages)
        ])
        self.fusion_norm = nn.LayerNorm(self.embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.organ_queries, std=0.02)
        nn.init.normal_(self.stage_embeddings, std=0.02)
        nn.init.zeros_(self.scale_logits)

    @staticmethod
    def stage_consistency_loss(stage_embeddings: Sequence[torch.Tensor]) -> torch.Tensor:
        """Mean pairwise cosine distance across the four stage embeddings."""
        if len(stage_embeddings) < 2:
            return stage_embeddings[0].new_zeros(())
        losses = []
        for i in range(len(stage_embeddings)):
            for j in range(i + 1, len(stage_embeddings)):
                cos = F.cosine_similarity(
                    stage_embeddings[i], stage_embeddings[j], dim=-1
                )
                losses.append(1.0 - cos.mean())
        return torch.stack(losses).mean()

    def forward(
        self,
        features: Sequence[torch.Tensor],
        *,
        return_attention: bool = False,
    ) -> dict:
        if len(features) != self.num_stages:
            raise ValueError(
                f"OQMSP expects {self.num_stages} feature maps, got {len(features)}"
            )

        B = features[0].shape[0]
        base_q = self.organ_queries.unsqueeze(0).expand(B, -1, -1)
        stage_outs: List[torch.Tensor] = []
        attention_maps: List[torch.Tensor] = []
        attention_grids: List[torch.Tensor] = []

        for s, (feat, kv_proj, block) in enumerate(
            zip(features, self.kv_projectors, self.blocks)
        ):
            k, v, grid_shape = kv_proj(feat)
            q_with_stage = base_q + self.stage_embeddings[s].view(1, 1, -1)
            e, attn = block(
                q_with_stage,
                k,
                v,
                residual_q=base_q,
                return_attention=return_attention,
            )
            stage_outs.append(e)
            if return_attention and attn is not None:
                attention_maps.append(attn)
                attention_grids.append(attn.reshape(B, self.num_organs, *grid_shape))

        alpha = F.softmax(self.scale_logits, dim=0)
        fused = torch.stack(stage_outs, dim=0)
        fused = (alpha.view(self.num_stages, 1, 1, 1) * fused).sum(dim=0)
        fused = F.normalize(self.fusion_norm(fused), dim=-1)

        out = {
            "visual_embeddings": fused,
            "stage_embeddings": tuple(stage_outs),
            "stage_weights": alpha,
            "temperature": self.log_temperature.exp().clamp(1e-4, 1.0),
            "stage_consistency_loss": self.stage_consistency_loss(stage_outs),
        }
        if return_attention:
            out["attention_maps"] = tuple(attention_maps)
            out["attention_grids"] = tuple(attention_grids)
            # Fuse the attention grids for visualization.
            target_size = attention_grids[0].shape[-3:]
            resized = []
            for g in attention_grids:
                if g.shape[-3:] != target_size:
                    gg = F.interpolate(
                        g.reshape(B * self.num_organs, 1, *g.shape[-3:]),
                        size=target_size,
                        mode="trilinear",
                        align_corners=False,
                    ).reshape(B, self.num_organs, *target_size)
                else:
                    gg = g
                gg = gg.clamp_min(0)
                gg = gg / gg.flatten(2).sum(-1, keepdim=True).clamp_min(1e-8).view(B, self.num_organs, 1, 1, 1)
                resized.append(gg)
            fused_attn = torch.stack(resized, dim=0)
            fused_attn = (alpha.view(self.num_stages, 1, 1, 1, 1, 1) * fused_attn).sum(0)
            fused_attn = fused_attn / fused_attn.flatten(2).sum(-1, keepdim=True).clamp_min(1e-8).view(B, self.num_organs, 1, 1, 1)
            out["fused_attention_grid"] = fused_attn
        return out


def _class_presence_mask(
    active_class_ids: Sequence[torch.Tensor],
    num_classes: int,
    B: int,
    device: torch.device,
) -> torch.Tensor:
    """[B, num_classes] with 1.0 where class may be used; at least one 1 per row."""
    m = torch.zeros(B, num_classes, device=device)
    for b, ids in enumerate(active_class_ids):
        if not isinstance(ids, torch.Tensor):
            ids = torch.as_tensor(ids, device=device, dtype=torch.long)
        else:
            ids = ids.to(device=device, dtype=torch.long)
        ids = ids[(ids >= 0) & (ids < num_classes)].unique()
        if ids.numel() == 0:
            m[b, 0] = 1.0
        else:
            m[b, ids] = 1.0
    return m


def _masked_softmax_logits(logits: torch.Tensor, presence_mask: torch.Tensor) -> torch.Tensor:
    """Softmax only over allowed classes (anatomy-aware); rows sum to 1."""
    logits = logits.masked_fill(presence_mask == 0, float("-inf"))
    return F.softmax(logits, dim=-1)


def _unique_classes_per_sample(label: torch.Tensor) -> List[torch.Tensor]:
    """Return the unique label IDs in each [1, D, H, W] crop."""
    if label.dim() == 4:
        label = label.unsqueeze(1)
    B = label.shape[0]
    out: List[torch.Tensor] = []
    flat = label.view(B, -1)
    for b in range(B):
        u = torch.unique(flat[b])
        out.append(u.long())
    return out


def patch_class_histogram(label: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Return normalized voxel counts with shape [B, num_classes].

    Labels have shape [B, D, H, W] or [B, 1, D, H, W]. IDs are clamped to
    [0, num_classes - 1].
    """
    label = torch.as_tensor(label, dtype=torch.long)
    if label.dim() == 4:
        label = label.unsqueeze(1)
    B = label.shape[0]
    flat = label[:, 0].reshape(B, -1).long().clamp(0, num_classes - 1)
    oh = F.one_hot(flat, num_classes).float()
    hist = oh.sum(dim=1)
    return hist / hist.sum(dim=1, keepdim=True).clamp_min(1e-6)


ROUTING_HIST_MODES = (
    "mass",
    "fg_mass",
    "fg_presence",
    "fg_inv_sqrt",
    "fg_inv_mass",
)


def prepare_routing_histogram(
    h: torch.Tensor,
    mode: str = "fg_mass",
    *,
    bg_index: int = 0,
    presence_thresh: float = 0.02,
) -> torch.Tensor:
    """Transform a class-mass histogram for routing.

    `fg_mass` renormalizes foreground mass and uses the original histogram for
    all-background crops. `mass` uses the full histogram. `fg_presence`,
    `fg_inv_sqrt`, and `fg_inv_mass` are thresholded foreground alternatives.
    """
    mode = (mode or "fg_mass").lower().strip()
    if mode not in ROUTING_HIST_MODES:
        raise ValueError(
            f"routing hist mode must be one of {ROUTING_HIST_MODES}, got {mode!r}"
        )
    if mode == "mass":
        return h

    h_fg = h.clone()
    if 0 <= bg_index < h_fg.shape[-1]:
        h_fg[..., bg_index] = 0.0
    fg_sum = h_fg.sum(dim=-1, keepdim=True)
    has_fg = fg_sum.squeeze(-1) > 1e-6

    def _renorm_or_fallback(weights: torch.Tensor, has_w: torch.Tensor) -> torch.Tensor:
        w_sum = weights.sum(dim=-1, keepdim=True)
        return torch.where(
            has_w.unsqueeze(-1),
            weights / w_sum.clamp_min(1e-6),
            torch.where(
                has_fg.unsqueeze(-1),
                h_fg / fg_sum.clamp_min(1e-6),
                h,
            ),
        )

    if mode == "fg_presence":
        present = (h >= presence_thresh).to(dtype=h.dtype)
        if 0 <= bg_index < present.shape[-1]:
            present[..., bg_index] = 0.0
        p_sum = present.sum(dim=-1, keepdim=True)
        has_pres = p_sum.squeeze(-1) > 0
        return _renorm_or_fallback(present, has_pres)

    if mode in ("fg_inv_sqrt", "fg_inv_mass"):
        present = h >= presence_thresh
        if 0 <= bg_index < present.shape[-1]:
            present = present.clone()
            present[..., bg_index] = False
        m = h.clamp_min(0.0)
        m_eff = m.clamp_min(presence_thresh)
        if mode == "fg_inv_sqrt":
            w = torch.where(present, 1.0 / m_eff.sqrt(), torch.zeros_like(m))
        else:
            w = torch.where(present, 1.0 / m_eff, torch.zeros_like(m))
        has_w = present.any(dim=-1)
        return _renorm_or_fallback(w, has_w)

    return torch.where(
        has_fg.unsqueeze(-1),
        h_fg / fg_sum.clamp_min(1e-6),
        h,
    )


MOE_ROUTING_SCHEMES = ("soft", "sparse", "top_k")


def moe_routing_weights(
    logits: torch.Tensor,
    scheme: str,
    *,
    top_k: int = 2,
    temperature: float = 1.0,
    dim: int = -1,
) -> torch.Tensor:
    """Map router logits to expert weights with soft, top-k, or straight-through routing.

    Routing changes the weights. The mixture evaluates every expert.
    """
    scheme = scheme.lower().strip()
    t = max(float(temperature), 1e-6)
    scaled = logits / t

    if scheme == "soft":
        return F.softmax(scaled, dim=dim)

    if scheme == "top_k":
        k_dim = logits.shape[dim]
        k = min(max(1, int(top_k)), k_dim)
        if k >= k_dim:
            return F.softmax(scaled, dim=dim)
        _, top_i = torch.topk(scaled, k, dim=dim)
        masked = torch.full_like(scaled, float("-inf"))
        masked.scatter_(dim, top_i, scaled.gather(dim, top_i))
        return F.softmax(masked, dim=dim)

    if scheme == "sparse":
        soft = F.softmax(scaled, dim=dim)
        idx = soft.argmax(dim=dim)
        num_classes = logits.shape[dim]
        hard = F.one_hot(idx, num_classes=num_classes).to(
            dtype=logits.dtype, device=logits.device
        )
        return hard - soft.detach() + soft

    raise ValueError(
        f"Unknown moe_routing_scheme {scheme!r}; expected one of {MOE_ROUTING_SCHEMES}"
    )


class HistogramRepresentationRouter(nn.Module):
    """Combine visual and anatomy context, direct anatomy logits, and a structural prior.

    The prior is h @ softmax(A), where h is the routing histogram and A is the
    learned class-to-expert affinity matrix. A positive learned scale weights
    its contribution to the routing logits.
    """

    def __init__(
        self,
        visual_dim: int,
        hist_embed_dim: int,
        router_hidden_dim: int,
        num_experts: int,
        num_seg_classes: int,
        presence_fusion_weight: float = 2.0,
    ):
        super().__init__()
        self.log_lambda = nn.Parameter(
            torch.tensor(math.log(math.expm1(max(presence_fusion_weight, 1e-3))))
        )
        self.histogram_repr = nn.Sequential(
            nn.Linear(num_seg_classes, hist_embed_dim),
            nn.GELU(),
            nn.Linear(hist_embed_dim, hist_embed_dim),
        )
        fused = visual_dim + hist_embed_dim
        self.gate = nn.Sequential(
            nn.Linear(fused, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, num_experts),
        )
        self.anatomy_gate = nn.Sequential(
            nn.Linear(num_seg_classes, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, num_experts),
        )
        self.class_to_expert = nn.Parameter(torch.zeros(num_seg_classes, num_experts))
        self._init_affinity(num_seg_classes, num_experts)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def _init_affinity(self, C: int, K: int) -> None:
        with torch.no_grad():
            self.class_to_expert.zero_()
            for c in range(C):
                # Keep the background class's initial affinities uniform.
                if c == 0:
                    continue
                self.class_to_expert[c, c % K] = 4.0

    @property
    def presence_fusion_weight(self) -> float:
        return float(F.softplus(self.log_lambda).item())

    @presence_fusion_weight.setter
    def presence_fusion_weight(self, value: float) -> None:
        with torch.no_grad():
            self.log_lambda.copy_(
                torch.tensor(math.log(math.expm1(max(float(value), 1e-3))))
            )

    def anatomy_prior(self, h: torch.Tensor) -> torch.Tensor:
        """Soft expert prior p = h @ softmax(A) ∈ Δ^{K-1}."""
        affinity = F.softmax(self.class_to_expert, dim=-1)
        return torch.matmul(h, affinity)

    def forward(self, visual_ctx: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        hr = self.histogram_repr(h)
        z = torch.cat([visual_ctx, hr], dim=-1)
        vision_logits = self.gate(z)
        anatomy_logits = self.anatomy_gate(h)
        prior = self.anatomy_prior(h)
        lam = F.softplus(self.log_lambda)
        return vision_logits + anatomy_logits + lam * torch.log(prior + 1e-6)


class HistogramRepresentationMoE(nn.Module):
    """Apply a crop-level convex mixture of experts using anatomy-aware routing.

    Training can mix label-derived and predicted histograms. Inference uses
    predicted histograms unless labels are supplied for oracle evaluation.
    The trainer can select distribution supervision and attach a routing guard.
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int,
        num_seg_classes: int,
        num_experts: int,
        scale_idx: int,
        router_hidden_dim: int = 128,
        scale_emb_dim: int = 32,
        hist_embed_dim: int = 64,
        uniform_inference: bool = False,
        presence_fusion_weight: float = 2.0,
        routing_pool_mode: str = "avg",
        moe_routing_scheme: str = "soft",
        moe_top_k: int = 2,
        moe_routing_temperature: float = 0.7,
        hat_h_mix_prob: float = 0.5,
        route_align_weight: float = 0.5,
        routing_hist_mode: str = "fg_mass",
        moe_anti_collapse_weight: float = 0.1,
        route_peak_weight: float = 0.0,
        expert_balance_weight: float = 0.0,
        affinity_div_weight: float = 0.0,
        learnable_routing_temperature: bool = False,
    ):
        super().__init__()
        assert 0 <= scale_idx <= 3
        if routing_pool_mode not in ("avg", "avg_max"):
            raise ValueError(f"routing_pool_mode must be 'avg' or 'avg_max', got {routing_pool_mode!r}")
        rs = str(moe_routing_scheme).lower().strip()
        if rs not in MOE_ROUTING_SCHEMES:
            raise ValueError(
                f"moe_routing_scheme must be one of {MOE_ROUTING_SCHEMES}, got {moe_routing_scheme!r}"
            )
        hm = str(routing_hist_mode).lower().strip()
        if hm not in ROUTING_HIST_MODES:
            raise ValueError(
                f"routing_hist_mode must be one of {ROUTING_HIST_MODES}, got {routing_hist_mode!r}"
            )
        self.num_seg_classes = num_seg_classes
        self.num_experts = num_experts
        self.scale_idx = scale_idx
        self.uniform_inference = uniform_inference
        self.capture_routing_info = False
        self.routing_pool_mode = routing_pool_mode
        self.moe_routing_scheme = rs
        self.moe_top_k = int(moe_top_k)
        self.moe_routing_temperature = float(moe_routing_temperature)
        self.hat_h_mix_prob = float(hat_h_mix_prob)
        self.route_align_weight = float(route_align_weight)
        self.routing_hist_mode = hm
        self.moe_anti_collapse_weight = float(moe_anti_collapse_weight)
        self.route_peak_weight = float(route_peak_weight)
        self.expert_balance_weight = float(expert_balance_weight)
        self.affinity_div_weight = float(affinity_div_weight)
        self.learnable_routing_temperature = bool(learnable_routing_temperature)
        t0 = max(float(moe_routing_temperature), 1e-3)
        t_init = torch.tensor(math.log(math.expm1(t0)))
        if self.learnable_routing_temperature:
            self.log_routing_temperature = nn.Parameter(t_init)
        else:
            self.register_buffer("log_routing_temperature", t_init)

        self.pool_avg = nn.AdaptiveAvgPool3d(1)
        self.pool_max = (
            nn.AdaptiveMaxPool3d(1) if routing_pool_mode == "avg_max" else None
        )
        pool_out_dim = hidden_size * (2 if routing_pool_mode == "avg_max" else 1)
        visual_dim = pool_out_dim + scale_emb_dim

        self.scale_emb = nn.Embedding(4, scale_emb_dim)
        self.router = HistogramRepresentationRouter(
            visual_dim=visual_dim,
            hist_embed_dim=hist_embed_dim,
            router_hidden_dim=router_hidden_dim,
            num_experts=num_experts,
            num_seg_classes=num_seg_classes,
            presence_fusion_weight=presence_fusion_weight,
        )
        self.presence_head = nn.Sequential(
            nn.Linear(visual_dim, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, router_hidden_dim),
            nn.GELU(),
            nn.Linear(router_hidden_dim, num_seg_classes),
        )

        self.experts = nn.ModuleList(
            [MlpChannel(hidden_size, mlp_dim) for _ in range(num_experts)]
        )

    def _visual_context(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        device = x.device
        g_a = self.pool_avg(x).flatten(1).to(dtype=torch.float32, device=device)
        if self.pool_max is not None:
            g_m = self.pool_max(x).flatten(1).to(dtype=torch.float32, device=device)
            g = torch.cat([g_a, g_m], dim=-1)
        else:
            g = g_a
        s = self.scale_emb(
            torch.full((B,), self.scale_idx, device=device, dtype=torch.long)
        )
        return torch.cat([g, s], dim=-1)

    def _expert_mixture(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Combine dense expert feature maps using crop-level weights [B, K]."""
        B = x.shape[0]
        stacked = torch.stack([self.experts[k](x) for k in range(self.num_experts)], dim=0)
        w = weights.transpose(0, 1).view(self.num_experts, B, 1, 1, 1, 1)
        return (stacked * w).sum(0)

    def _to_routing_h(self, h: torch.Tensor) -> torch.Tensor:
        return prepare_routing_histogram(h, self.routing_hist_mode,
                                         presence_thresh=getattr(self, "routing_presence_threshold", .02))

    def _presence_losses(
        self, logits_pres: torch.Tensor, h_gt: torch.Tensor
    ) -> torch.Tensor:
        """Supervise predicted class mass with the configured histogram objective."""
        log_hat = F.log_softmax(logits_pres, dim=-1)
        h_hat = log_hat.exp()
        kl = F.kl_div(log_hat, h_gt.detach(), reduction="batchmean")

        h_fg = prepare_routing_histogram(h_gt.detach(), self.routing_hist_mode)
        hat_fg = prepare_routing_histogram(h_hat, self.routing_hist_mode)
        kl_fg = F.kl_div(torch.log(hat_fg.clamp_min(1e-8)), h_fg, reduction="batchmean")
        if getattr(self, "presence_objective", "legacy") == "distribution":
            target_fg = prepare_routing_histogram(h_gt.detach(), "fg_mass")
            predicted_fg = prepare_routing_histogram(h_hat, "fg_mass")
            return kl + F.kl_div(predicted_fg.clamp_min(1e-8).log(), target_fg, reduction="batchmean")

        present = (h_gt >= 0.02).float()
        if present.shape[-1] > 0:
            present = present.clone()
            present[..., 0] = 0.0
        bce = F.binary_cross_entropy_with_logits(logits_pres, present)

        h_for_dom = h_gt.detach().clone()
        h_for_dom[..., 0] = -1.0
        has_fg = h_for_dom.max(dim=-1).values > 0
        if bool(has_fg.any()):
            dom = h_for_dom.argmax(dim=-1)
            ce = F.cross_entropy(logits_pres[has_fg], dom[has_fg])
        else:
            ce = logits_pres.new_zeros(())
        return kl + kl_fg + bce + ce

    def _effective_routing_temperature(self) -> torch.Tensor:
        """Positive temperature; learnable if enabled (clamped to ≤ 1.5)."""
        if self.learnable_routing_temperature:
            t = F.softplus(self.log_routing_temperature) + 0.1
            return torch.clamp(t, max=1.5)
        return self.log_routing_temperature.new_tensor(self.moe_routing_temperature)

    def _adaptive_anti_collapse(self, weights: torch.Tensor) -> torch.Tensor:
        """Weight entropy penalties using crop, batch, and affinity statistics."""
        K = max(2, self.num_experts)
        log_k = math.log(K)
        w = weights.clamp_min(1e-8)
        ent = -(w * w.log()).sum(dim=-1).mean()
        flatness = (ent / log_k).clamp(0.0, 1.0)

        imp = weights.mean(dim=0).clamp_min(1e-8)
        usage_ent = -(imp * imp.log()).sum()
        usage_ok = (usage_ent / log_k).clamp(0.0, 1.0)

        peak_gate = torch.sigmoid((flatness - 0.85) * 20.0)
        peak_term = peak_gate * ent

        bal_gate = torch.sigmoid((0.75 - usage_ok) * 20.0)
        bal_term = bal_gate * (K * (imp * imp).sum())

        aff_term = weights.new_zeros(())
        if self.num_seg_classes > 1:
            aff = F.softmax(self.router.class_to_expert, dim=-1)
            aff_fg = aff[1:]
            pref = aff_fg.mean(dim=0).clamp_min(1e-8)
            pref_ent = -(pref * pref.log()).sum()
            aff_ok = (pref_ent / log_k).clamp(0.0, 1.0)
            aff_gate = torch.sigmoid((0.75 - aff_ok) * 20.0)
            af = aff_fg.clamp_min(1e-8)
            row_ent = -(af * af.log()).sum(dim=-1).mean()
            cos = torch.matmul(aff_fg, aff_fg.transpose(0, 1))
            n = cos.shape[0]
            eye = torch.eye(n, device=cos.device, dtype=cos.dtype)
            off = ((cos * (1.0 - eye)) ** 2).sum() / max(1, n * (n - 1))
            aff_term = aff_gate * (row_ent + off)

        return peak_term + bal_term + aff_term

    def _routing_regularizers(self, weights: torch.Tensor) -> torch.Tensor:
        """Compute the configured expert routing penalties."""
        reg = weights.new_zeros(())

        if self.moe_anti_collapse_weight > 0:
            reg = reg + self.moe_anti_collapse_weight * self._adaptive_anti_collapse(
                weights
            )

        w = weights.clamp_min(1e-8)
        if self.route_peak_weight > 0:
            ent = -(w * w.log()).sum(dim=-1).mean()
            reg = reg + self.route_peak_weight * ent

        if self.expert_balance_weight > 0:
            imp = weights.mean(dim=0)
            reg = reg + self.expert_balance_weight * (
                self.num_experts * (imp * imp).sum()
            )

        if self.affinity_div_weight > 0 and self.num_seg_classes > 1:
            aff = F.softmax(self.router.class_to_expert, dim=-1)
            aff_fg = aff[1:]
            af = aff_fg.clamp_min(1e-8)
            row_ent = -(af * af.log()).sum(dim=-1).mean()
            cos = torch.matmul(aff_fg, aff_fg.transpose(0, 1))
            n = cos.shape[0]
            eye = torch.eye(n, device=cos.device, dtype=cos.dtype)
            off = ((cos * (1.0 - eye)) ** 2).sum() / max(1, n * (n - 1))
            reg = reg + self.affinity_div_weight * (row_ent + off)

        return reg

    def forward(
        self,
        x: torch.Tensor,
        label_patch: Optional[torch.Tensor],
        return_presence_loss: bool,
        return_routing_info: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return_routing_info = return_routing_info or self.capture_routing_info
        visual_ctx = self._visual_context(x)

        if self.uniform_inference:
            stacked = torch.stack([e(x) for e in self.experts], dim=0)
            if return_routing_info:
                B = x.shape[0]
                w = torch.full(
                    (B, self.num_experts), 1.0 / self.num_experts,
                    device=x.device, dtype=x.dtype,
                )
                self.last_routing_info = {
                    "weights": w, "h": None, "visual_ctx": visual_ctx.detach(),
                    "routing_source": "uniform",
                }
            return stacked.mean(0), None

        logits_pres = self.presence_head(visual_ctx)
        h_hat = F.softmax(logits_pres, dim=-1)

        aux_loss: Optional[torch.Tensor] = None
        h_gt: Optional[torch.Tensor] = None

        if label_patch is not None:
            h_gt = patch_class_histogram(label_patch, self.num_seg_classes)
            # Use a detached prediction for routing. The auxiliary loss trains the histogram head.
            mix = getattr(self, "predicted_mix_probability", self.hat_h_mix_prob)
            if self.training and mix > 0:
                if getattr(self, "per_sample_histogram_mix", False):
                    choose = torch.rand(x.shape[0], 1, device=x.device) < mix
                    h_raw = torch.where(choose, h_hat.detach(), h_gt)
                    routing_source = "mixed_per_sample"
                else:
                    use_hat = torch.rand((), device=x.device) < mix
                    h_raw = h_hat.detach() if bool(use_hat) else h_gt
                    routing_source = "predicted_histogram" if bool(use_hat) else "label_histogram"
            else:
                h_raw = h_gt
                routing_source = "label_histogram"

            if return_presence_loss:
                aux_loss = self._presence_losses(logits_pres, h_gt)
        else:
            h_raw = h_hat.detach() if self.training else h_hat
            routing_source = "predicted_histogram"

        h_route = self._to_routing_h(h_raw)
        routing_mode = getattr(self, "routing_mode", "anatomy")
        shuffled_order = None
        if routing_mode == "shuffled":
            # Shuffle foreground classes independently per crop for this routing control.
            order = torch.rand(x.shape[0], h_route.shape[1] - 1, device=x.device).argsort(-1)
            shuffled_order = order
            h_route = torch.cat((h_route[:, :1], h_route[:, 1:].gather(1, order)), dim=1)
            routing_source = "shuffled_" + routing_source

        if routing_mode == "visual":
            empty = visual_ctx.new_zeros((x.shape[0], self.router.histogram_repr[-1].out_features))
            router_logits = self.router.gate(torch.cat((visual_ctx, empty), dim=-1))
            routing_source = "visual_only"
        else:
            router_logits = self.router(visual_ctx, h_route)
        if self.learnable_routing_temperature and self.training:
            t = self._effective_routing_temperature().to(
                dtype=router_logits.dtype, device=router_logits.device
            )
            weights = F.softmax(router_logits / t.clamp_min(1e-4), dim=-1)
            if self.moe_routing_scheme != "soft":
                weights = moe_routing_weights(
                    router_logits,
                    self.moe_routing_scheme,
                    top_k=self.moe_top_k,
                    temperature=float(t.detach().item()),
                    dim=-1,
                ) + (0.0 * t)
        else:
            weights = moe_routing_weights(
                router_logits,
                self.moe_routing_scheme,
                top_k=self.moe_top_k,
                temperature=self.moe_routing_temperature,
                dim=-1,
            )

        if routing_mode == "uniform":
            weights = torch.ones_like(weights) / self.num_experts
            routing_source = "uniform"

        self.last_routing_distillation = None
        distill_weight = getattr(self, "routing_distill_weight", 0.)
        if self.training and return_presence_loss and h_gt is not None and distill_weight > 0 and routing_mode not in ("visual", "uniform"):
            teacher_h = self._to_routing_h(h_gt.detach())
            student_h = self._to_routing_h(h_hat)
            if shuffled_order is not None:
                teacher_h = torch.cat((teacher_h[:, :1], teacher_h[:, 1:].gather(1, shuffled_order)), dim=1)
                student_h = torch.cat((student_h[:, :1], student_h[:, 1:].gather(1, shuffled_order)), dim=1)
            temperature = self._effective_routing_temperature().detach().float().clamp_min(1e-4)
            with torch.no_grad():
                teacher = F.softmax(self.router(visual_ctx.detach(), teacher_h).float() / temperature, dim=-1)
            student = F.log_softmax(self.router(visual_ctx, student_h).float() / temperature, dim=-1)
            distillation = F.kl_div(student, teacher, reduction="batchmean")
            self.last_routing_distillation = distillation.detach()
            aux_loss = (aux_loss if aux_loss is not None else x.new_zeros(())) + distill_weight * distillation

        # Match a detached routing prior using the corresponding anatomy control.
        if (
            return_presence_loss
            and h_gt is not None
            and self.route_align_weight > 0
            and self.training
            and routing_mode not in ("visual", "uniform")
        ):
            prior = self.router.anatomy_prior(
                h_route.detach() if routing_mode == "shuffled" else self._to_routing_h(h_gt.detach())
            ).detach().clamp_min(1e-6)
            align = (weights * (torch.log(weights.clamp_min(1e-6)) - torch.log(prior))).sum(-1).mean()
            aux_loss = (aux_loss if aux_loss is not None else x.new_zeros(())) + (
                self.route_align_weight * align
            )

        if return_presence_loss and self.training and (
            self.moe_anti_collapse_weight > 0
            or self.route_peak_weight > 0
            or self.expert_balance_weight > 0
            or self.affinity_div_weight > 0
        ):
            aux_loss = (aux_loss if aux_loss is not None else x.new_zeros(())) + (
                self._routing_regularizers(weights)
            )

        if self.training and return_presence_loss and hasattr(self, "routing_guard") and routing_mode != "uniform":
            target_h = h_route.detach() if routing_mode == "shuffled" or h_gt is None else self._to_routing_h(h_gt.detach())
            penalty = self.routing_guard(weights, target_h, self.router.class_to_expert,
                                         use_anatomy=routing_mode != "visual")
            aux_loss = (aux_loss if aux_loss is not None else x.new_zeros(())) + penalty

        out = self._expert_mixture(x, weights)

        if return_routing_info:
            self.last_routing_info = {
                "weights": weights.detach(),
                "h": h_route.detach(),
                "h_raw": h_raw.detach(),
                "h_hat": h_hat.detach(),
                "h_gt": h_gt.detach() if h_gt is not None else None,
                "router_logits": router_logits.detach(),
                "visual_ctx": visual_ctx.detach(),
                "routing_hist_mode": self.routing_hist_mode,
                "routing_source": routing_source,
                "routing_temperature": float(
                    self._effective_routing_temperature().detach().item()
                )
                if self.learnable_routing_temperature
                else self.moe_routing_temperature,
            }

        if not return_presence_loss:
            aux_loss = None
        return out, aux_loss


# Preserve the older name for downstream imports.
AnatomyAwareMoE = HistogramRepresentationMoE


def suggested_num_moe_experts(num_seg_classes: int, cap: int = 32) -> int:
    """Suggest approximately 4 * sqrt(num_seg_classes) experts within [8, cap]."""
    return int(max(8, min(cap, round(4.0 * math.sqrt(max(1, num_seg_classes))))))


class GSC(nn.Module):
    def __init__(self, in_channles) -> None:
        super().__init__()

        self.proj = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_channles)
        self.nonliner = nn.ReLU()

        self.proj2 = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(in_channles)
        self.nonliner2 = nn.ReLU()

        self.proj3 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(in_channles)
        self.nonliner3 = nn.ReLU()

        self.proj4 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(in_channles)
        self.nonliner4 = nn.ReLU()

    def forward(self, x):
        x_residual = x

        x1 = self.proj(x)
        x1 = self.norm(x1)
        x1 = self.nonliner(x1)

        x1 = self.proj2(x1)
        x1 = self.norm2(x1)
        x1 = self.nonliner2(x1)

        x2 = self.proj3(x)
        x2 = self.norm3(x2)
        x2 = self.nonliner3(x2)

        x = x1 + x2
        x = self.proj4(x)
        x = self.norm4(x)
        x = self.nonliner4(x)

        return x + x_residual


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y


class MambaEncoder(nn.Module):
    """Four-scale encoder with global spatial convolution and optional Mamba blocks.

    Mamba runs at the two coarsest scales by default. `mamba_all_stages` enables
    it at all scales. `moe_experts_per_stage` sets expert counts in fine-to-coarse
    order. An omitted tuple uses a uniform count across stages.
    """

    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3],
                 num_classes: int = 12, use_class_moe: bool = False,
                 use_learned_router: bool = True,
                 moe_router_hidden: int = 128,
                 moe_uniform_inference: bool = False,
                 moe_style: str = "representation",
                 num_seg_classes: Optional[int] = None,
                 num_moe_experts: Optional[int] = None,
                 moe_experts_per_stage: Optional[Tuple[int, int, int, int]] = None,
                 mamba_all_stages: bool = False,
                 moe_presence_fusion_weight: float = 1.0,
                 moe_routing_pool_mode: str = "avg",
                 moe_routing_scheme: str = "soft",
                 moe_top_k: int = 2,
                 moe_routing_temperature: float = 0.7,
                 hat_h_mix_prob: float = 0.5,
                 route_align_weight: float = 0.5,
                 moe_routing_hist_mode: str = "fg_mass",
                 moe_anti_collapse_weight: float = 0.1,
                 route_peak_weight: float = 0.0,
                 expert_balance_weight: float = 0.0,
                 affinity_div_weight: float = 0.0,
                 learnable_routing_temperature: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.use_class_moe = use_class_moe
        self.use_learned_router = use_learned_router
        self.moe_router_hidden = moe_router_hidden
        self.moe_uniform_inference = moe_uniform_inference
        self.moe_style = moe_style
        self.mamba_all_stages = bool(mamba_all_stages)
        c_hist = int(num_seg_classes) if num_seg_classes is not None else int(num_classes)
        self.num_seg_classes_hist = c_hist

        if moe_experts_per_stage is not None:
            mps = tuple(int(x) for x in moe_experts_per_stage)
            if len(mps) != 4:
                raise ValueError(f"moe_experts_per_stage must have length 4, got {mps}")
            self.moe_experts_per_stage: Tuple[int, int, int, int] = mps
            self.num_moe_experts = max(mps)
        else:
            self.moe_experts_per_stage = None
            if num_moe_experts is None:
                num_moe_experts = suggested_num_moe_experts(c_hist)
            self.num_moe_experts = int(num_moe_experts)

        self.moe_presence_fusion_weight = float(moe_presence_fusion_weight)
        self.moe_routing_pool_mode = str(moe_routing_pool_mode)
        self.moe_routing_scheme = str(moe_routing_scheme).lower().strip()
        self.moe_top_k = int(moe_top_k)
        self.moe_routing_temperature = float(moe_routing_temperature)
        self.hat_h_mix_prob = float(hat_h_mix_prob)
        self.route_align_weight = float(route_align_weight)
        self.moe_routing_hist_mode = str(moe_routing_hist_mode).lower().strip()
        self.moe_anti_collapse_weight = float(moe_anti_collapse_weight)
        self.route_peak_weight = float(route_peak_weight)
        self.expert_balance_weight = float(expert_balance_weight)
        self.affinity_div_weight = float(affinity_div_weight)
        self.learnable_routing_temperature = bool(learnable_routing_temperature)

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv3d(dims[0], dims[0], kernel_size=3, stride=2, padding=1),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.Conv3d(dims[i], dims[i + 1], kernel_size=3, stride=2, padding=1),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        self.gscs = nn.ModuleList()
        for i in range(4):
            gsc = nn.Sequential(
                *[GSC(dims[i]) for j in range(depths[i])]
            )
            use_mamba = self.mamba_all_stages or (i >= 2)
            stage = (
                nn.Sequential(*[MambaLayer(dim=dims[i]) for j in range(depths[i])])
                if use_mamba
                else None
            )
            self.stages.append(stage)
            self.gscs.append(gsc)

        self.out_indices = out_indices

        self.mlps = nn.ModuleList()
        for i_layer in range(4):
            layer = nn.InstanceNorm3d(dims[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)
            if use_class_moe:
                if moe_style == "representation":
                    k_stage = (
                        self.moe_experts_per_stage[i_layer]
                        if self.moe_experts_per_stage is not None
                        else self.num_moe_experts
                    )
                    self.mlps.append(
                        HistogramRepresentationMoE(
                            dims[i_layer],
                            2 * dims[i_layer],
                            num_seg_classes=c_hist,
                            num_experts=int(k_stage),
                            scale_idx=i_layer,
                            router_hidden_dim=moe_router_hidden,
                            uniform_inference=moe_uniform_inference,
                            presence_fusion_weight=moe_presence_fusion_weight,
                            routing_pool_mode=moe_routing_pool_mode,
                            moe_routing_scheme=moe_routing_scheme,
                            moe_top_k=moe_top_k,
                            moe_routing_temperature=moe_routing_temperature,
                            hat_h_mix_prob=hat_h_mix_prob,
                            route_align_weight=route_align_weight,
                            routing_hist_mode=moe_routing_hist_mode,
                            moe_anti_collapse_weight=moe_anti_collapse_weight,
                            route_peak_weight=route_peak_weight,
                            expert_balance_weight=expert_balance_weight,
                            affinity_div_weight=affinity_div_weight,
                            learnable_routing_temperature=learnable_routing_temperature,
                        )
                    )
            else:
                self.mlps.append(MlpChannel(dims[i_layer], 2 * dims[i_layer]))

    def forward_features(
        self,
        x: torch.Tensor,
        label_patch: Optional[torch.Tensor] = None,
        return_moe_presence_loss: bool = False,
    ) -> Union[Tuple[tuple, torch.Tensor], Tuple[tuple, None]]:
        active_ids: Optional[List[torch.Tensor]] = None
        if self.use_class_moe and self.moe_style != "representation" and label_patch is not None:
            active_ids = _unique_classes_per_sample(label_patch)

        outs = []
        moe_aux = x.new_zeros(())
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            if self.stages[i] is not None:
                x = self.stages[i](x)

            if i in self.out_indices:
                x_trunk = x
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x)
                if self.use_class_moe:
                    if self.moe_style == "representation":
                        x_out, layer_aux = self.mlps[i](
                            x_out,
                            label_patch,
                            return_presence_loss=return_moe_presence_loss,
                        )
                        if layer_aux is not None:
                            moe_aux = moe_aux + layer_aux
                    else:
                        x_out = self.mlps[i](x_out, active_class_ids=active_ids)
                else:
                    x_out = self.mlps[i](x_out)
                x_out = x_out + x_trunk
                outs.append(x_out)

        aux_out = moe_aux if self.use_class_moe and self.moe_style == "representation" else None
        if not return_moe_presence_loss:
            aux_out = None
        return tuple(outs), aux_out

    def forward(
        self,
        x: torch.Tensor,
        label_patch: Optional[torch.Tensor] = None,
        return_moe_presence_loss: bool = False,
    ):
        return self.forward_features(
            x, label_patch=label_patch, return_moe_presence_loss=return_moe_presence_loss
        )


class A2MoE(nn.Module):
    def __init__(
            self,
            in_chans=1,
            out_chans=13,
            depths=[2, 2, 2, 2],
            feat_size=[48, 96, 192, 384],
            drop_path_rate=0,
            layer_scale_init_value=1e-6,
            hidden_size: int = 768,
            norm_name="instance",
            conv_block: bool = True,
            res_block: bool = True,
            spatial_dims=3,
            num_moe_classes: int = 12,
            num_seg_classes: Optional[int] = None,
            num_moe_experts: Optional[int] = None,
            use_class_moe: bool = False,
            use_learned_router: bool = True,
            moe_router_hidden: int = 128,
            moe_uniform_inference: bool = False,
            moe_style: str = "representation",
            moe_presence_fusion_weight: float = 2.0,
            moe_routing_pool_mode: str = "avg_max",
            mamba_all_stages: bool = False,
            moe_experts_per_stage: Optional[Tuple[int, int, int, int]] = None,
            mamba_use_checkpoint: bool = False,
            moe_routing_scheme: str = "soft",
            moe_top_k: int = 2,
            moe_routing_temperature: float = 0.7,
            hat_h_mix_prob: float = 0.5,
            route_align_weight: float = 0.5,
            moe_routing_hist_mode: str = "fg_mass",
            moe_anti_collapse_weight: float = 0.1,
            route_peak_weight: float = 0.0,
            expert_balance_weight: float = 0.0,
            affinity_div_weight: float = 0.0,
            learnable_routing_temperature: bool = False,
            use_oqmsp: bool = True,
            oqmsp_embed_dim: int = 256,
            oqmsp_num_heads: int = 8,
            oqmsp_ffn_ratio: float = 4.0,
            oqmsp_dropout: float = 0.0,
            oqmsp_stage_strides: Tuple[int, int, int, int] = (4, 2, 1, 1),
            oqmsp_query_residual_mode: str = "full",
            oqmsp_query_gate_init: float = -4.0,
    ) -> None:
        super().__init__()
        self.mamba_use_checkpoint = bool(mamba_use_checkpoint)

        self.hidden_size = hidden_size
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.depths = depths
        self.drop_path_rate = drop_path_rate
        self.feat_size = feat_size
        self.layer_scale_init_value = layer_scale_init_value
        self.last_moe_presence_loss: Optional[torch.Tensor] = None
        self.last_oqmsp_output: Optional[dict] = None
        self.use_oqmsp = bool(use_oqmsp)

        self.spatial_dims = spatial_dims
        c_hist = int(num_seg_classes) if num_seg_classes is not None else int(out_chans)
        self.vit = MambaEncoder(
            in_chans,
            depths=depths,
            dims=feat_size,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
            num_classes=num_moe_classes,
            use_class_moe=use_class_moe,
            use_learned_router=use_learned_router,
            moe_router_hidden=moe_router_hidden,
            moe_uniform_inference=moe_uniform_inference,
            moe_style=moe_style,
            num_seg_classes=c_hist,
            num_moe_experts=num_moe_experts,
            moe_experts_per_stage=moe_experts_per_stage,
            mamba_all_stages=mamba_all_stages,
            moe_presence_fusion_weight=moe_presence_fusion_weight,
            moe_routing_pool_mode=moe_routing_pool_mode,
            moe_routing_scheme=moe_routing_scheme,
            moe_top_k=moe_top_k,
            moe_routing_temperature=moe_routing_temperature,
            hat_h_mix_prob=hat_h_mix_prob,
            route_align_weight=route_align_weight,
            moe_routing_hist_mode=moe_routing_hist_mode,
            moe_anti_collapse_weight=moe_anti_collapse_weight,
            route_peak_weight=route_peak_weight,
            expert_balance_weight=expert_balance_weight,
            affinity_div_weight=affinity_div_weight,
            learnable_routing_temperature=learnable_routing_temperature,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.in_chans,
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[1],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[2],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[3],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        self.encoder5 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.hidden_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.hidden_size,
            out_channels=self.feat_size[3],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.feat_size[2],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[1],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[0],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.out = UnetOutBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.out_chans,
        )

        # OQMSP reads the four encoder outputs and uses one query per foreground class.
        self.oqmsp: Optional[OrganQueryMultiScaleProjector]
        if self.use_oqmsp:
            self.oqmsp = OrganQueryMultiScaleProjector(
                in_channels=self.feat_size,
                num_organs=max(1, c_hist - 1),
                embed_dim=int(oqmsp_embed_dim),
                num_heads=int(oqmsp_num_heads),
                ffn_ratio=float(oqmsp_ffn_ratio),
                dropout=float(oqmsp_dropout),
                stage_strides=tuple(int(v) for v in oqmsp_stage_strides),
                query_residual_mode=oqmsp_query_residual_mode,
                query_gate_init=float(oqmsp_query_gate_init),
            )
        else:
            self.oqmsp = None

    def forward(
        self,
        x_in: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        return_moe_presence_loss: bool = False,
        return_oqmsp: bool = False,
        return_oqmsp_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """Return segmentation logits for a batch of 3D images [B, C, D, H, W].

        `label` can provide crop histograms for training or oracle evaluation.
        `return_moe_presence_loss` exposes the routing loss through
        `last_moe_presence_loss`. `return_oqmsp` also returns the projector
        output dictionary. `return_oqmsp_attention` includes the attention grids
        for grounding and visualization.
        """
        enc1 = self.encoder1(x_in)
        label_in = label
        if label_in is not None:
            label_in = torch.as_tensor(label_in, device=x_in.device, dtype=torch.long)
        outs, moe_aux = self.vit.forward_features(
            enc1,
            label_patch=label_in,
            return_moe_presence_loss=return_moe_presence_loss,
        )
        self.last_moe_presence_loss = moe_aux

        oqmsp_out: Optional[dict] = None
        if self.oqmsp is not None:
            oqmsp_out = self.oqmsp(
                outs,
                return_attention=bool(return_oqmsp_attention),
            )
        self.last_oqmsp_output = oqmsp_out

        x2 = outs[0]
        enc2 = self.encoder2(x2)
        x3 = outs[1]
        enc3 = self.encoder3(x3)
        x4 = outs[2]
        enc4 = self.encoder4(x4)
        enc_hidden = self.encoder5(outs[3])
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        dec_out = self.decoder1(dec0)
        seg_logits = self.out(dec_out)

        if return_oqmsp:
            if oqmsp_out is None:
                raise RuntimeError(
                    "return_oqmsp=True requires constructing A2MoE with use_oqmsp=True"
                )
            return seg_logits, oqmsp_out
        return seg_logits
