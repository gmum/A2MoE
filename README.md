<p align="center">
  <img src="assets/banner.png"
       width="100%"
       alt="A²MoE — NeurIPS 2026">
</p>

![visitors](https://visitor-badge.laobi.icu/badge?page_id=gmum/A2MoE&left_color=%2363C7E6&right_color=%23CEE75F)
[![GitHub stars](https://img.shields.io/github/stars/gmum/A2MoE.svg?style=social)](https://github.com/gmum/A2MoE/stargazers)
[![Cite](https://img.shields.io/badge/Cite-This%20Repo-blue)](https://arxiv.org/html/2611.10960v1)

## Overview

A²MoE brings anatomical information into the visual encoder during 3D medical vision-language pre-training. Its **Histogram Representation Router (HRR)** combines visual context with a predicted organ-composition histogram to weight the experts for each 3D crop. Its **Organ-Query Multi-Scale Projector (OQMSP)** uses shared organ queries across four encoder scales to produce organ-level embeddings for alignment with report findings. 


## 📄 Paper

<b>Anatomy-Activated Mixture-of-Experts for 3D Medical Vision-Language Pre-training</b> <br/>

[Szymon Płotka](https://scholar.google.com/citations?user=g9sWRN0AAAAJ)<sup>1</sup>\, [Gizem Mert](https://scholar.google.com/citations?user=tTPBMfsAAAAJ)<sup>2,3,4</sup>, [Pedro R. A. S. Bassi](https://scholar.google.com/citations?user=NftgL6gAAAAJ)<sup>5,6,7</sup>, [Wenxuan Li](https://scholar.google.com/citations?user=tpNZM2YAAAAJ)<sup>5,6,7</sup>, [Zongwei Zhou](https://scholar.google.com/citations?user=JVOeczAAAAAJ)<sup>5</sup>, Anna Marcinkiewicz<sup>8</sup>, Wiktoria Romańczyk<sup>9</sup>, Jarosław B. Ćwikła<sup>10</sup>, [Łukasz Struski](https://scholar.google.com/citations?user=_lWKf3UAAAAJ)<sup>1</sup>, [Ewa Szczurek](https://scholar.google.com/citations?user=hltmGf0AAAAJ)<sup>2,4,11,12</sup>, [Jacek Tabor](https://scholar.google.com/citations?user=zSKYziUAAAAJ)<sup>1</sup>, [Arkadiusz Sitek](https://scholar.google.com/citations?user=3QheHgMAAAAJ)<sup>6,7</sup><br/>
<sup>1</sup>Jagiellonian University, <sup>2</sup>Helmholtz Munich, <sup>3</sup>Technical University of Munich, <sup>4</sup>Munich Center for Machine Learning, <sup>5</sup>Johns Hopkins University, <sup>6</sup>Massachusetts General Hospital, <sup>7</sup>Harvard Medical School, <sup>8</sup>National Medical Institute of the Ministry of the Interior and Administration, <sup>9</sup>Medical University of Białystok, <sup>10</sup>GAMMED, <sup>11</sup>University of Warsaw, <sup>12</sup>LMU Munich<br/>
Advances in Neural Information Processing Systems (NeurIPS) 2026 <br/><br/>
<a href='https://arxiv.org/abs/2611.10960'><img src='https://img.shields.io/badge/Paper-PDF-purple'></a>

## 📊 Datasets

For training and evaluation of our method, we used both publicly and in-house datasets, respectively. 
The publicly available and can be accessed through the provided sources.

| Dataset | Contents                                                                            | Access |
| --- |-------------------------------------------------------------------------------------| --- |
| **CancerVerse** | Longitudinal CT, radiology reports, and tumor annotations for multicancer screening | [Dataset](https://huggingface.co/datasets/BodyMaps/CancerVerse) · [Paper](https://papers.miccai.org/miccai-2026/0148-Paper0562.html) |
| **Merlin** | CT scans and radiology reports                                                      | [Dataset](https://stanfordaimi.azurewebsites.net/datasets/60b9c7ff-877b-48ce-96c3-0194c8205c40) · [Paper](https://www.nature.com/articles/s41586-026-10181-8) |
| **Merlin Plus** | Tumor masks and longitudinal metadata extending the Merlin CT and report dataset    | [Dataset](https://huggingface.co/datasets/AbdomenAtlas/MerlinPlus) · [Project](https://github.com/MrGiovanni/MerlinPlus) · [Paper](https://papers.miccai.org/miccai-2026/0651-Paper4063.html) |

## 🎓 Citation

If you use our work, please cite the following paper:

```bibtex
@inproceedings{plotka2026a2moe,
  title     = {Anatomy-Activated Mixture-of-Experts for {3D} Medical Vision-Language Pre-training},
  author    = {P{\l}otka, Szymon and Mert, Gizem and Bassi, Pedro R. A. S. and Li, Wenxuan
               and Zhou, Zongwei and Marcinkiewicz, Anna and Roma{\'n}czyk, Wiktoria
               and {\'C}wik{\l}a, Jaros{\l}aw B. and Struski, {\L}ukasz
               and Szczurek, Ewa and Tabor, Jacek and Sitek, Arkadiusz},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

If you use the datasets, please cite the following papers:


```bibtex
@inproceedings{li2026cancerverse,
  title={Cancerverse: A fully open longitudinal and multimodal dataset for multicancer screening},
  author={Li, Wenxuan and Bassi, Pedro RAS and Zhou, Xinze and Wasserthal, Jakob and Hamamci, Ibrahim E and Er, Sezgin and Menze, Bjoern and Akan, Gulhan E and P{\l}otka, Szymon and Prz{\k{a}}do, Jakub and others},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={77--87},
  year={2026},
  organization={Springer}
}

@article{blankemeier2026merlin,
  title={Merlin: a computed tomography vision--language foundation model and dataset},
  author={Blankemeier, Louis and Kumar, Ashwin and Cohen, Joseph Paul and Liu, Jiaming and Liu, Longchao and Van Veen, Dave and Gardezi, Syed Jamal Safdar and Yu, Hongkun and Paschali, Magdalini and Chen, Zhihong and others},
  journal={Nature},
  volume={652},
  number={8112},
  pages={1318--1328},
  year={2026},
  publisher={Nature Publishing Group UK, London}
}

@inproceedings{bassi2026merlin,
  title={Merlin Plus: A Large-Scale, Multi-Cancer, Image-Mask-Report Dataset},
  author={Bassi, Pedro RAS and Li, Wenxuan and P{\l}otka, Szymon and Honjol, Ruby and Prz{\k{a}}do, Jakub and Zhou, Xinze and Wang, Kang and Yang, Yang and Jensen, Malte and Chaudhari, Akshay S and others},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={194--204},
  year={2026},
  organization={Springer}
}
```

<p align="center">
  <img src="assets/acknowledgments.png"
       width="100%"
       alt="Acknowledgments: NCN grant 2025/57/B/ST6/03100 and PLGrid computational grant PLG/2025/018792.">
</p>