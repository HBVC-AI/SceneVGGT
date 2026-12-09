<div align="center">
  <h1>SceneVGGT: VGGT-based online 3D semantic SLAM for indoor scene understanding and navigation</h1>

  <p>
    <a href="https://ieeexplore.ieee.org/document/11630194">Paper</a>
  </p>

  <p>
    Anna Gelencsér-Horváth<sup>*</sup><sup>&dagger;</sup> ·
    Gergely Dinya<sup>*</sup> ·
    Péter Halász ·
    Dorka Erős ·
    Islam Muhammad Muqsit ·
    Kristóf Karacs
  </p>

  <p>
    <sup>*</sup> Equal contribution.
    <sup>&dagger;</sup> Corresponding author.
  </p>
</div>



**SceneVGGT** is a spatio-temporal 3D scene understanding framework that combines SLAM with semantic mapping for autonomous and assistive navigation.
It supports online, real-time processing of streamed data (e.g., from an iPhone Pro).
The pipeline's GPU memory usage remains approximately 17 GB, regardless of the input sequence length (with the window size adjusted to the available VRAM). 
SceneVGGT achieves competitive point-cloud performance on the ScanNet++ benchmark. Overall, SceneVGGT ensures robust semantic identification and is fast enough to support interactive assistive navigation.

## News
- **[2026/4/30] Paper accepted for the IEEE ICIP 2026 conference.**
- **[2026/2/13]** Paper released on [arXiv](https://arxiv.org/abs/2602.15899).
- **[2026/2/12]** Code release.

## Overview

SceneVGGT enables temporally coherent 3D semantic mapping by lifting 2D instance masks into 3D and tracking instances with the VGGT tracking head. Persistent object identities + timestamps provide computationally efficient, temporally consistent change detection, while floor-plane projection of object locations supports downstream assistive navigation—including a proof-of-concept navigation module.


### 3D semantic SLAM and navigation from Streaming Inputs
<p align="center">
  <img src="assets/lab.gif" width="45%" />
  <img src="assets/change.gif" width="45%" />
</p>

> [!IMPORTANT]
> **The window size is NOT the input sequence length.**
> GPU memory usage is independent of the total sequence length.
> **Adjust the window size and the number of keyframes to your available VRAM.**
>
> We recommend a window size of **10 frames with 3–10 keyframes**.
> With 10 frames and 10 keyframes, SLAM requires approximately **15 GB VRAM**, and the full semantic pipeline requires approximately **17 GB VRAM**.
> GPUs with more VRAM than 24/32 GB may accommodate larger window sizes and respectively also more keyframes.
### Installation

1. Clone SceneVGGT
```bash
git clone git@github.com:HBVC-AI/SceneVGGT.git
cd SceneGGT
```
2. Create conda environment
```bash
conda create -n scenevggt python=3.10
conda activate SceneVGGT 
```

3. Install requirements
```bash
pip install -r requirements.txt
```

### Download Checkpoints
Please download VGG-T model from [here](https://huggingface.co/facebook/VGGT-1B/blob/main/model.pt).


### Evaluation codes
See eval_7scenes_icip.sh and eval_icip folder for the pose evaluation codes. 

## Citation

If you find this project helpful, please consider citing the following paper:
```

@INPROCEEDINGS{scenevggticip,
  author = {Gelencsér-Horváth*, Anna and Dinya*, Gergely and Erős, Dorka Boglárka and Halász, Péter and Islam, Muhammad Muqsit and Karacs, Kristóf},
  booktitle = {2026 IEEE International Conference on Image Processing (ICIP)},
  title = {SceneVGGT: VGGT-Based Online 3D Semantic SLAM for Indoor Scene Understanding and Navigation},
  year = {2026},
  usera = {5},
  pages = {1--6},
  doi = {10.1109/ICIP61757.2026.11630194},
  note = {\emph{*Equal contribution.}}
}
```
