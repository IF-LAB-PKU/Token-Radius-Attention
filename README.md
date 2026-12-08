<h1 align="center">Token Radius Attention for Efficient Video Generation</h1>

<p align="center"><strong>Training-free, token-adaptive sparse attention for video diffusion transformers</strong></p>

<p align="center">
  Jiayu Chen<sup>*</sup>, Zhikun Jiang<sup>*</sup>, Maoliang Li, Jiayi Luo, Jiawei Yang,<br>
  Zihao Zheng, Hengyi Zhang, Guojie Luo, and Xiang Chen<br>
  <sub><sup>*</sup> Equal contribution</sub>
</p>

<p align="center">
  <img alt="Accepted at AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-5B45B0">
  <a href="https://arxiv.org/abs/2608.02504"><img alt="arXiv paper 2608.02504" src="https://img.shields.io/badge/arXiv-2608.02504-B31B1B"></a>
  <a href="https://arxiv.org/pdf/2608.02504"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF-2563EB"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache%202.0-2E7D32"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#supported-models">Supported Models</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- **December 2026** · Token Radius Attention was accepted at **AAAI 2027**.

## Overview

**Token Radius Attention (TRA)** uses each query token’s attention entropy to determine how much of the video it attends to. TRA gathers entropy during dense warm-up, uses a calibrated lookup table to assign query-specific spatial radii, and applies temporal decay to narrow the attention window across frames. A CUDA kernel builds the block-sparse masks, and FlashInfer executes sparse attention during the remaining denoising steps.

<p align="center">
  <img src="https://jiayu-chen03.github.io/images/token_radius_attention.png" alt="Overview of Token Radius Attention and its entropy-guided attention masks" width="860">
</p>

| End-to-end speedup | Dense attention interactions retained | Evaluated model families |
| :---: | :---: | :--- |
| **1.56–2.05×** | **9–19%** | Wan2.1, Wan2.2, HunyuanVideo |

Results are reported across seven text-to-video and image-to-video configurations. See the [paper](https://arxiv.org/abs/2608.02504) for the evaluation setup and generation quality comparisons.

## Installation

**Reference setup** · Linux · Python 3.12 · NVIDIA H200 · PyTorch 2.5.1 with CUDA 12.4. A CUDA toolkit with `nvcc` is required to build the extensions. Set `CUDA_HOME` if your toolkit is outside the default location.

```bash
git clone https://github.com/IF-LAB-PKU/Token-Radius-Attention.git
cd Token-Radius-Attention
```

Run the following from the repository root in a fresh Python environment.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install setuptools wheel packaging ninja psutil
python -m pip install -r requirements.txt
FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip install --no-build-isolation \
  'git+https://github.com/jurky123/flash-attn_entropy.git@ef5d3d18f1408073bb570569b782e730ab622afa'
python -m pip install --no-build-isolation ./tra/mask_kernel
python -c 'from flash_attn.flash_attn_interface import flash_attn_func_with_entropy; from tra.mask_kernel import is_available; assert is_available(), "CUDA mask kernel unavailable"'
```

The pinned FlashAttention fork supplies the fused entropy operator. The CUDA mask extension builds against the local Python, PyTorch, and GPU architecture. Model weights can come from Hugging Face or a local Diffusers checkpoint.

## Quick Start

> [!IMPORTANT]
> Supply a calibration lookup table for the selected model and token grid with `--lut`. The current source release requires a separately supplied table. Replace the example LUT paths with your own.

### Text-to-video · Wan2.1

This example uses Wan2.1-T2V-1.3B at 720p and 81 frames.

```bash
python wan_t2v_inference.py \
  --model_id Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --prompt "A sailboat passing under a stone bridge" \
  --lut /path/to/wan13_lut.py --seed 300 --output_file outputs/sailboat.mp4
```

### Image-to-video · Wan2.2

```bash
python wan_22_i2v_inference.py --lut /path/to/wan22_i2v_lut.py --image_path input.jpg \
  --prompt "The camera slowly moves closer" --output_file outputs/camera.mp4
```

Each launcher runs on a single GPU and writes one MP4. Image-to-video crops the input to the requested aspect ratio before resizing. Wan exports at 16 fps and HunyuanVideo at 24 fps.

<details>
<summary>Calibration format and inference options</summary>

The [calibration loader](tra/calibration.py) reads literal Python arrays. A single-stage table uses `ENTROPY_EDGES` and `ENTROPY_RADII`. Two-stage calibration also uses `ENTROPY_KRATIO`, `KRATIO_EDGES`, and `KRATIO_RADII`.

| Option | Purpose |
| --- | --- |
| `--num_inference_steps` | Total denoising steps |
| `--dense_timesteps` | Initial denoising steps that use dense attention |
| `--dense_layers` | Number of initial transformer layers that stay dense |
| `--radius_scale` | Scale the calibrated radii |
| `--decay_factor` | Control how the attention window narrows across frames |
| `--use_model_offload` | Move pipeline components between CPU and GPU to reduce GPU memory use |

Run any launcher with `--help` for its full list of options.

</details>

## Supported Models

| Model | Text-to-video | Image-to-video |
| --- | --- | --- |
| Wan2.1 | [`wan_t2v_inference.py`](wan_t2v_inference.py) | [`wan_i2v_inference.py`](wan_i2v_inference.py) |
| Wan2.2 A14B | [`wan_22_t2v_inference.py`](wan_22_t2v_inference.py) | [`wan_22_i2v_inference.py`](wan_22_i2v_inference.py) |
| HunyuanVideo | [`hunyuan_t2v_inference.py`](hunyuan_t2v_inference.py) | [`hunyuan_i2v_inference.py`](hunyuan_i2v_inference.py) |

## Citation

```bibtex
@inproceedings{chen2027tokenradiusattention,
  title     = {Token Radius Attention for Efficient Video Generation},
  author    = {Chen, Jiayu and Jiang, Zhikun and Li, Maoliang and Luo, Jiayi
               and Yang, Jiawei and Zheng, Zihao and Zhang, Hengyi
               and Luo, Guojie and Chen, Xiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and Acknowledgments

The code is released under the [Apache 2.0 License](LICENSE).

The model adapters use Hugging Face Diffusers, including adapted HunyuanVideo forward methods. The FlashInfer plan optimization in [`tra/attn_mask/flashinfer_patch.py`](tra/attn_mask/flashinfer_patch.py) is from [Sparse-VideoGen](https://github.com/svg-project/Sparse-VideoGen/tree/f0abc563a0b6d3ccc0e718fd1fb892d8ed92c77e). Third-party license texts are included in [`licenses/`](licenses/).
