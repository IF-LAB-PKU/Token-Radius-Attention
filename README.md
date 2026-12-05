# Token-Radius-Attention

Token-Radius-Attention (TRA) uses token entropy to select spatial attention radii during video diffusion. It collects entropy during dense attention, maps it to radii with a model-specific lookup table, and uses a CUDA mask builder and FlashInfer for the sparse steps.

## Installation

The reference environment uses Linux, Python 3.12, an NVIDIA H200, PyTorch 2.5.1 with CUDA 12.4, and a CUDA toolkit with `nvcc`. Run these commands from the repository root in a fresh environment. Set `CUDA_HOME` if your toolkit is outside the default location.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install setuptools wheel packaging ninja psutil
python -m pip install -r requirements.txt
FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip install --no-build-isolation \
  'git+https://github.com/jurky123/flash-attn_entropy.git@ef5d3d18f1408073bb570569b782e730ab622afa'
python -m pip install --no-build-isolation ./tra/mask_kernel
python -c 'from flash_attn.flash_attn_interface import flash_attn_func_with_entropy; from tra.mask_kernel import is_available; assert is_available(), "CUDA mask kernel unavailable"'
```

The pinned FlashAttention fork supplies the fused entropy operator. The CUDA mask extension is built for the local Python, PyTorch and GPU architecture. Model weights are loaded from Hugging Face or a local Diffusers checkpoint.

## Generate a video

This source release requires a separately supplied calibration file for the chosen model and token grid. Pass its path with `--lut`. The loader reads literal Python arrays named `ENTROPY_EDGES` and `ENTROPY_RADII`, plus `ENTROPY_KRATIO`, `KRATIO_EDGES` and `KRATIO_RADII` for two-stage calibration. The example uses the 1.3B checkpoint and the calibrated 720 × 1280, 81-frame geometry.

```bash
python wan_t2v_inference.py \
  --model_id Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --prompt "A sailboat passing under a stone bridge" \
  --lut /path/to/wan13_lut.py --seed 300 --output_file outputs/sailboat.mp4
```

| Model | Text-to-video entry point | Image-to-video entry point |
|---|---|---|
| Wan2.1 | `wan_t2v_inference.py` | `wan_i2v_inference.py` |
| Wan2.2 A14B | `wan_22_t2v_inference.py` | `wan_22_i2v_inference.py` |
| HunyuanVideo | `hunyuan_t2v_inference.py` | `hunyuan_i2v_inference.py` |

```bash
python wan_22_i2v_inference.py --lut /path/to/wan22_i2v_lut.py --image_path input.jpg \
  --prompt "The camera slowly moves closer" --output_file outputs/camera.mp4
```

Each entry point accepts `--help`. The single-GPU launchers generate one MP4. Image-to-video crops the input to the requested output aspect ratio before resizing. Wan exports at 16 fps and HunyuanVideo at 24 fps.

- `--num_inference_steps`, `--dense_timesteps`, and `--dense_layers` control the step count, dense prefix, and number of layers that stay dense.
- `--radius_scale` scales the calibrated radii. `--decay_factor` controls the attention window across frames.
- `--use_model_offload` moves pipeline components between CPU and GPU to reduce VRAM use.

## Source acknowledgments

The model adapters use Hugging Face Diffusers, including adapted HunyuanVideo forward methods. The FlashInfer plan optimization in `tra/attn_mask/flashinfer_patch.py` is from [Sparse-VideoGen](https://github.com/svg-project/Sparse-VideoGen/tree/f0abc563a0b6d3ccc0e718fd1fb892d8ed92c77e). Third-party license texts are included in `licenses/`.
