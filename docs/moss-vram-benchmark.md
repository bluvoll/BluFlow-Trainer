# MOSS-Image 5.08B VRAM & Speed Benchmark (`1024px`)

All measurements below were recorded on **2× NVIDIA GeForce RTX 4090 (23.57 GiB usable per GPU)** running the 30-image `1024px` bucketed synthetic dataset (`synth30`, latent-cached, pre-cached `uint8` text embeddings, `attention_backend = "torch_varlen"`, `gradient_checkpointing = true`, `compile = "default"`, `compressed_adaln_dtype = "bfloat16"`).

- Single-GPU runs executed for 1 full epoch (`--no-save`) on `GPU:1` (`0.52 GiB` non-PyTorch / driver baseline).
- Multi-GPU DDP runs executed on `GPU:0` + `GPU:1` (`GPU:0` carries `~0.7–1.2 GiB` desktop compositor + rank-0 NCCL overhead; `GPU:1` is headless).
- **Important notation**:
  - `allocated` = persistent weights + optimizer state measured after `zero_grad(set_to_none=True)`
  - `peak_alloc` = peak PyTorch CUDA tensor allocation during forward/backward
  - `device_used` = total GPU VRAM used (`nvidia-smi` / `cuda.mem_get_info`), which determines OOM

---

## 1. LoRA Rank-16 Preset & Batch-Size Sweep (Single GPU `GPU:1`, 23.57 GiB)

Shared adapter/optimizer setup: `adapter.kind = "lora"`, `rank = 16`, `alpha = 16`, `loraplus_lr_ratio = 2.0`, `block_lr` enabled (`37.16M` trainable params across 42 layers), `optimizer.kind = "optimi_adamw"` (CUDA `foreach=True`, `kahan_sum = true`, `lr = 4.3e-4`).

| Batch Size | `peak_alloc` (`std` / `bal` / `fast`) | `device_used` (`std` / `bal` / `fast`) | `standard` `s/it` (`img/s`) | `balanced` `s/it` (`img/s`) | `fast` `s/it` (`img/s`) | Inferred 2× DDP `device_used` (headless / w/ GPU0 display)* |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| **1** | `9.00 / 7.68 / 7.65 GiB` | `8.66 / 8.49 / 8.52 GiB` | `0.98s` (`1.02`) | `2.42s` (`0.41`) | **`0.86s` (`1.16`)** | `~9.4 / ~10.5 GiB` |
| **2** | `9.47 / 9.47 / 9.44 GiB` | `10.50 / 10.37 / 10.40 GiB` | `1.89s` (`1.06`) | `3.13s` (`0.64`) | **`1.61s` (`1.24`)** | `~11.3 / ~12.4 GiB` |
| **3** | `11.30 / 11.30 / 11.27 GiB` | `12.37 / 12.26 / 12.36 GiB` | `2.78s` (`1.08`) | `3.95s` (`0.76`) | **`2.37s` (`1.27`)** | `~13.2 / ~14.3 GiB` |
| **4** | `13.00 / 13.00 / 12.97 GiB` | `14.13 / 14.04 / 14.04 GiB` | `3.42s` (`1.17`) | `4.30s` (`0.93`) | **`2.92s` (`1.37`)** | `~14.9 / ~16.1 GiB` |
| **5** | `15.00 / 15.00 / 14.98 GiB` | `16.18 / 16.08 / 15.99 GiB` | `4.55s` (`1.10`) | `5.51s` (`0.91`) | **`3.88s` (`1.29`)** | `~17.0 / ~18.1 GiB` |
| **6** | `16.79 / 16.79 / 16.76 GiB` | `18.09 / 17.96 / 17.85 GiB` | `5.45s` (`1.10`) | `5.90s` (`1.02`) | **`4.64s` (`1.29`)** | `~18.8 / ~20.0 GiB` |
| **7** | `18.48 / 18.48 / 18.45 GiB` | `19.70 / 19.74 / 19.59 GiB` | `5.25s` (`1.33`) | `4.74s` (`1.48`) | **`4.47s` (`1.57`)** | **Measured (`bal`): `20.62 / 21.76 GiB`** |
| **8** | `20.12 / 20.12 / 20.09 GiB` | `21.55 / 21.51 / 21.81 GiB` | `6.64s` (`1.21`) | `6.84s` (`1.17`) | **`5.65s` (`1.42`)** | `~22.4 GiB` (headless OK) / `~23.5 GiB` (display edge) |
| **9** | `21.98 / 21.98 / 21.95 GiB` | `23.40 / 23.48 / 23.17 GiB` | `6.34s` (`1.42`) | `6.52s` (`1.38`) | **`5.37s` (`1.68`)** | **OOM** |
| **10** | **OOM** (`22.33–22.36 GiB`) | **OOM** (`23.00–23.20 GiB`) | — | — | — | **OOM** |

*\*Persistent `allocated` stayed at **`5.65–5.70 GiB`** across all three presets (`+~1.79 GiB` peak VRAM per added `1024px` image). Anchored to the 2-GPU DDP `balanced` `bs = 7` run, DDP adds **`+0.88 GiB`** `device_used` on headless GPU 1 (`19.74 -> 20.62 GiB`) and **`+2.02 GiB`** on display-driving GPU 0 (`19.74 -> 21.76 GiB`).*

- **`fast` preset** is consistently **12–18% faster** than `standard` across all batch sizes, with identical VRAM usage.
- **`balanced` preset** adds Hadamard rotation overhead at small batch sizes (`bs = 1–6`), catching up to `standard` at `bs >= 7`.

### LoRA Optimizer Comparison (2× RTX 4090 DDP, `balanced`, `bs = 7`, 12 steps)

| Optimizer | Steps 2–12 Mean | Steps 4–12 Steady Mean | Peak Alloc (GPU 0 / 1) |
| --- | ---: | ---: | --- |
| **SDNQ `adamw8bit`** (`quantize_state = true`, `use_kahan = true`) | `6.425 s/it` | `6.467 s/it` | `18.63 / 19.12 GiB` |
| **Optimi `optimi_adamw`** (`triton = None`, `foreach = None`) | `5.869 s/it` (-8.6%) | `5.907 s/it` (-8.7%) | `18.69 / 19.18 GiB` |
| **Optimi `optimi_adamw`** (**`foreach = True`**, default on CUDA) | **`5.835 s/it` (-9.2%)** | **`5.879 s/it` (-9.1%)** | `18.69 / 19.18 GiB` |
| **Optimi `optimi_adamw`** (`triton = True`, `foreach = False`) | `5.861 s/it` (-8.8%) | `5.913 s/it` (-8.6%) | `18.69 / 19.18 GiB` |

*(BluFlow enables `foreach=True, triton=False` automatically for Optimi optimizers on CUDA when `gradient_release=False`.)*

---

## 2. Full Finetune Sweep (`5.08B` Trainable Parameters, `1024px`)

Shared setup: `adapter.kind = "none"`, `quant.mode = "training"`, `weights_dtype = "int8"`, `group_size = 0`, `use_quantized_matmul = false`, `use_hadamard = false`, `use_stochastic_rounding = true`, `optimizer.quantize_state = true`, `optimizer.offload_state = false`, `optimizer.use_kahan = false`, `optimizer.fused_optimizer_groups = 16`, `max_grad_norm = 0.0`, `gradient_accumulation_steps = 1`.

> **Important for full finetuning (`quant.mode = "training"`)**: keep `use_quantized_matmul = false` (`group_size = 0`). With `use_quantized_matmul = true`, uncached variable bucket token shapes triggered `33–75 s/it` SDNQ Triton autotuning stalls; disabling it gave a flat **`8.72 s/it`** across a 25-epoch (100-step) 2-GPU DDP run (`lr = 4e-5`, final loss `0.2617`).

### SDNQ `adafactor` (`lr = 4e-5`, `quantize_state = true`, `fused_optimizer_groups = 16`)

| Batch Size | Status | `allocated` (post-step) | `peak_alloc` | `reserved` | `device_used` | Steady Speed | Inferred 2× DDP `device_used` (headless / w/ GPU0 display)** |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1** | **OK** (30 steps) | `5.40 GiB` | `15.59 GiB` | `17.53 GiB` | `18.04 GiB` | `2.20 s/it` | `~18.75 / ~19.90 GiB` |
| **2** | **OK** (15 steps) | `5.40 GiB` | `16.05 GiB` | `17.36 GiB` | `17.87 GiB` | `3.46 s/it` | `~18.58 / ~19.73 GiB` |
| **3** | **OK** (10 steps) | `5.40 GiB` | `17.02 GiB` | `18.29 GiB` | `18.80 GiB` | `4.67 s/it` | `~19.51 / ~20.66 GiB` |
| **4** | **OK** (8 steps) | `5.41 GiB` | `17.92 GiB` | `19.03 GiB` | `19.54 GiB` | `5.59 s/it` | **Measured DDP: `20.25 / 21.40 GiB`** (`8.72 s/it`) |
| **5** | **OK** (6 steps) | `5.41 GiB` | `18.98 GiB` | `20.20 GiB` | `20.72 GiB` | `7.17 s/it` | `~21.43 / ~22.58 GiB` *(safe w/ display)* |
| **6** | **OK** (5 steps) | `5.41 GiB` | `19.92 GiB` | `20.99 GiB` | `21.50 GiB` | `8.44 s/it` | `~22.21 GiB` *(headless OK)* / `~23.36 GiB` *(display edge)* |
| **7** | **OK** (5 steps) | `5.41 GiB` | `20.81 GiB` | `22.30 GiB` | `22.81 GiB` | `8.18 s/it` | `~23.52 GiB` *(borderline)* / **OOM** |
| **8** | **OK** (4 steps) | `5.41 GiB` | `21.68 GiB` | `22.93 GiB` | `23.45 GiB` | `10.17 s/it` | **OOM** |
| **9** | **OOM** (step 1) | — | `21.53 GiB` (at OOM) | — | `22.41 GiB` | — | **OOM** |

*\*\*Measured 2× DDP delta at `bs = 4`: **`+0.17 / +0.20 GiB`** on `peak_alloc` (`17.92 -> 18.09 / 18.12 GiB`) and **`+0.71 GiB`** on headless GPU 1 `device_used` (`+1.86 GiB` on display GPU 0). For comparison, standard DDP without `fused_optimizer_groups` allocated an extra `+9.47 GiB` gradient buffer pool (`14.86 GiB` persistent `allocated`) and hit `23.44 GiB` at `bs = 3`.*

### Other Full-Finetune Optimizers (`bs = 1+`, `GPU:1`, `offload_state = false`)

| Optimizer | Quant Mode | LR | State Footprint (after step 1) | `bs = 1` | `bs = 2` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **SDNQ `adafactor`** (`quantize_state = true`) | `training` (`int8`) | `4e-5` | `~0.6 GB` (`5.40 GiB` total) | **OK** (`18.04 GiB`) | **OK** (`17.87 GiB`) | Factored second moment; fits up to **`bs = 8`** single-GPU / **`bs = 5–6`** DDP |
| **SDNQ `lion`** (`quantize_state = true`) | `training` (`int8`) | `5e-6` | `~5.9 GiB` (`11.31 GiB` total) | **OK** (`23.49 GiB`, `2.12 s/it`) | **OOM** (step 15) | 1 full quantized momentum buffer; no headroom for DDP without `offload_state = true` |
| **SDNQ `came`** (`quantize_state = true`) | `training` (`int8`) | `1e-5` | `~7.6 GB` (`11.33 GiB` step 1) | **OOM** (step 2) | — | OOMs inside `came_update` (`23.44 GiB` dev); needs `offload_state = true` |
| **SDNQ `adamw8bit`** (`quantize_state = true`) | `training` (`int8`) | `4e-5` | `~11.8 GiB` (`17.22 GiB` total) | **OOM** (step 2) | — | 2 full quantized moment buffers; needs `offload_state = true` |
| **Optimi `optimi_adamw`** (`kahan_sum = true`) | `none` (`bf16`) | `4e-5` | `~40.7 GB` (`fp32` states) | **OOM** (step 1) | — | OOMs allocating initial optimizer state on `bs = 1` |

---

## 3. Recommended Settings by GPU VRAM Tier (MOSS 5.08B)

Every LoRA tier below assumes **`gradient_checkpointing = true`**, **`compressed_adaln_dtype = "bfloat16"`**, **`cache_text_embeddings = true`**, **`quantize_text_encoder = true`**, **`text_encoder_weights_dtype = "uint8"`**, and **`optimizer.kind = "optimi_adamw"`** (`kahan_sum = true`).

> **Pre-training text caching tip (12–16 GB GPUs)**: set `train.text_cache_batch_size = 4` (or `8`) alongside `quantize_text_encoder = true` (`text_encoder_weights_dtype = "uint8"`) so caching the encoder finishes cleanly within VRAM before the transformer loads.

### 12 GB GPUs (e.g. RTX 3060 12GB, RTX 4070 / 4070 Super 12GB)
- **Dataset**: `resolution = 1024`, `source = "latents"`, `pack_resolutions = true`, `attention_backend = "torch_varlen"`
- **Batching**: **`batch_size = 1`** (`device_used ≈ 8.5 GiB` — leaves ~3.0–3.5 GiB safe margin for Windows/Linux desktop VRAM and bucket variance) with **`gradient_accumulation_steps = 4`** (effective batch 4). On a dedicated/headless 12 GB card, **`batch_size = 2`** (`device_used ≈ 10.4 GiB`) with `gradient_accumulation_steps = 2` is viable if buckets stay <= 1024px.
- **Quant & Adapter**: **`quant.preset = "fast"`** (or `"standard"`), `adapter.kind = "lora"`, `rank = 16`, `alpha = 16`.
- **Optional extra VRAM safety margin**:
  - Use **`resolution = 768`** to drop activation cost substantially while keeping `batch_size = 2–3`.
  - If keeping `1024px` + higher resolutions (e.g. `1280px`) or driving a heavy desktop on Windows, disable `compile` (`compile = false`) and enable **`train.activation_offload = true`** (e.g. `activation_offload_budget_mb = 512`), or switch `optimizer.kind = "adafactor"` (`quantize_state = true`) / **`optimizer.gradient_release = true`** (`max_grad_norm = 0.0`, `gradient_accumulation_steps = 1`) to shave another ~0.2–0.3 GiB.
- **Full finetuning**: Not supported at `1024px` in 12 GB (even `adafactor` + `fused_optimizer_groups = 16` requires `~18.0 GiB` at `bs = 1`). Use LoRA/LoKr/LyCORIS instead.

### 16 GB GPUs (e.g. RTX 4060 Ti 16GB, RTX 4070 Ti Super, RTX 4080 / 5070 Ti 16GB)
- **LoRA (`1024px`, `rank = 16`)**:
  - Safe with desktop compositor: **`batch_size = 3`** (`device_used ≈ 12.4 GiB`, `gradient_accumulation_steps = 2` for effective batch 6).
  - Headless / light display ceiling: **`batch_size = 4`** (`device_used ≈ 14.0–14.1 GiB`, `peak_alloc = 12.97 GiB`).
  - Preset: **`quant.preset = "fast"`** (`2.37 s/it` at `bs = 3`, `2.92 s/it` at `bs = 4`), `compile = "default"`, `optimi_adamw` (`kahan_sum = true`).
- **Full finetuning**: `1024px` MOSS full FT needs `~18.0 GiB` even at `bs = 1`; stay on LoRA/LoKr (`rank = 32–64` fits easily in 16 GB at `bs = 2–3`).

### 24 GB GPUs (Single RTX 3090 / 4090)
- **LoRA (`1024px`, `rank = 16`)**:
  - Safe ceiling: **`batch_size = 8`** (`device_used ≈ 21.5–21.8 GiB`) or **`batch_size = 9`** headless (`23.17–23.48 GiB`). **`batch_size = 7`** (`19.6–19.7 GiB`) is the comfortable sweet spot (`~1.57 img/s` on `fast`).
  - Preset: **`quant.preset = "fast"`** for maximum throughput (or `"balanced"` if you want Hadamard rotation), `optimi_adamw` (`kahan_sum = true`), `compile = "default"`.
- **Full Finetuning (`1024px`)**:
  - `quant.mode = "training"`, `weights_dtype = "int8"`, `use_quantized_matmul = false`, `group_size = 0`, `optimizer.kind = "adafactor"`, `quantize_state = true`, **`fused_optimizer_groups = 16`**, `max_grad_norm = 0.0`, `gradient_accumulation_steps = 1`.
  - Recommended batch size: **`batch_size = 6–7`** (`21.5–22.8 GiB` `device_used`); max single-GPU headless is **`batch_size = 8`** (`23.45 GiB`).

### 2× 24 GB DDP (Dual RTX 3090 / 4090)
- **LoRA (`1024px`, `rank = 16`)**:
  - **`batch_size = 7`** per GPU (`14` global effective batch) with GPU 0 driving display (`~21.76 / 20.62 GiB`), or **`batch_size = 8`** per GPU (`16` global) when headless.
  - Use **`quant.preset = "fast"`** + `optimi_adamw` (`kahan_sum = true`, auto `foreach=True` on CUDA).
- **Full Finetuning (`1024px`)**:
  - **`batch_size = 4–5`** per GPU (`8–10` global) with GPU 0 driving display (`21.40 GiB` at `bs = 4`, `~22.6 GiB` at `bs = 5`), or **`batch_size = 6`** per GPU (`12` global) headless.
  - Requires **`fused_optimizer_groups = 16`** (`max_grad_norm = 0.0`, `gradient_accumulation_steps = 1`), `adafactor` (`quantize_state = true`), `quant.mode = "training"`, `use_quantized_matmul = false`.
