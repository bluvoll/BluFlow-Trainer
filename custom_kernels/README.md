# Custom Triton / CUDA Kernel Plugins (`KERNEL_API_VERSION = 1`)

Drop your own `.py` kernel plugins into this `custom_kernels/` directory (or into a
directory listed in `BLUFLOW_CUSTOM_KERNELS_DIR`).

Everything in `custom_kernels/` except `README.md` and
`example_unlocked_linear.py.template` is **gitignored**, so your custom kernels
never mark the repository dirty and survive `git pull --ff-only` and the GUI
auto-updater without conflicts.

---

## Quick Start

1. Copy `example_unlocked_linear.py.template` to a `.py` file in this folder, e.g.:
   ```bash
   cp custom_kernels/example_unlocked_linear.py.template custom_kernels/my_4090_linear.py
   ```
2. Verify FP32 accumulation, forward/backward gradient parity, and `torch.compile(dynamic=True)`:
   ```bash
   python -m trainer.training.custom_kernels --verify --dtype bf16
   ```
3. Benchmark against stock cuBLAS and the built-in unlocked Triton backend:
   ```bash
   python -m trainer.training.custom_kernels --bench --dtype bf16
   ```
4. Launch training normally (CLI or GUI). The trainer auto-discovers active `.py`
   files here at startup, runs `register(ctx)` sequentially per GPU rank in DDP,
   and runs `on_model_ready(ctx, transformer, text_encoder)` right before
   `torch.compile`.

To temporarily disable a plugin without deleting it, rename it to start with `_`
or end with `.disabled.py`, or run with `BLUFLOW_CUSTOM_KERNELS=0`.

---

## Plugin Contract (`KERNEL_API_VERSION = 1`)

A plugin file `custom_kernels/<name>.py` (or package `custom_kernels/<name>/__init__.py`)
can export:

```python
KERNEL_API_VERSION = 1              # Required compatibility version (currently 1)
PLUGIN_NAME = "my-4090-linear"      # Optional human-readable name (defaults to filename stem)
PRIORITY = 100                      # Optional int; higher runs first (default 100)
SUPPORTED_ARCHES = ((8, 9),)        # Optional SM (major, minor) filter, e.g. ((7,5), (8,6), (8,9))
SUPPORTED_FAMILIES = ("moss_image", "anima")  # Optional model_family filter

def register(ctx):
    """Run once per rank during Trainer.__init__ (before built-in unlocked_fp32_linear).

    Return False to opt out cleanly (e.g. if your probe decides this GPU is locked).
    """
    ...

def on_model_ready(ctx, transformer, text_encoder):
    """Optional: runs after quantization & LoRA/LyCORIS injection, right before torch.compile."""
    ...

def cleanup(ctx):
    """Optional: runs on uninstall_custom_kernels()."""
    ...
```

### `KernelContext` API Reference

Read-only properties on `ctx`:
- `ctx.device` (`torch.device`), `ctx.device_index` (`int`)
- `ctx.gpu_name` (`str`), `ctx.capability` (`tuple[int, int]`), `ctx.sm_count` (`int`)
- `ctx.dtype` (`torch.dtype`, e.g. `torch.bfloat16` or `torch.float16`)
- `ctx.model_family` (`str`, e.g. `"moss_image"`, `"anima"`, `"mage_flow"`, `"flux3"`)
- `ctx.config` (full `Config` object when running inside `Trainer`, or `None` in CLI mode)
- `ctx.rank`, `ctx.world_size`, `ctx.is_main_process`
- `ctx.orig_f_linear`, `ctx.orig_torch_mm`, `ctx.orig_sdpa` — untouched PyTorch references
- `ctx.current_linear`, `ctx.current_mm_nn`, `ctx.current_sdpa` — currently installed hooks (for chaining)

Registration methods on `ctx`:
- `ctx.set_linear(fn, *, replace_builtin=True)`
  Replaces `torch.nn.functional.linear`. With `replace_builtin=True` (default),
  automatically disables the built-in `unlocked_fp32_linear` backend so they do
  not overwrite or double-wrap each other.
- `ctx.set_mm_nn(fn)`
  Replaces the 2D `A @ B` (`NN`) matmul used by `unlocked_mm_nn` (including SDNQ
  frozen storage-mode backward `dX = dY @ W` in `trainer/training/quant.py`).
- `ctx.set_sdpa(fn)`
  Replaces `torch.nn.functional.scaled_dot_product_attention`.
- `ctx.register_model_hook(fn)`
  Registers `(ctx, transformer, text_encoder) -> None` to swap/patch modules
  (norms, RoPE, MLPs, attention blocks) right before `torch.compile`.
- `ctx.register_cleanup(fn)`
  Registers a teardown callback.
- `ctx.disable_builtin(name)`
  Cleanly disables a built-in kernel suite for the current run:
  `"unlocked_fp32_linear"`, `"sm89_kernels"`, or `"anima_kernels"`.
- `ctx.log(message)` — prints `[custom_kernels:<plugin>] <message>`.

Built-in helpers on `ctx` (no boilerplate needed for unlocked GPUs):
- `ctx.is_quantized_tensor(t)` -> `True` for `SDNQTensor` or any non-plain `Tensor` subclass.
- `ctx.expected_locked_tflops()` -> `(tflops, source)` from the 27-GPU Turing/Ampere/Ada table.
- `ctx.verify_fp32_accum(linear_fn, dtype=...)` -> `True` if `linear_fn` genuinely accumulates in FP32.
- `ctx.benchmark_linear(linear_fn, m=..., n=8192, k=2048, dtype=...)` -> latency & TFLOPS dict vs cuBLAS.
- `ctx.probe_linear_speedup(linear_fn, min_speedup=1.40, verify_fp32=True, dtype=...)` -> full startup gate.

---

## Rules for `torch.compile(dynamic=True)` & Training Safety

If you (or an AI assistant like Gemini Neon) are writing a custom Triton `F.linear`
kernel for an unlocked GPU, follow these 5 rules so training never breaks:

1. **Wrap Triton launches in `torch.library.custom_op`** with `@op.register_fake`
   and `@op.register_autograd(...)`. Plain `torch.autograd.Function` subclasses
   around `@triton.jit` cause Dynamo graph breaks or dynamic-shape recompiles under
   `train.compile = "default"` (`dynamic=True`).
2. **Always bypass quantized / non-plain tensors**:
   ```python
   if ctx.is_quantized_tensor(input) or ctx.is_quantized_tensor(weight):
       return ctx.orig_f_linear(input, weight, bias)
   ```
   SDNQ INT8/UINT8/FP8 layers pass `SDNQTensor` weights through `F.linear`;
   forwarding them to `ctx.orig_f_linear` keeps `standard`, `balanced`, `fast`,
   and `training` quantization presets working seamlessly.
3. **Always support arbitrary/unaligned packed `M`** (e.g. `M = 4731`) and 3D+ inputs
   `(*batch_dims, K) -> (*batch_dims, N)`, plus optional `bias` (fused in FP32 before
   casting to output dtype).
4. **Always accumulate in FP32 (`tl.float32`)** and test with `--verify`:
   never silently drop to FP16 accumulation on training GEMMs, which causes NaNs
   and detail loss during flow-matching training.
5. **Skip tiny projections** (e.g. rank-16 LoRA A/B, AdaLN, small `M`/`N`/`K`) and
   delegate them to `ctx.orig_f_linear`, where low-latency cuBLAS is faster.

---

## Environment Controls

| Variable | Effect |
| --- | --- |
| `BLUFLOW_CUSTOM_KERNELS=0` | Disable all user plugins (A/B test against stock trainer). |
| `BLUFLOW_CUSTOM_KERNELS=foo,bar` | Load only the named plugin stems. |
| `BLUFLOW_CUSTOM_KERNELS_DIR=/path/a:/path/b` | Search additional directories outside this repo (`;` on Windows). |
| `BLUFLOW_CUSTOM_KERNELS_STRICT=1` | Re-raise plugin exceptions instead of logging & falling back to built-ins. |
