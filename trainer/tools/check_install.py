"""Post-install smoke check, shared by install.sh and install.bat.

Deliberately imports rather than reading version metadata: a package can be pip-installed and still
fail to import, and torch with the wrong CUDA build imports fine but reports no devices. Both are
things you want to hear about now rather than several minutes into the first run.

Run directly with the installed interpreter -- it must not import anything from `mageflow` itself, so
that a broken trainer still produces a readable dependency report:

    venv/bin/python -m trainer.tools.check_install
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

# (module, label). Order is roughly the order a run needs them in, so the first failure is usually
# the informative one.
REQUIRED = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("diffusers", "diffusers"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("peft", "peft"),
    ("safetensors", "safetensors"),
    ("sdnq", "sdnq"),
    ("PIL", "pillow"),
    ("numpy", "numpy"),
]
OPTIONAL = [
    ("flash_attn", "flash-attn (packed attention)"),
    ("PySide6", "PySide6 (GUI)"),
    ("scipy", "scipy (optimal transport)"),
    ("triton", "triton"),
    ("openvino", "openvino"),
]
# `--require-gui` promotes these. The installers always install the `gui` extra and always write a
# start-gui launcher, so for THEM a missing PySide6 is a failed install, not a choice -- without
# this the installer would print MISSING, exit 0, and still say "done, start the GUI with...".
# Run bare (no flag) the same check stays advisory, which is right for a CLI-only environment.
GUI_REQUIRED = [("PySide6", "PySide6 (GUI)")]


def _version(mod) -> str:
    for attr in ("__version__", "VERSION", "version"):
        v = getattr(mod, attr, None)
        if isinstance(v, str):
            return v
    return "ok"


def _probe(entries):
    failures = []
    for name, label in entries:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:                       # noqa: BLE001 - report, never propagate
            failures.append((label, f"{type(exc).__name__}: {exc}"))
            print(f"    {label:<26} MISSING")
        else:
            print(f"    {label:<26} {_version(mod)}")
    return failures


# Bundled Anima config/tokenizer files required for offline single-file loading.
ANIMA_ASSET_FILES = (
    "text_encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer_2/tokenizer.json",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/special_tokens_map.json",
    "vae/config.json",
)


def _check_anima_assets() -> tuple[int, list[str]]:
    base = Path(__file__).resolve().parents[1] / "modeling" / "assets" / "anima"
    missing = [rel for rel in ANIMA_ASSET_FILES if not (base / rel).is_file()]
    return len(ANIMA_ASSET_FILES) - len(missing), missing


def _device_hw_bf16(torch_mod, idx: int, cap: tuple[int, int]) -> bool:
    if cap < (8, 0):
        return False
    try:
        with torch_mod.cuda.device(idx):
            return bool(torch_mod.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch_mod.cuda.is_bf16_supported())
    except Exception:
        return cap >= (8, 0)


def main() -> int:
    require_gui = "--require-gui" in sys.argv
    major, minor, micro = sys.version_info[:3]
    print(f"    {'python':<26} {major}.{minor}.{micro}")
    required = REQUIRED + GUI_REQUIRED if require_gui else REQUIRED
    optional = [e for e in OPTIONAL if e not in GUI_REQUIRED] if require_gui else OPTIONAL
    failures = _probe(required)

    # Probe diffusers' lazy autoencoder import as well: environments with a stale
    # preinstalled torchao (< 0.14, e.g. Google Colab) import top-level `diffusers`
    # cleanly yet crash later with `cannot import name 'FqnToConfig'` during VAE loading.
    if not any(lbl == "diffusers" for lbl, _ in failures):
        try:
            from diffusers import AutoencoderKLQwenImage  # noqa: F401
        except Exception as exc:                       # noqa: BLE001
            hint = ""
            if "FqnToConfig" in str(exc) or "torchao" in str(exc):
                hint = ' — upgrade torchao with: pip install -U "torchao>=0.14"'
            print(f"    {'diffusers VAE import':<26} FAILED")
            failures.append(("diffusers VAE import", f"{type(exc).__name__}: {exc}{hint}"))

    found_assets, missing_assets = _check_anima_assets()
    total_assets = len(ANIMA_ASSET_FILES)
    if missing_assets:
        print(f"    {'anima bundled assets':<26} MISSING ({found_assets}/{total_assets})")
        failures.append(
            ("anima bundled assets", f"missing {len(missing_assets)} file(s): {', '.join(missing_assets[:4])}")
        )
    else:
        print(f"    {'anima bundled assets':<26} ok ({found_assets}/{total_assets} files)")

    print()
    _probe(optional)          # optional: reported, never fatal

    try:
        import torch
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            print(f"\n    CUDA {torch.version.cuda}, {count} device(s):")
            has_pre_ampere = False
            for i in range(count):
                name = torch.cuda.get_device_name(i)
                cap = torch.cuda.get_device_capability(i)
                props = torch.cuda.get_device_properties(i)
                vram_gib = props.total_memory / (1024 ** 3)
                hw_bf16 = _device_hw_bf16(torch, i, cap)
                if cap < (8, 0):
                    has_pre_ampere = True
                print(
                    f"      cuda:{i}: {name} "
                    f"(SM {cap[0]}.{cap[1]}, {vram_gib:.1f} GiB, "
                    f"hardware BF16: {'yes' if hw_bf16 else 'no'})"
                )
            if has_pre_ampere:
                print(
                    "\n    SM < 8.0 GPU detected (e.g. Tesla T4 / Turing: no native hardware BF16 or FlashAttention-2).\n"
                    "    Recommended config settings (see configs/anima-lora-colab-t4.toml & configs/moss-lora-colab-t4.toml):\n"
                    '      train.dtype = "float16"\n'
                    '      adapter.dtype = "float32"\n'
                    '      train.attention_backend = "sdpa"'
                )
        else:
            # Not fatal: caching latents and every parity gate but two run on CPU. Training does not.
            print("\n    CUDA NOT AVAILABLE -- the GUI and the CPU gates work, training will not.")
    except Exception as exc:                           # noqa: BLE001
        print(f"\n    (could not query CUDA: {type(exc).__name__}: {exc})")

    if failures:
        print("\n  PROBLEMS:")
        for label, detail in failures:
            print(f"    {label}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
