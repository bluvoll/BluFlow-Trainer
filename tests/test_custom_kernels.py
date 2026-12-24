"""Tests for the update-safe user custom Triton/CUDA kernel plugin API."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from trainer.training import custom_kernels as ck
from trainer.training import unlocked_fp32_linear as ufl


@pytest.fixture(autouse=True)
def _clean_kernel_state(monkeypatch):
    monkeypatch.delenv("BLUFLOW_CUSTOM_KERNELS", raising=False)
    monkeypatch.delenv("BLUFLOW_CUSTOM_KERNELS_DIR", raising=False)
    monkeypatch.delenv("BLUFLOW_CUSTOM_KERNELS_STRICT", raising=False)
    ck.uninstall_custom_kernels()
    ufl.uninstall_unlocked_fp32_linear()
    yield
    ck.uninstall_custom_kernels()
    ufl.uninstall_unlocked_fp32_linear()


def test_discovery_ignores_templates_disabled_private_and_finds_packages(tmp_path: Path):
    (tmp_path / "README.md").write_text("docs", encoding="utf-8")
    (tmp_path / "_private.py").write_text("def register(ctx): pass\n", encoding="utf-8")
    (tmp_path / ".hidden.py").write_text("def register(ctx): pass\n", encoding="utf-8")
    (tmp_path / "foo.disabled.py").write_text("def register(ctx): pass\n", encoding="utf-8")
    (tmp_path / "bar.template.py").write_text("def register(ctx): pass\n", encoding="utf-8")
    (tmp_path / "bar.py.template").write_text("def register(ctx): pass\n", encoding="utf-8")
    (tmp_path / "alpha.py").write_text("def register(ctx): return True\n", encoding="utf-8")
    pkg = tmp_path / "beta_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("def register(ctx): return True\n", encoding="utf-8")

    found = ck.discover_kernel_plugins(dirs=[tmp_path])
    assert [(c.stem, c.is_package) for c in found] == [("alpha", False), ("beta_pkg", True)]


def test_linear_mm_model_hook_and_builtin_disable_lifecycle(tmp_path: Path):
    plugin = tmp_path / "my_linear.py"
    plugin.write_text(
        """
import torch

KERNEL_API_VERSION = 1
PLUGIN_NAME = "my-custom-linear"
PRIORITY = 150

CALLS = {"linear": 0, "mm": 0, "model_hook": 0, "cleanup": 0}

def _lin(x, w, b=None):
    CALLS["linear"] += 1
    return torch.nn.functional.linear.__wrapped__(x, w, b) if hasattr(torch.nn.functional.linear, "__wrapped__") else _ORIG(x, w, b)

def _mm(a, b):
    CALLS["mm"] += 1
    return _ORIG_MM(a, b)

def register(ctx):
    global _ORIG, _ORIG_MM
    _ORIG = ctx.orig_f_linear
    _ORIG_MM = ctx.orig_torch_mm
    ctx.set_linear(_lin, replace_builtin=True)
    ctx.set_mm_nn(_mm)
    ctx.disable_builtin("sm89_kernels")
    ctx.disable_builtin("anima_kernels")
    return True

def on_model_ready(ctx, transformer, text_encoder):
    CALLS["model_hook"] += 1
    transformer.patched_by_plugin = True

def cleanup(ctx):
    CALLS["cleanup"] += 1
""",
        encoding="utf-8",
    )

    records = ck.install_custom_kernels(
        torch.device("cpu"),
        torch.bfloat16,
        model_family="anima",
        dirs=[tmp_path],
        strict=True,
    )
    assert len(records) == 1
    assert records[0].status == "active"
    assert records[0].name == "my-custom-linear"
    assert ck.is_builtin_disabled("unlocked_fp32_linear")
    assert ck.is_builtin_disabled("sm89_kernels")
    assert ck.is_builtin_disabled("anima_kernels")
    assert ufl.install_unlocked_fp32_linear(torch.device("cpu")) == []

    # F.linear and unlocked_mm_nn dispatch through plugin
    x = torch.randn(4, 8)
    w = torch.randn(6, 8)
    y = F.linear(x, w)
    assert y.shape == (4, 6)
    z = ufl.unlocked_mm_nn(x, w.t())
    assert z.shape == (4, 6)

    # Model hook runs cleanly before compile
    dummy_model = type("DummyModel", (), {})()
    ck.apply_custom_kernel_model_hooks(dummy_model, None, strict=True)
    assert getattr(dummy_model, "patched_by_plugin", False) is True

    # Uninstall restores original F.linear, mm_nn override, and built-in flags
    ck.uninstall_custom_kernels()
    assert F.linear is ck.ORIG_F_LINEAR
    assert ufl._CUSTOM_MM_NN_OVERRIDE is None
    assert not ck.is_builtin_disabled("unlocked_fp32_linear")
    assert not ck.is_builtin_disabled("sm89_kernels")
    assert not ck.is_builtin_disabled("anima_kernels")


def test_fault_isolation_rolls_back_partial_registration(tmp_path: Path):
    broken = tmp_path / "broken_plugin.py"
    broken.write_text(
        """
KERNEL_API_VERSION = 1

def register(ctx):
    ctx.set_linear(lambda x, w, b=None: ctx.orig_f_linear(x, w, b))
    ctx.disable_builtin("sm89_kernels")
    raise RuntimeError("boom after partial registration")
""",
        encoding="utf-8",
    )

    records = ck.install_custom_kernels(
        torch.device("cpu"),
        torch.bfloat16,
        dirs=[tmp_path],
        strict=False,
    )
    assert len(records) == 1
    assert records[0].status == "error"
    # Partial hooks must be rolled back completely!
    assert F.linear is ck.ORIG_F_LINEAR
    assert not ck.is_builtin_disabled("unlocked_fp32_linear")
    assert not ck.is_builtin_disabled("sm89_kernels")

    with pytest.raises(RuntimeError, match="boom after partial registration"):
        ck.install_custom_kernels(
            torch.device("cpu"),
            torch.bfloat16,
            dirs=[tmp_path],
            strict=True,
        )


def test_priority_family_version_and_env_controls(tmp_path: Path, monkeypatch):
    order: list[str] = []

    (tmp_path / "low.py").write_text(
        """
KERNEL_API_VERSION = 1
PRIORITY = 10
def register(ctx):
    ctx.config.append("low")
""",
        encoding="utf-8",
    )
    (tmp_path / "high.py").write_text(
        """
KERNEL_API_VERSION = 1
PRIORITY = 200
def register(ctx):
    ctx.config.append("high")
""",
        encoding="utf-8",
    )
    (tmp_path / "future_api.py").write_text(
        """
KERNEL_API_VERSION = 999
def register(ctx):
    ctx.config.append("future")
""",
        encoding="utf-8",
    )
    (tmp_path / "moss_only.py").write_text(
        """
KERNEL_API_VERSION = 1
SUPPORTED_FAMILIES = ("moss_image",)
def register(ctx):
    ctx.config.append("moss_only")
""",
        encoding="utf-8",
    )

    records = ck.install_custom_kernels(
        torch.device("cpu"),
        torch.bfloat16,
        model_family="anima",
        config=order,
        dirs=[tmp_path],
    )
    assert order == ["high", "low"]
    by_name = {r.name: r.status for r in records}
    assert by_name["future_api"] == "skipped"
    assert by_name["moss_only"] == "skipped"

    # Env disable
    order.clear()
    monkeypatch.setenv("BLUFLOW_CUSTOM_KERNELS", "0")
    assert ck.install_custom_kernels(torch.device("cpu"), torch.bfloat16, config=order, dirs=[tmp_path]) == []
    assert order == []

    # Env allowlist
    monkeypatch.setenv("BLUFLOW_CUSTOM_KERNELS", "low")
    ck.install_custom_kernels(torch.device("cpu"), torch.bfloat16, config=order, dirs=[tmp_path])
    assert order == ["low"]


def test_custom_kernels_dir_is_gitignored_for_user_plugins():
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        ["git", "-C", str(repo_root), "check-ignore", "custom_kernels/user_4090_kernel.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    # Tracked docs & template must NOT be ignored
    for tracked in ("custom_kernels/README.md", "custom_kernels/example_unlocked_linear.py.template"):
        res_t = subprocess.run(
            ["git", "-C", str(repo_root), "check-ignore", tracked],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_t.returncode != 0, f"{tracked} should remain tracked (not ignored)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_example_template_verifies_on_cuda(tmp_path: Path):
    """Copy the shipped template into tmp_path and verify parity + FP32 accum + torch.compile."""
    repo_root = Path(__file__).resolve().parents[1]
    template = repo_root / "custom_kernels" / "example_unlocked_linear.py.template"
    dest = tmp_path / "example_unlocked_linear.py"
    shutil.copy2(template, dest)
    # Force activation in the test copy regardless of whether the runner GPU is locked or unlocked.
    text = dest.read_text(encoding="utf-8")
    text = text.replace("min_speedup=1.40", "min_speedup=0.01")
    dest.write_text(text, encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "trainer.training.custom_kernels",
            "--verify",
            "--dtype",
            "bf16",
            "--dir",
            str(tmp_path),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FP32 accumulation check: PASS" in proc.stdout
    assert "torch.compile(dynamic=True) fwd+bwd check: PASS" in proc.stdout
    assert "custom mm_nn parity" in proc.stdout and "PASS" in proc.stdout
