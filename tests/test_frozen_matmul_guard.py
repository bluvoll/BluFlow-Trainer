import copy

import pytest
import torch
import torch.nn.functional as F

from trainer.training.config import load_config


@pytest.mark.parametrize("matmul", ["true", "false", '"auto"'])
def test_frozen_adapter_matmul_requires_input_gradients(tmp_path, matmul):
    path = tmp_path / "config.toml"
    path.write_text(
        '[dataset]\npath="/unused"\n'
        '[adapter]\nkind="lycoris_lora"\n'
        f'[quant]\nmode="frozen"\nuse_quantized_matmul={matmul}\n'
    )
    if matmul == "true":
        with pytest.raises(ValueError, match="input-gradient path"):
            load_config(path)
    else:
        load_config(path)


@pytest.mark.parametrize(
    "quant_kwargs",
    [
        {"preset": "standard"},
        {"mode": "frozen", "weights_dtype": "uint8", "use_quantized_matmul": "auto"},
    ],
)
def test_frozen_storage_only_sdnq_preserves_input_and_upstream_lora_gradients(quant_kwargs):
    from trainer.modeling.moss_image import MOSSImage, MOSSParams
    from trainer.training.params import AdapterConfig, apply_adapter
    from trainer.training.quant import QuantConfig, quantize_module, quantized_layer_report

    torch.manual_seed(0)
    base = MOSSImage(
        MOSSParams(
            dim=128,
            ffn_dim=192,
            num_heads=4,
            num_layers=5,
            text_dim=64,
            latent_channels=8,
        )
    ).to(torch.bfloat16)
    ref = copy.deepcopy(base)
    model = copy.deepcopy(base)

    model = quantize_module(model, QuantConfig(**quant_kwargs), torch.device("cpu"), torch.bfloat16)
    # MOSS protects layers.0 and the last 2 blocks (layers.3, layers.4), quantizing layers.1 and layers.2 (12 linears).
    assert quantized_layer_report(model)[0] == 12

    # Direct input-gradient check through quantized frozen projections before attaching adapters.
    for proj_name, width in (("o", 128), ("ffn_down", 192)):
        h = torch.randn(2, width, dtype=torch.bfloat16, requires_grad=True)
        out = model.layers[1].proj[proj_name](h)
        assert out.requires_grad, f"layers.1.proj.{proj_name} detached input gradients"
        out.float().square().mean().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert h.grad.float().norm().item() > 0

    adapter_cfg = AdapterConfig(
        kind="lora", rank=4, alpha=4, dtype="float32", moss_train_text_refiner=False
    )
    for m in (ref, model):
        torch.manual_seed(123)
        apply_adapter(m, adapter_cfg)
        m.configure_execution(False)

    torch.manual_seed(7)
    x_in = torch.randn(1, 8, 1, 2, 2, dtype=torch.bfloat16)
    t = torch.tensor([0.5])
    text = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    mask = torch.ones(1, 4, dtype=torch.bool)

    ref_x = x_in.detach().clone().requires_grad_(True)
    ref_out = ref([ref_x], t, (text, mask))[0]
    sum(y.float().square().mean() for y in ref_out).backward()

    std_x = x_in.detach().clone().requires_grad_(True)
    std_out = model([std_x], t, (text, mask))[0]
    sum(y.float().square().mean() for y in std_out).backward()

    assert std_x.grad is not None and torch.isfinite(std_x.grad).all()
    assert std_x.grad.float().norm().item() > 0

    ref_params = dict(ref.named_parameters())
    std_params = dict(model.named_parameters())
    assert all(not p.requires_grad for n, p in std_params.items() if "lora_" not in n)

    for layer_idx in (1, 2):
        for proj in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
            name = f"layers.{layer_idx}.proj.{proj}.lora_B.default.weight"
            ref_grad = ref_params[name].grad
            std_grad = std_params[name].grad
            assert std_grad is not None and torch.isfinite(std_grad).all(), f"missing/nonfinite grad on {name}"
            ref_norm = ref_grad.float().norm().item()
            std_norm = std_grad.float().norm().item()
            assert std_norm > 0, f"zero gradient on {name} (storage-only SDNQ severed backprop)"
            assert 0.3 * ref_norm < std_norm < 3.0 * ref_norm, (
                f"unexpected grad scale on {name}: standard={std_norm:.4e} vs none={ref_norm:.4e}"
            )
            cos = F.cosine_similarity(ref_grad.float().flatten(), std_grad.float().flatten(), dim=0).item()
            assert cos > 0.85, f"low grad cosine on {name}: {cos:.4f}"
