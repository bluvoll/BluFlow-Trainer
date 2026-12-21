"""Optimizer capabilities and upstream defaults, shared by CLI and GUI.

SDNQ 0.2.9 and torch-optimi 0.3.3. Keep this module free of GPU imports.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerSpec:
    family: str
    name: str
    betas: tuple[float, ...] = ()
    eps: float | None = None
    weight_decay: float = 0.01


OPTIMIZERS = {
    "adamw": OptimizerSpec("PyTorch", "AdamW", (0.9, 0.999), 1e-8),
    "mnd": OptimizerSpec("PyTorch", "MND", (0.925,), 1e-9, 0.0),
    "riemannion": OptimizerSpec("PyTorch", "Riemannion", (0.95, 0.999), 1e-8, 0.01),
    "adamw8bit": OptimizerSpec("SDNQ", "AdamW", (0.9, 0.999)),
    "adafactor": OptimizerSpec("SDNQ", "Adafactor", (-0.8, 0.999)),
    "came": OptimizerSpec("SDNQ", "CAME", (0.9, 0.999, 0.9999)),
    "lion": OptimizerSpec("SDNQ", "Lion", (0.9, 0.999)),
    "muon": OptimizerSpec("SDNQ", "Muon", (0.9, 0.999)),
    # Stateless: no betas/eps. Lives in the SDNQ family so use_kahan/state options and SDNQTensor
    # master weights work like the other SDNQ optimizers.
    "sinkgd": OptimizerSpec("SDNQ", "SinkGD", (), None, 0.0),
    "optimi_adam": OptimizerSpec("Optimi", "Adam", (0.9, 0.99), 1e-6, 0),
    "optimi_adamw": OptimizerSpec("Optimi", "AdamW", (0.9, 0.99), 1e-6),
    "optimi_adan": OptimizerSpec("Optimi", "Adan", (0.98, 0.92, 0.99), 1e-6, 0.02),
    "optimi_lion": OptimizerSpec("Optimi", "Lion", (0.9, 0.99), None, 0),
    "optimi_radam": OptimizerSpec("Optimi", "RAdam", (0.9, 0.99), 1e-6, 0),
    "optimi_ranger": OptimizerSpec("Optimi", "Ranger", (0.9, 0.99), 1e-6, 0),
    "optimi_sgd": OptimizerSpec("Optimi", "SGD", (), None, 0),
    "optimi_stableadamw": OptimizerSpec("Optimi", "StableAdamW", (0.9, 0.99), 1e-6),
}


def optimizer_defaults(kind):
    spec = OPTIMIZERS[kind]
    return dict(betas=spec.betas, eps=spec.eps, weight_decay=spec.weight_decay,
                use_kahan=False, kahan_sum=(False if kind == "optimi_adan" else "auto") if spec.family == "Optimi" else None,
                quantize_state=False, offload_state=False, momentum=0.0, gradient_release=False,
                fused_optimizer_groups=0, norm_mode=None, use_first_moment=False, sinkhorn_iterations=5,
                mnd_beta2=None, mnd_centered=True, mnd_num_sweeps=1, mnd_angular_ball=False,
                mnd_angular_ball_clip=1.0, mnd_cautious=False, mnd_lr_1d=None, mnd_compile_step=False)


def supports(kind, option):
    spec = OPTIMIZERS.get(kind)
    if spec is None:
        return False
    if option == "fused_optimizer_groups":
        return kind != "riemannion"
    if option == "sinkhorn_iterations":
        return kind == "sinkgd"
    if option in (
        "mnd_beta2",
        "mnd_centered",
        "mnd_num_sweeps",
        "mnd_angular_ball",
        "mnd_angular_ball_clip",
        "mnd_cautious",
        "mnd_lr_1d",
        "mnd_compile_step",
    ):
        return kind == "mnd"
    if option == "betas":
        return bool(spec.betas)
    if option == "norm_mode":
        return kind in ("adafactor", "came")
    if option == "use_first_moment":
        return kind == "adafactor"
    if option == "eps":
        return spec.eps is not None
    if option in ("use_kahan", "quantize_state", "offload_state"):
        return spec.family == "SDNQ" or kind == "mnd"
    if option in ("kahan_sum", "gradient_release"):
        return spec.family == "Optimi"
    if option == "momentum":
        return kind == "optimi_sgd"
    return True
