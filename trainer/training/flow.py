"""Rectified flow: x_t=(1-t)*latent+t*noise; target=noise-latent. Mage-Flow defaults to shift 6."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch


def time_shift(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    """Flux-style shift. Ported from diffusion-pipe."""
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    """Linear interpolation of mu against sequence length, from diffusion-pipe."""
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def apply_static_shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    """t' = (t*shift) / (1 + (shift-1)*t).

    shift > 1 biases toward larger t, i.e. noisier samples. This is the same map
    FlowMatchEulerDiscreteScheduler applies at inference with shift=3.0.
    """
    return (t * shift) / (1 + (shift - 1) * t)


def apply_flux_shift(t: torch.Tensor, latent_h: int, latent_w: int) -> torch.Tensor:
    """Resolution-dependent shift: larger images get pushed to higher noise.

    mu is interpolated against Mage-Flow's token count: latent_h * latent_w,
    since its transformer uses one token per latent pixel (patch size 1).
    """
    mu = get_lin_function(y1=0.5, y2=1.15)(latent_h * latent_w)
    return time_shift(mu, 1.0, t)


@dataclass
class FlowConfig:
    timestep_sample_method: str = "logit_normal"  # "logit_normal" | "uniform" | "moss"
    sigmoid_scale: float = 1.0
    logit_mean: float = 0.0
    normal_low_snr: bool = False
    cabal_shift: bool = False
    cabal_shift_offset: float = 0.0
    res_shift: bool = False          # resolution-aware SNR scaling: shift * sqrt(N/4096) or MOSS mu - 0.5*ln(N/4096)
    moss_mu: float = -1.09
    moss_std: float = 0.95
    moss_cutoff: float = 0.95
    moss_uniform_mix: float = 0.01
    moss_p_full: float = 0.0
    moss_steps: int = 1000
    shift: float | None = 6.0       # static shift; mutually exclusive with flux_shift
    flux_shift: bool = False         # resolution-dependent shift
    use_ot: bool = False             # cosine optimal-transport noise pairing
    dual_timestep: bool = False       # Self-Flow noising only; no teacher/EMA loss
    dual_timestep_mask_ratio: float = 0.25
    # How a curriculum phase's `t_range` restricts the draw. Inert without a curriculum.
    phase_mapping: str = "rescale"   # "rescale" | "truncate" -- see sample_timesteps

    # High-frequency token loss (see `hf_loss`). 0.0 = off, and off is bit-identical to the
    # feature not existing -- the term is gated in Python, allocates nothing, and draws no RNG.
    hf_scale: float = 0.0            # lambda
    hf_exponent: float = 1.0         # gamma; >1 concentrates on the highest-detail tokens
    hf_high_noise_snr_cut: float = 1.0 / 9.0
    hf_high_noise_min_weight: float = 0.1
    hf_high_noise_power: float = 1.0

    def __post_init__(self):
        for name in ('normal_low_snr', 'cabal_shift', 'res_shift'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'flow.{name} must be a boolean')
        for name in ('logit_mean', 'cabal_shift_offset'):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f'flow.{name} must be finite')
        if sum((self.cabal_shift, self.flux_shift, self.res_shift)) > 1:
            raise ValueError('Cabal, Flux, and resolution-aware SNR timestep shifts are mutually exclusive')
        if self.cabal_shift and self.shift is None:
            raise ValueError('Cabal shift needs a positive flow.shift anchor at 1024px')
        if self.res_shift and self.timestep_sample_method != "moss" and self.shift is None:
            raise ValueError('Resolution-aware SNR shift needs a positive flow.shift anchor at 1024px')
        if not 0 < self.dual_timestep_mask_ratio <= 0.5:
            raise ValueError("dual_timestep_mask_ratio must be in (0, 0.5]")
        if self.shift is not None and self.flux_shift:
            raise ValueError("set either `shift` or `flux_shift`, not both")
        # shift <= 0 is not "shift off" -- the map (t*shift)/(1+(shift-1)*t) sends every t to 0 at
        # shift=0 and goes negative below it. Either way the batch trains at t=0, where the input is
        # the clean latent and the velocity target is unpredictable noise: loss parks at 1.0 and the
        # run learns nothing while looking perfectly healthy. Omit the key for no shift.
        if self.shift is not None and (not math.isfinite(self.shift) or self.shift <= 0.0):
            raise ValueError(
                f"flow.shift must be > 0, got {self.shift}. shift={self.shift} does not mean "
                f"'no shift' -- it collapses every timestep to 0, which pins the loss at 1.0 and "
                f"trains on nothing. Remove the `shift` key entirely for no shift, or use 1.0 for "
                f"the identity map."
            )
        if self.timestep_sample_method not in ("logit_normal", "uniform", "moss"):
            raise ValueError(f"unknown timestep_sample_method: {self.timestep_sample_method}")
        if self.timestep_sample_method == "moss":
            if self.sigmoid_scale != 1.0 or self.shift != 1.0 or self.flux_shift or self.cabal_shift:
                raise ValueError("Kohaku MOSS sampling locks sigmoid_scale=1, shift=1 and "
                                 "flux_shift=false, cabal_shift=false; use moss_std for its distribution width")
        if not math.isfinite(self.moss_mu):
            raise ValueError("flow.moss_mu must be finite")
        if not math.isfinite(self.moss_std) or self.moss_std <= 0:
            raise ValueError("flow.moss_std must be finite and positive")
        if not 0 < self.moss_cutoff <= 1:
            raise ValueError("flow.moss_cutoff must be in (0, 1]")
        for name in ("moss_uniform_mix", "moss_p_full"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"flow.{name} must be in [0, 1]")
        if type(self.moss_steps) is not int or not 2 <= self.moss_steps <= 100000:
            raise ValueError("flow.moss_steps must be an integer in [2, 100000]")
        if self.timestep_sample_method == "moss":
            from .moss_timesteps import probability_table
            probability_table(self.moss_mu, self.moss_std, self.moss_cutoff,
                              self.moss_uniform_mix, self.moss_p_full, self.moss_steps)
        # `sigmoid_scale` is the width of the logistic squash applied to a normal draw. There is no
        # sigmoid in the uniform path, so the value would be read and discarded -- rejected rather
        # than ignored, because a config that says "widen the timestep distribution" and silently
        # does not is indistinguishable from one that works.
        if self.timestep_sample_method == "uniform" and self.sigmoid_scale != 1.0:
            raise ValueError(
                f"flow.sigmoid_scale={self.sigmoid_scale} only applies to "
                f"timestep_sample_method='logit_normal'; the uniform sampler has no sigmoid to "
                f"scale. Set timestep_sample_method='logit_normal' or drop sigmoid_scale."
            )
        if self.timestep_sample_method in ("uniform", "moss") and self.logit_mean != 0.0:
            import warnings
            warnings.warn(
                f"flow.logit_mean={self.logit_mean} has no effect when "
                f"timestep_sample_method={self.timestep_sample_method!r} (ignored).",
                UserWarning,
                stacklevel=2,
            )
        if not math.isfinite(self.sigmoid_scale) or self.sigmoid_scale <= 0.0:
            raise ValueError(f"flow.sigmoid_scale must be > 0, got {self.sigmoid_scale}")
        if self.phase_mapping not in ("rescale", "truncate"):
            raise ValueError(
                f"flow.phase_mapping must be 'rescale' or 'truncate', got {self.phase_mapping!r}")
        # OT needs an assignment solver. Without a working scipy solver the pairing cannot run;
        # validate eagerly at config time so broken installs fail upfront rather than mid-run.
        if self.use_ot:
            import importlib.util

            if importlib.util.find_spec("scipy") is None:
                raise ValueError(
                    "flow.use_ot = true needs scipy for linear_sum_assignment. Install it with "
                    "`uv sync --extra ot`, or set use_ot = false. (Without it the noise pairing "
                    "would fall back to the identity permutation and do nothing.)"
                )
            try:
                from scipy.optimize import linear_sum_assignment
            except Exception as exc:
                raise ValueError(
                    "flow.use_ot = true requires a working scipy.optimize.linear_sum_assignment "
                    f"solver, but importing it failed: {exc}"
                ) from exc
            if not callable(linear_sum_assignment):
                raise ValueError(
                    "flow.use_ot = true requires a callable scipy.optimize.linear_sum_assignment"
                )
        if not math.isfinite(self.hf_scale) or self.hf_scale < 0.0:
            raise ValueError(f"flow.hf_scale must be >= 0, got {self.hf_scale}")
        if not math.isfinite(self.hf_exponent) or self.hf_exponent <= 0.0:
            raise ValueError(f"flow.hf_exponent must be > 0, got {self.hf_exponent}")
        for name in ('hf_high_noise_snr_cut', 'hf_high_noise_power'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ValueError(f'flow.{name} must be finite and positive')
        if not math.isfinite(self.hf_high_noise_min_weight) or not 0 <= self.hf_high_noise_min_weight <= 1:
            raise ValueError('flow.hf_high_noise_min_weight must be in [0, 1]')

    def hf_gate_kwargs(self):
        return dict(snr_cut=self.hf_high_noise_snr_cut,
                    min_gate=self.hf_high_noise_min_weight, power=self.hf_high_noise_power)


def _draw(cfg: FlowConfig, n: int, latent_h: int, latent_w: int, device, generator=None) -> torch.Tensor:
    """One unrestricted draw of t in [0,1], distribution and shift applied."""
    # Keep default draws on CPU as before; an explicit generator owns its device.
    draw_device = generator.device if generator is not None else 'cpu'
    if cfg.timestep_sample_method == "logit_normal":
        t = torch.randn((n,), device=draw_device, generator=generator).to(device)
        logits = t * cfg.sigmoid_scale
        if cfg.logit_mean:
            logits = logits + cfg.logit_mean
        t = torch.sigmoid(logits)
    else:
        t = torch.rand((n,), device=draw_device, generator=generator).to(device)
        if cfg.timestep_sample_method == "moss":
            from .moss_timesteps import inverse_cdf
            t = inverse_cdf(t, cfg, latent_h, latent_w)

    # Shift is applied *before* any range mapping, matching the reference implementation. The
    # other order is not equivalent -- shift is nonlinear, so shifting a rescaled t bends the
    # distribution differently inside the phase than rescaling a shifted one.
    if cfg.cabal_shift or (cfg.res_shift and cfg.timestep_sample_method != "moss"):
        from .timestep_distribution import effective_shift
        t = apply_static_shift(t, effective_shift(cfg, latent_h, latent_w))
    elif cfg.shift is not None:
        t = apply_static_shift(t, cfg.shift)
    elif cfg.flux_shift:
        t = apply_flux_shift(t, latent_h, latent_w)
    return t


def sample_timesteps(
    cfg: FlowConfig,
    batch_size: int,
    latent_h: int,
    latent_w: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
    quantile: float | None = None,
    t_range: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Draw t in [0,1], shaped (B,).

    `quantile` replaces sampling with a fixed quantile of the distribution -- used for
    reproducible validation loss, so eval noise doesn't jitter between runs.

    `t_range` restricts the draw to a sub-range, which is how a curriculum phase asks for
    "low-noise only". Two inequivalent ways to honour it, selected by `cfg.phase_mapping`:

    * **rescale** (default, and what TrainTrain does): affinely map the whole distribution onto
      the range. Shape is preserved exactly -- every quantile is `span x` the full one -- so a
      phase is the same curve, squeezed. Measured for logit_normal(1.3) on [0, 0.6]: median
      0.499 -> 0.299.
    * **truncate**: keep the pretraining density and discard draws outside the range. The
      surviving mass is skewed toward the top of the range: same setup gives median 0.344.

    Neither is obviously right, which is why both exist. Note that truncation and rejection
    sampling are the *same* distribution, not two options -- rejection is just how truncation is
    implemented here.
    """
    lo, hi = (0.0, 1.0) if t_range is None else t_range

    def finish(values):
        if cfg.normal_low_snr:
            from .timestep_distribution import probability_law
            values = probability_law(cfg, latent_h, latent_w, t_range).adjust(values, generator)
        return values.to(dtype)

    if quantile is not None:
        if cfg.normal_low_snr:
            from .timestep_distribution import probability_law
            law = probability_law(cfg, latent_h, latent_w, t_range)
            if law.move_probability:
                value = law.quantile(quantile)
                return torch.full((batch_size,), value, device=device, dtype=dtype)
        # A deterministic probe, not a sample. Placed by linear interpolation in both mappings:
        # "the q-th quantile of a truncated distribution" would need the CDF of whatever
        # distribution is configured, and an eval probe only has to be *consistent*, not
        # distribution-faithful. Documented rather than silently differing from training.
        base = torch.full((batch_size,), quantile, device=device)
        if cfg.timestep_sample_method == "logit_normal":
            logits = torch.distributions.normal.Normal(0, 1).icdf(base) * cfg.sigmoid_scale
            if cfg.logit_mean:
                logits = logits + cfg.logit_mean
            base = torch.sigmoid(logits)
        elif cfg.timestep_sample_method == "moss":
            from .moss_timesteps import inverse_cdf
            base = inverse_cdf(base, cfg, latent_h, latent_w)
        if cfg.cabal_shift or (cfg.res_shift and cfg.timestep_sample_method != "moss"):
            from .timestep_distribution import effective_shift
            base = apply_static_shift(base, effective_shift(cfg, latent_h, latent_w))
        elif cfg.shift is not None:
            base = apply_static_shift(base, cfg.shift)
        elif cfg.flux_shift:
            base = apply_flux_shift(base, latent_h, latent_w)
        return (base * (hi - lo) + lo).to(dtype)

    if t_range is None or cfg.phase_mapping == "rescale":
        return finish(_draw(cfg, batch_size, latent_h, latent_w, device, generator) * (hi - lo) + lo)

    # Truncate by rejection. Draws are scalars, so rejected ones cost nothing measurable; the
    # bound exists so a range with negligible probability fails loudly instead of hanging.
    out = torch.empty(0, device=device)
    for _ in range(_TRUNCATE_MAX_ROUNDS):
        c = _draw(cfg, batch_size * 4, latent_h, latent_w, device, generator)
        out = torch.cat([out, c[(c >= lo) & (c <= hi)]])
        if out.numel() >= batch_size:
            return finish(out[:batch_size])
    raise RuntimeError(
        f"flow.phase_mapping='truncate' could not fill a batch from t_range [{lo}, {hi}]: that "
        f"range holds almost no probability under {cfg.timestep_sample_method} "
        f"(sigmoid_scale={cfg.sigmoid_scale}, shift={cfg.shift}). Widen the phase's t_range, "
        f"change the distribution, or use phase_mapping='rescale', which always fills."
    )


_TRUNCATE_MAX_ROUNDS = 64


def cosine_optimal_transport(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Reorder `y` so each row pairs with its most cosine-similar row in `x`.

    Straighter flow trajectories -> faster convergence. Fails explicitly if SciPy's
    `linear_sum_assignment` solver cannot be imported.
    """
    from scipy.optimize import linear_sum_assignment

    n = x.shape[0]
    if n < 2:
        return torch.arange(n, device=x.device)

    xn = torch.nn.functional.normalize(x.flatten(1).float(), dim=1)
    yn = torch.nn.functional.normalize(y.flatten(1).float(), dim=1)
    cost = -(xn @ yn.T)  # maximise similarity == minimise negative similarity

    _, col = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(col, device=x.device)


def prepare_flow_batch(
    latents: torch.Tensor,
    cfg: FlowConfig,
    generator: torch.Generator | None = None,
    quantile: float | None = None,
    stats: dict | None = None,
    t_range: tuple[float, float] | None = None,
    timestep_generator: torch.Generator | None = None,
    patch_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """latents (B,C,T,H,W) -> (noisy_latents, timesteps, target).

    target is the flow velocity `noise - x0`.

    `patch_size` divides the latent spatial dimensions into DiT tokens (`H // patch_size`,
    `W // patch_size`) for resolution-aware timestep shifts (e.g. Anima uses 8x Wan2.1 VAE
    latents with `patch_size=2`, yielding the same 16px DiT token grid as 16x/patch=1).

    `stats`, if given, is filled with diagnostics -- currently `ot_moved`, the fraction of rows the
    optimal-transport pairing actually reordered. That number is the only way to tell OT apart from
    a no-op: it is 0.0 at batch size 1 by construction, and would also be 0.0 if the solver were
    silently falling back to the identity permutation.
    """
    if type(patch_size) is not int or patch_size < 1:
        raise ValueError(f"patch_size must be a positive integer, got {patch_size!r}")
    latents = latents.float()
    b, _, _, h, w = latents.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"latent spatial size {(h, w)} is not divisible by patch_size={patch_size}")
    tok_h, tok_w = h // patch_size, w // patch_size

    t = sample_timesteps(
        cfg, b, tok_h, tok_w, device=latents.device, dtype=torch.float32,
        generator=timestep_generator if timestep_generator is not None else generator,
        quantile=quantile, t_range=t_range,
    )

    noise = torch.randn(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)

    if cfg.use_ot and b > 1:
        with torch.no_grad():
            perm = cosine_optimal_transport(latents, noise)
            if stats is not None:
                identity = torch.arange(b, device=perm.device)
                stats["ot_moved"] = (perm != identity).float().mean().item()
            noise = noise[perm]
    elif stats is not None and cfg.use_ot:
        stats["ot_moved"] = 0.0        # batch of 1: nothing to permute

    t_expanded = t.view(-1, 1, 1, 1, 1)
    noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
    target = noise - latents

    return noisy_latents, t, target


def effective_timesteps(t, second_t=None, token_mask=None):
    """Broadcastable per-pixel time, also used by x0 reconstruction in HF loss."""
    primary = t.view(-1, 1, 1, 1, 1)
    if second_t is None:
        return primary
    return torch.where(token_mask[:, None, None], second_t.view(-1, 1, 1, 1, 1), primary)


def prepare_training_flow_batch(latents, cfg, **kwargs):
    """Preserve ordinary RNG/output exactly when disabled; share one noise draw.

    Mage-Flow uses one image token per latent pixel. Both times use the same
    distribution, shift and curriculum range. OT pairing happens only once.
    """
    mask_generator = kwargs.pop('mask_generator', kwargs.get('generator'))
    noisy, t, target = prepare_flow_batch(latents, cfg, **kwargs)
    if not cfg.dual_timestep:
        return noisy, t, target, None, None
    b, _, _, h, w = latents.shape
    patch_size = kwargs.get('patch_size', 1)
    tok_h, tok_w = h // patch_size, w // patch_size
    if latents.shape[2] != 1:
        raise ValueError("Dual-timestep training currently supports images only")
    time_generator = kwargs.get('timestep_generator')
    if time_generator is None:
        time_generator = kwargs.get('generator')
    second = sample_timesteps(cfg, b, tok_h, tok_w, latents.device,
                              generator=time_generator,
                              quantile=kwargs.get('quantile'),
                              t_range=kwargs.get('t_range'))
    mask = torch.rand((b, h, w), device=latents.device,
                      generator=mask_generator) < cfg.dual_timestep_mask_ratio
    # Reuse already paired noise via velocity; do not independently re-noise tokens.
    noisy = latents.float() + effective_timesteps(t, second, mask) * target
    return noisy, t, target, second, mask


def flow_loss(
    model_pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Plain MSE against the velocity target.

    No per-timestep loss weighting: for rectified flow the uniform weighting is already the
    correct one, and the timestep *distribution* (logit-normal + shift) is what biases training
    toward particular noise levels. Adding weighting on top would double-count.
    """
    loss = (model_pred.float() - target.float()) ** 2

    if mask is not None:
        while mask.ndim < loss.ndim:
            mask = mask.unsqueeze(1)
        loss = loss * mask
        dims = tuple(range(1, loss.ndim))
        per_sample = loss.sum(dim=dims) / mask.expand_as(loss).sum(dim=dims).clamp(min=1)
        return per_sample.mean()

    return loss.mean()


# --------------------------------------------------------------------------------------------
# High-frequency token loss
#
# An auxiliary term that concentrates effort on the tokens carrying fine detail. Plain velocity
# MSE spreads its gradient uniformly over tokens, so flat regions -- which are most of an
# illustration -- dominate the signal by area, and the edges and texture that decide whether an
# image looks sharp contribute in proportion to how little of the frame they occupy. This term
# reweights the *same* error by each token's local Laplacian energy, measured on the clean target.
#
# Three properties are load-bearing and are not to be "improved":
#   * weights come from `clean` only, never from the prediction (they would otherwise be a term
#     the model can minimise by flattening its own output);
#   * the eps appears in numerator *and* denominator, so a flat latent degenerates to plain
#     per-token MSE instead of 0/0;
#   * nothing here draws from the RNG, so hf_scale=0 vs hf_scale>0 leaves the timestep and
#     caption-dropout streams bit-identical and same-seed runs stay comparable.
#
# Spec: high-frequency-token-loss.md.
# --------------------------------------------------------------------------------------------


def _laplacian_energy(x: torch.Tensor) -> torch.Tensor:
    """Squared 4-neighbour Laplacian, (B,C,H,W) -> (B,C,H,W).

    Replication padding is not a detail: with zero padding a *constant* input produces a spurious
    response on the boundary ring, which destroys the "flat latent degenerates to plain MSE"
    property. With replicate, a constant input gives exactly 0.
    """
    padded = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate")
    lap = (
        4.0 * x
        - padded[:, :, :-2, 1:-1] - padded[:, :, 2:, 1:-1]
        - padded[:, :, 1:-1, :-2] - padded[:, :, 1:-1, 2:]
    )
    return lap * lap


def _tokenize(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B,C,H,W) -> (B,N,C*patch*patch). Feature order within a token is irrelevant; only means
    are ever taken over the last axis."""
    b, c, h, w = x.shape
    cols = torch.nn.functional.unfold(x, kernel_size=patch, stride=patch)
    return cols.transpose(1, 2).reshape(b, (h // patch) * (w // patch), c * patch * patch)


def _validate_flux2_bn(
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
    *,
    source: str = "flux2_bn",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    if not isinstance(mean, torch.Tensor) or not isinstance(var, torch.Tensor):
        raise ValueError(f"{source}: running_mean and running_var must be torch.Tensors")
    mean = mean.detach().float().cpu().contiguous()
    var = var.detach().float().cpu().contiguous()
    eps = float(eps)
    if mean.ndim != 1 or var.ndim != 1 or mean.shape != var.shape or mean.numel() == 0:
        raise ValueError(
            f"{source}: expected matching 1D non-empty BN stats, got {tuple(mean.shape)} and {tuple(var.shape)}"
        )
    if mean.numel() % 4 != 0:
        raise ValueError(f"{source}: channel count must be divisible by 4, got {mean.numel()}")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"{source}: batch_norm_eps must be finite and >= 0, got {eps}")
    if not torch.isfinite(mean).all() or not torch.isfinite(var).all():
        raise ValueError(f"{source}: BN running_mean and running_var must be finite")
    if (var < 0).any() or not ((var + eps) > 0).all():
        raise ValueError(f"{source}: BN running_var must be >= 0 with running_var + eps > 0")
    return mean, var, eps


def _read_flux2_bn_eps(config_path: Path) -> float:
    if not config_path.is_file():
        return 1e-4
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{config_path}: expected JSON object for VAE config")
    raw = data.get("batch_norm_eps")
    return 1e-4 if raw is None else float(raw)


def _load_bn_from_safetensors(path: Path, eps: float) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        mean_key = var_key = None
        for key in f.keys():
            norm = key.removeprefix("first_stage_model.").removeprefix("module.")
            if norm == "bn.running_mean":
                mean_key = key
            elif norm == "bn.running_var":
                var_key = key
        if mean_key is None and var_key is None:
            return None
        if mean_key is None or var_key is None:
            missing = "bn.running_mean" if mean_key is None else "bn.running_var"
            raise ValueError(f"{path}: incomplete FLUX.2 BN stats (missing {missing})")
        mean = f.get_tensor(mean_key)
        var = f.get_tensor(var_key)
    return _validate_flux2_bn(mean, var, eps, source=str(path))


def load_flux2_bn_stats(source: object) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Extract `(running_mean, running_var, eps)` for FLUX.2 VAE latent denormalization.

    Accepts a loaded VAE module exposing `.bn`, a VAE directory, a model directory containing
    `vae/`, or a standalone FLUX.2 VAE `.safetensors` file (header-only lookup; does not load
    VAE conv weights). Returns `None` if `source` is `None`, missing on disk, or has no `bn.*`
    tensors (e.g. Mage-VAE). Raises `ValueError` on partial or corrupted BN statistics.
    """
    if source is None:
        return None
    if not isinstance(source, (str, Path)):
        bn = getattr(source, "bn", None)
        if bn is None:
            return None
        mean = getattr(bn, "running_mean", None)
        var = getattr(bn, "running_var", None)
        if mean is None or var is None:
            raise ValueError("FLUX.2 VAE bn must expose running_mean and running_var")
        eps = float(getattr(bn, "eps", 1e-4))
        return _validate_flux2_bn(mean, var, eps, source="vae.bn")

    text = str(source).strip()
    if not text:
        return None
    p = Path(text)
    if not p.exists():
        return None

    if p.is_file():
        if p.suffix != ".safetensors":
            return None
        eps = _read_flux2_bn_eps(p.parent / "config.json") if p.name == "diffusion_pytorch_model.safetensors" else 1e-4
        return _load_bn_from_safetensors(p, eps)

    if not p.is_dir():
        return None

    vae_dir = p
    single = vae_dir / "diffusion_pytorch_model.safetensors"
    index = vae_dir / "diffusion_pytorch_model.safetensors.index.json"
    if not single.is_file() and not index.is_file() and (p / "vae").is_dir():
        vae_dir = p / "vae"
        single = vae_dir / "diffusion_pytorch_model.safetensors"
        index = vae_dir / "diffusion_pytorch_model.safetensors.index.json"

    eps = _read_flux2_bn_eps(vae_dir / "config.json")
    if single.is_file():
        return _load_bn_from_safetensors(single, eps)

    if index.is_file():
        from safetensors import safe_open

        data = json.loads(index.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index}: invalid safetensors index weight_map")
        mean_entry = var_entry = None
        for key, shard in weight_map.items():
            norm = key.removeprefix("first_stage_model.").removeprefix("module.")
            if norm == "bn.running_mean":
                mean_entry = (key, shard)
            elif norm == "bn.running_var":
                var_entry = (key, shard)
        if mean_entry is None and var_entry is None:
            return None
        if mean_entry is None or var_entry is None:
            missing = "bn.running_mean" if mean_entry is None else "bn.running_var"
            raise ValueError(f"{index}: incomplete FLUX.2 BN stats (missing {missing})")
        with safe_open(str(vae_dir / mean_entry[1]), framework="pt", device="cpu") as f:
            mean = f.get_tensor(mean_entry[0])
        with safe_open(str(vae_dir / var_entry[1]), framework="pt", device="cpu") as f:
            var = f.get_tensor(var_entry[0])
        return _validate_flux2_bn(mean, var, eps, source=str(index))

    return None


def _mask_to_tokens(mask: torch.Tensor, b: int, h: int, w: int, patch: int) -> torch.Tensor:
    """Normalize a token-level `(B,N)` or spatial mask to `(B,N)` float32 token weights."""
    n = (h // patch) * (w // patch)
    m = mask.detach().float()
    if m.ndim == 2 and m.shape == (b, n):
        return m
    if m.ndim == 3 and m.shape == (b, h, w):
        m = m.unsqueeze(1)
    elif m.ndim == 5 and m.shape == (b, 1, 1, h, w):
        m = m.reshape(b, 1, h, w)
    elif m.ndim == 4 and m.shape == (b, 1, h, w):
        pass
    else:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} is incompatible with clean {(b, h, w)} and patch {patch}"
        )
    return _tokenize(m, patch).mean(dim=-1)


def hf_token_weights(
    clean: torch.Tensor,
    patch: int,
    exponent: float,
    eps: float = 1e-6,
    *,
    mask: torch.Tensor | None = None,
    unpack_2x2: bool = False,
    flux2_bn: tuple[torch.Tensor, torch.Tensor, float] | None = None,
) -> torch.Tensor:
    """Per-token detail weights from the clean target, (B,C,H,W) -> (B,N), per-sample mean 1.

    The mean-1 rescale keeps the term's scale comparable to a plain x0-MSE for any `exponent`, so
    `hf_scale` means the same thing as `hf_exponent` is tuned.

    When `unpack_2x2=True` (and `C % 4 == 0`), reverses optional `flux2_bn` `(mean, var, eps)`,
    unpacks 2x2-packed FLUX.2 latents via `pixel_shuffle(..., 2)` onto the 8px grid, computes
    `_laplacian_energy` there, and area-averages back onto the `(H // patch) * (W // patch)` token
    grid via `patch * 2`.

    Weights are computed in log-domain (shifted by the per-sample maximum) so arbitrarily large
    exponents stay finite. When `mask` is provided, normalization is restricted to supervised
    tokens (`m_tok > 0`) so outside-mask detail cannot collapse weights on smooth masked regions.
    """
    if clean.ndim != 4:
        raise ValueError(f"hf_token_weights expects 4D (B,C,H,W), got {tuple(clean.shape)}")
    b, c, h, w = clean.shape
    if patch < 1 or h % patch or w % patch:
        raise ValueError(f"latent {h}x{w} is not divisible by the patch size {patch}")
    if not math.isfinite(exponent) or exponent < 0.0:
        raise ValueError(f"hf_exponent must be finite and >= 0, got {exponent}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")

    z = clean.detach().float()
    if flux2_bn is not None and not unpack_2x2:
        raise ValueError("flux2_bn requires unpack_2x2=True")

    if unpack_2x2 and c % 4 == 0:
        if flux2_bn is not None:
            mean, var, bn_eps = flux2_bn
            if mean.ndim != 1 or var.ndim != 1 or mean.shape != (c,) or var.shape != (c,):
                raise ValueError(
                    f"flux2_bn stats shape mismatch: expected ({c},), got {tuple(mean.shape)} and {tuple(var.shape)}"
                )
            bn_eps = float(bn_eps)
            if not math.isfinite(bn_eps) or bn_eps < 0.0:
                raise ValueError(f"flux2_bn eps must be finite and >= 0, got {bn_eps}")
            std = (var.detach().to(device=z.device, dtype=z.dtype) + bn_eps).sqrt().view(1, c, 1, 1)
            mean_t = mean.detach().to(device=z.device, dtype=z.dtype).view(1, c, 1, 1)
            z = z * std + mean_t
        z_unpacked = torch.nn.functional.pixel_shuffle(z, 2)
        detail = _tokenize(_laplacian_energy(z_unpacked), patch * 2).mean(dim=-1)
    else:
        if flux2_bn is not None:
            raise ValueError(f"unpack_2x2 with flux2_bn requires channels divisible by 4, got {c}")
        detail = _tokenize(_laplacian_energy(z), patch).mean(dim=-1)

    log_d = torch.log(detail + eps)
    if mask is None:
        scaled = exponent * (log_d - log_d.max(dim=-1, keepdim=True).values)
        raw = torch.exp(scaled)
        return raw / raw.mean(dim=-1, keepdim=True)

    m_tok = _mask_to_tokens(mask, b, h, w, patch).to(device=detail.device, dtype=detail.dtype)
    support = m_tok > 0
    has_support = support.any(dim=-1, keepdim=True)
    masked_log_d = log_d.masked_fill(~support, float("-inf"))
    log_max = masked_log_d.max(dim=-1, keepdim=True).values
    log_max = torch.where(has_support, log_max, torch.zeros_like(log_max))
    scaled = torch.where(support, exponent * (log_d - log_max), torch.zeros_like(log_d))
    raw = torch.where(support, torch.exp(scaled), torch.zeros_like(log_d))

    m_pos = torch.where(support, m_tok, torch.zeros_like(m_tok))
    m_sum = m_pos.sum(dim=-1, keepdim=True)
    wm_sum = (raw * m_pos).sum(dim=-1, keepdim=True)
    valid = has_support & (wm_sum > 0)
    safe_wm = torch.where(valid, wm_sum, torch.ones_like(wm_sum))
    return torch.where(valid, raw * (m_sum / safe_wm), torch.zeros_like(raw))


def hf_snr_gate(timesteps, snr_cut=1.0/9.0, min_gate=0.1, power=1.0):
    """HF-only high-noise attenuation; preserves scalar or spatial timestep shape."""
    t = timesteps.detach().float().clamp(0,1)
    snr = ((1-t)/t.clamp_min(1e-6)).square()
    return (snr/snr_cut).clamp(max=1).pow(power).clamp(min=min_gate,max=1)


def hf_loss(
    model_pred: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    timesteps: torch.Tensor,
    patch: int,
    exponent: float,
    mask: torch.Tensor | None = None,
    *,
    snr_cut: float | None = None,
    min_gate: float = 0.1,
    power: float = 1.0,
    unpack_2x2: bool = False,
    flux2_bn: tuple[torch.Tensor, torch.Tensor, float] | None = None,
) -> torch.Tensor:
    """Detail-weighted MSE on the *predicted clean estimate*, for 5D (B,C,T,H,W) latents with T=1.

    Tweedie for this parameterisation: with `x_t = (1-t)*x0 + t*noise` and `v = noise - x0`,
    `x_t - t*v` collapses exactly to `x0`, so `x0_hat = noisy - t*pred`.

    Deliberately on the x0 side rather than the velocity side: `||x0_hat - x0||^2 = t^2 * ||v -
    v_target||^2` elementwise, and content weighting is only meaningful on the clean estimate --
    at low t the velocity target is noise-dominated and "which token has detail" says nothing
    about it. The t^2 factor makes the term weak at small t; that is accepted, not compensated,
    A supplied SNR gate attenuates high-noise tokens without renormalizing it away.
    Direct callers can omit snr_cut for the historical ungated result; the trainer
    passes its configured gate (default cutoff 1/9, floor 0.1, power 1).

    For 2x2-packed FLUX.2 128ch latents (e.g. MOSS-Image), pass `unpack_2x2=True` (and optional
    `flux2_bn=(running_mean, running_var, eps)` from `load_flux2_bn_stats`) so Laplacian energy is
    measured on the unpacked 8px grid before area-pooling back to model tokens.
    """
    b, c, t_dim, h, w = clean.shape
    if t_dim != 1:
        raise ValueError(f"hf loss expects a single latent frame, got T={t_dim}")
    if h % patch or w % patch:
        raise ValueError(f"latent {h}x{w} is not divisible by the patch size {patch}")

    clean = clean.detach().reshape(b, c, h, w).float()
    times = timesteps.detach().float()
    if times.ndim == 1:
        times = times.view(-1, 1, 1, 1, 1)
    x0_pred = noisy.detach().float() - times * model_pred.float()
    x0_pred = x0_pred.reshape(b, c, h, w)

    m_tok = None
    if mask is not None:
        m_tok = _mask_to_tokens(mask, b, h, w, patch).to(device=clean.device, dtype=torch.float32)

    # `clean` is data and carries no grad, so the weights are already constant; detach anyway so a
    # future change that puts the target in the graph cannot silently start training the weights.
    with torch.no_grad():
        w_tok = hf_token_weights(
            clean,
            patch,
            exponent,
            mask=m_tok,
            unpack_2x2=unpack_2x2,
            flux2_bn=flux2_bn,
        )

    per_token = _tokenize(x0_pred - clean, patch).square().mean(dim=-1)
    if snr_cut is not None and min_gate != 1.0:
        # A spatial map is needed for dual-timestep noising. Pool over the same
        # model token as the residual; Mage-Flow's token patch size is one.
        gate = hf_snr_gate(times, snr_cut, min_gate, power).expand(b,1,1,h,w)
        per_token = per_token * _tokenize(gate.reshape(b,1,h,w),patch).mean(dim=-1)

    if m_tok is None:
        return (w_tok * per_token).mean(dim=-1).mean()

    # Pool the mask to token resolution the same way the loss is tokenized, so a partially
    # feathered token contributes in proportion to how much of it is supervised. Weights were
    # normalized over the supervised support above; guard only true zero-mask denominators so a
    # small supervised region is never crushed by an arbitrary floor.
    with torch.no_grad():
        wm = w_tok * m_tok.clamp_min(0.0)
        den = wm.sum(dim=-1, keepdim=True)
        safe_den = torch.where(den > 0, den, torch.ones_like(den))
        norm_w = torch.where(den > 0, wm / safe_den, torch.zeros_like(wm))
    return (norm_w * per_token).sum(dim=-1).mean()
