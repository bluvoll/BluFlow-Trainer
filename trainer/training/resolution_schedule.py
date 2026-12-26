"""Update shares, whole-epoch shares, and explicit epochs for staged MOSS/Anima training."""
from dataclasses import dataclass, field
import math

MAX_STAGE_LR_MUL = 3.0


def stage_warmup_steps(requested: int, updates: int) -> int:
    """Leave room for the peak and a decay update when the tier is very short."""
    return min(max(0, requested), max(0, updates - 2))


@dataclass
class ResolutionStage:
    resolution: int
    share: float | None = None
    lr_mul: float = 1.0
    epochs: float | None = None

    def __post_init__(self):
        if type(self.resolution) is not int or self.resolution <= 0:
            raise ValueError('Stage resolution must be a positive integer')
        if self.share is not None and (isinstance(self.share, bool) or not math.isfinite(self.share) or self.share <= 0):
            raise ValueError('Stage share must be finite and positive')
        if self.epochs is not None and (isinstance(self.epochs, bool) or not math.isfinite(self.epochs) or self.epochs <= 0):
            raise ValueError('Stage epochs must be finite and positive')
        if type(self.lr_mul) not in (int, float) or not 0 < self.lr_mul <= MAX_STAGE_LR_MUL:
            raise ValueError(f'Stage lr_mul must be greater than zero and at most {MAX_STAGE_LR_MUL} (300%)')


@dataclass
class ResolutionSchedule:
    enabled: bool = False
    save_stage_end: bool = True
    stages: list = field(default_factory=list)
    unit: str = 'steps'
    restart_lr_each_stage: bool = False

    def __post_init__(self):
        if self.unit not in ('steps', 'epochs', 'stage_epochs'):
            raise ValueError('resolution_schedule.unit must be steps, epochs or stage_epochs')
        if type(self.enabled) is not bool or type(self.save_stage_end) is not bool:
            raise ValueError('Resolution schedule enabled/save_stage_end must be booleans')
        if type(self.restart_lr_each_stage) is not bool:
            raise ValueError('resolution_schedule.restart_lr_each_stage must be a boolean')
        self.stages = [ResolutionStage(**s) if isinstance(s, dict) else s for s in self.stages]
        if not all(isinstance(s, ResolutionStage) for s in self.stages):
            raise ValueError('resolution_schedule.stages must contain resolution/share tables')
        if self.enabled:
            self._validate_durations()
            if len({s.resolution for s in self.stages}) != len(self.stages):
                raise ValueError('Each resolution must appear once in the stage plan')

    @property
    def epoch_based(self):
        return self.unit in ('epochs', 'stage_epochs')

    def _validate_durations(self):
        if self.unit == 'stage_epochs':
            if not self.stages or any(s.epochs is None or s.share is not None for s in self.stages):
                raise ValueError('Explicit stage epochs require epochs on every stage and no shares')
        elif (not self.stages or any(s.share is None or s.epochs is not None for s in self.stages)
              or not math.isclose(sum(s.share for s in self.stages), 1, abs_tol=1e-9)):
            raise ValueError('Resolution stage shares must sum to 1; use stage_epochs for explicit durations')

    def budgets(self, steps):
        self._validate_durations()
        if self.unit == 'stage_epochs':
            return [s.epochs for s in self.stages]
        if type(steps) is not int or steps <= 0:
            raise ValueError(f'Staged resolution training requires a positive train.{"epochs" if self.unit == "epochs" else "max_steps"}')
        exact = [steps * s.share / sum(p.share for p in self.stages) for s in self.stages]
        result = [math.floor(x) for x in exact]
        order = sorted(range(len(result)), key=lambda i: (-(exact[i] - result[i]), i))
        for i in order[:steps - sum(result)]:
            result[i] += 1
        if any(x < 1 for x in result):
            raise ValueError(f'Every resolution stage must receive at least one {"epoch" if self.unit == "epochs" else "update"}')
        return result

    def validate(self, cfg):
        if not self.enabled:
            if cfg.train.pack_resolutions and cfg.train.pack_mode == "samples" and isinstance(cfg.train.batch_size, dict):
                raise ValueError('Packed per-tier batch sizes require resolution_schedule.enabled=true')
            return
        if cfg.train.pack_mode == "tokens":
            raise ValueError("Staged resolution training uses per-tier batch sizes; set train.pack_mode='samples'")
        from ..modeling.loader import resolve_model_family
        if resolve_model_family(
            cfg.train.model_path, cfg.train.model_family, transformer_path=cfg.train.transformer_path
        ) not in ('moss_image', 'anima'):
            raise ValueError('Staged resolution training currently supports MOSS and Anima only')
        if cfg.adapter.kind not in ('none', 'lora', 'lokr', 'lycoris_lora') or (cfg.adapter.kind == 'lycoris_lora' and cfg.adapter.lycoris_algo not in ('locon', 'lokr')):
            raise ValueError('Staged resolution training requires full finetuning, PEFT LoRA/LoKr or LyCORIS LoCon/LoKr')
        self.budgets(cfg.train.epochs if self.unit == 'epochs' else cfg.train.max_steps)
        if not cfg.train.pack_resolutions or cfg.train.attention_backend not in ('sdpa', 'torch_varlen', 'flash_attn_2'):
            raise ValueError(
                "Staged resolution training requires packing and attention_backend in 'sdpa', 'torch_varlen', or 'flash_attn_2'"
            )
        if not isinstance(cfg.train.batch_size, dict):
            raise ValueError('Staged resolution training requires per-tier train.batch_size')
        tiers = set(cfg.dataset.tiers)
        if {s.resolution for s in self.stages} != tiers or set(cfg.train.batch_size) != tiers:
            raise ValueError('Stage resolutions, dataset tiers and batch_size keys must match')
        if cfg.curriculum or cfg.flow.use_ot or cfg.self_flow.enabled or cfg.optimizer.gradient_release or cfg.optimizer.fused_optimizer_groups > 0 or cfg.perceptual.enabled or cfg.adversarial.enabled or cfg.preserve.enabled or cfg.rti.enabled:
            raise ValueError('Staged resolutions cannot combine with curriculum, OT, Self-Flow, gradient release, fused optimizer groups, perceptual/adversarial loss, preservation or RTI')
        if cfg.dataset.source != 'latents':
            raise ValueError('Staged resolutions initially require cached latents for all tiers')
