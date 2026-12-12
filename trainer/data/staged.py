"""Rank-sharded, full-size batches from a single tier's deterministic sample stream."""
import hashlib
import json
import random
import math
import warnings
from dataclasses import asdict
from pathlib import Path
from .dataset import BucketBatchSampler, resume_caption_fields
from ..training.stage_plan import resolve_stage_plan


def _source_id(entry, idx):
    key = getattr(entry, 'source_key', '')
    path = getattr(entry, 'path', None) or getattr(entry, 'latent_path', None)
    if key:
        return (str(Path(path).parent) if path is not None else '', key)
    if path is not None:
        return str(path)
    return idx


def validate_stage_sources(dataset, schedule):
    """Validate staged tier coverage and warn when dedup leaves a sparse upper stage."""
    indices_by_res = {
        s.resolution: [i for i, e in enumerate(dataset.entries) if e.resolution == s.resolution]
        for s in schedule.stages
    }
    tier_collapse = getattr(getattr(dataset, 'config', None), 'tier_collapse', None)
    empty = [s.resolution for s in schedule.stages if not indices_by_res[s.resolution]]
    if empty:
        tiers = ', '.join(f'{r}px' for r in empty)
        if tier_collapse == 'dedup':
            raise ValueError(
                f"Every resolution stage needs at least one eligible sample: stage(s) {tiers} "
                f"have 0 entries under dataset.tier_collapse='dedup' (no source exceeded the "
                f"prior tier's bucket). Lower the top tier or set dataset.tier_collapse = 'repeat'."
            )
        raise ValueError(
            f"Every resolution stage needs at least one eligible sample: stage(s) {tiers} "
            f"have 0 entries. Lower the top tier or set dataset.tier_collapse = 'repeat'."
        )

    if tier_collapse == 'dedup' and len(schedule.stages) > 1 and dataset.entries:
        total_sources = len({_source_id(e, i) for i, e in enumerate(dataset.entries)})
        min_res = min(s.resolution for s in schedule.stages)
        if total_sources > 0:
            for s in schedule.stages:
                if s.resolution <= min_res:
                    continue
                stage_sources = len({
                    _source_id(dataset.entries[i], i) for i in indices_by_res[s.resolution]
                })
                if 0 < stage_sources and stage_sources * 5 < total_sources:
                    pct = 100.0 * stage_sources / total_sources
                    warnings.warn(
                        f"Stage {s.resolution}px retains only {stage_sources}/{total_sources} "
                        f"unique sources ({pct:.1f}%) under dataset.tier_collapse='dedup'. "
                        f"This upper stage will train on a small high-res subset; lower the top "
                        f"tier or set dataset.tier_collapse = 'repeat' to include collapsed "
                        f"sources at their lower-res buckets.",
                        UserWarning,
                        stacklevel=3,
                    )
    return indices_by_res


class StagedBatchSampler(BucketBatchSampler):
    def __init__(self, dataset, batch_size, schedule, steps, *, seed=0, rank=0, world=1, accumulation=1):
        super().__init__(dataset, batch_size, seed=seed)
        self.schedule = schedule
        self.budgets = schedule.budgets(steps)
        self.rank, self.world, self.accumulation = rank, world, accumulation
        self.indices = validate_stage_sources(dataset, schedule)
        self.epoch_mode = schedule.epoch_based
        self.epoch_budgets = list(self.budgets) if self.epoch_mode else None

        def _nominal_count(resolution):
            c0 = len(self._indices(0, resolution))
            if c0 > 0:
                return c0
            if getattr(dataset, 'weighted', False):
                for ep in range(1, 64):
                    c = len(self._indices(ep, resolution))
                    if c > 0:
                        return c
            return 0

        nominal_counts = {s.resolution: _nominal_count(s.resolution) for s in schedule.stages}
        empty_nominal = [s.resolution for s in schedule.stages if nominal_counts[s.resolution] <= 0]
        if empty_nominal:
            tiers = ', '.join(f'{r}px' for r in empty_nominal)
            raise ValueError(
                f"Every resolution stage needs at least one eligible sample: stage(s) {tiers} "
                f"have 0 eligible entries. Lower the top tier or set dataset.tier_collapse = 'repeat'."
            )
        self.plan = resolve_stage_plan(schedule, steps, nominal_counts,
                                      self._by_tier, world, accumulation)
        if self.epoch_mode:
            self.epoch_counts = [len(row['epoch_samples']) for row in self.plan]
            self.epoch_batches = [math.ceil(nominal_counts[s.resolution] /
                                           (self._by_tier[s.resolution] * world)) for s in schedule.stages]
            if getattr(dataset, 'weighted', False):
                # Cumulative fractional `num_repeats` can yield varying (or zero) sample counts
                # across epochs; align per-epoch slices and microbatches with each epoch's actual stream.
                for stage_idx, (stage_cfg, row) in enumerate(zip(schedule.stages, self.plan)):
                    res = stage_cfg.resolution
                    bs = self._by_tier[res]
                    global_batch = bs * world
                    duration = row['epochs']
                    whole_epochs = math.floor(duration)
                    fraction = duration - whole_epochs
                    first_epoch = sum(self.epoch_counts[:stage_idx])
                    actual_slices = []
                    for local in range(len(row['epoch_samples'])):
                        actual_n = len(self._indices(first_epoch + local, res))
                        if local < whole_epochs:
                            actual_slices.append(actual_n)
                        else:
                            actual_slices.append(
                                0 if actual_n == 0 else max(1, math.ceil(fraction * actual_n - 1e-9))
                            )
                    if actual_slices != row['epoch_samples']:
                        if sum(actual_slices) <= 0:
                            raise ValueError('Every resolution stage needs at least one eligible sample')
                        actual_micro = [
                            0 if size == 0 else math.ceil(size / global_batch)
                            for size in actual_slices
                        ]
                        updates = sum(
                            0 if m == 0 else math.ceil(m / accumulation) for m in actual_micro
                        )
                        requested = sum(actual_slices)
                        images = sum(actual_micro) * global_batch if world > 1 else requested
                        row['epoch_samples'] = actual_slices
                        row['epoch_microbatches'] = actual_micro
                        row['steps'] = updates
                        row['images'] = images
                        row['padding'] = images - requested
                        row['equivalent_epochs'] = images / row['entries']
            self.budgets = [row['steps'] for row in self.plan]
            if any(b == 0 for b in self.epoch_batches):
                raise ValueError('Every resolution stage needs at least one eligible sample')
        self.stage = self.cursor = self.count = 0
        files = {}
        entries = []
        for e in dataset.entries:
            path = str(Path(e.latent_path).resolve())
            if path not in files:
                st = Path(path).stat()
                files[path] = (st.st_size, st.st_mtime_ns)
            entries.append((path, e.bucket, e.resolution, *resume_caption_fields(e)))
        payload = dict(
            entries=entries, files=files, budgets=self.budgets,
            resolutions=[s.resolution for s in schedule.stages], batch_size=batch_size,
            world=world, accumulation=accumulation, seed=seed,
        )
        if self.epoch_mode or getattr(dataset, 'weighted', False):
            payload.update(version=2, unit=schedule.unit, epochs=self.epoch_budgets,
                           weighting=asdict(dataset.config)
                           if getattr(dataset, 'weighted', False) else None)
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True, default=sorted).encode()).hexdigest()

    def _indices(self, epoch, resolution):
        return (self.dataset.epoch_indices(epoch, resolution) if getattr(self.dataset, 'weighted', False)
                else self.indices[resolution])

    def _order(self, epoch, stage):
        indices = self._indices(epoch, self.schedule.stages[stage].resolution)
        visits, order = {}, []
        for i in indices:
            occurrence = visits.get(i, 0)
            visits[i] = occurrence + 1
            sample = (i, epoch + 1000003 * stage, None, None)
            order.append(sample + (occurrence,) if getattr(self.dataset, 'weighted', False) else sample)
        random.Random(self.seed + 1000003 * stage + 9176 * epoch).shuffle(order)
        return order

    def configure_epoch(self, stage, epoch, cursor=0):
        self.stage, self.epoch, self.cursor = stage, epoch, cursor
        self.count = self.epoch_batch_count(stage, epoch) - cursor

    def epoch_batch_count(self, stage, epoch):
        local = epoch - sum(self.epoch_counts[:stage])
        return self.plan[stage]['epoch_microbatches'][local]

    def configure(self, stage, cursor, updates):
        self.stage, self.cursor = stage, cursor
        self.count = updates * self.accumulation

    def __len__(self):
        return self.count

    def __iter__(self):
        # Snapshot state before prefetch begins. The consumed cursor is maintained
        # by the training loop, never inferred from how far workers prefetched.
        stage, cursor, count = self.stage, self.cursor, self.count
        if count <= 0:
            return
        if self.epoch_mode:
            order = self._order(self.epoch, stage)
            local = self.epoch - sum(self.epoch_counts[:stage])
            order = order[:self.plan[stage]['epoch_samples'][local]]
            if not order:
                return
            bs = self._by_tier[self.schedule.stages[stage].resolution]
            for micro in range(cursor, cursor + count):
                first = (micro * self.world + self.rank) * bs
                # Match ordinary epoch loaders: keep the single-rank partial batch;
                # distributed even batches wrap only the final global microbatch.
                if self.world == 1:
                    end = min(first + bs, len(order))
                    if first >= end:
                        continue
                    yield [order[pos] for pos in range(first, end)]
                else:
                    yield [order[pos % len(order)] for pos in range(first, first + bs)]
            return
        resolution = self.schedule.stages[stage].resolution
        bs = self._by_tier[resolution]
        if not getattr(self.dataset, 'weighted', False):
            fixed_len = len(self.indices[resolution])
            cycle_cached, order = -1, None
            for micro in range(cursor, cursor + count):
                first = (micro * self.world + self.rank) * bs
                batch = []
                for pos in range(first, first + bs):
                    cycle, offset = divmod(pos, fixed_len)
                    if cycle != cycle_cached:
                        order = self._order(cycle, stage)
                        cycle_cached = cycle
                    # Also give each stage a distinct deterministic caption stream.
                    batch.append(order[offset])
                yield batch
            return

        # Weighted step mode: fractional repeats can vary cycle lengths (or yield empty cycles),
        # so walk cumulative cycle spans deterministically instead of assuming fixed length.
        cycle = 0
        cycle_start = 0
        cycle_len = 0
        order = None
        empty_streak = 0
        for micro in range(cursor, cursor + count):
            first = (micro * self.world + self.rank) * bs
            batch = []
            for pos in range(first, first + bs):
                while pos >= cycle_start + cycle_len:
                    cycle_start += cycle_len
                    raw_len = len(self._indices(cycle, resolution))
                    if raw_len == 0:
                        empty_streak += 1
                        if empty_streak > 10000:
                            raise RuntimeError(
                                f'Resolution stage {resolution}px produced no eligible samples'
                            )
                        cycle += 1
                        cycle_len = 0
                        order = None
                        continue
                    empty_streak = 0
                    if pos < cycle_start + raw_len:
                        order = self._order(cycle, stage)
                        cycle_len = len(order)
                    else:
                        order = None
                        cycle_len = raw_len
                    cycle += 1
                if order is None:
                    order = self._order(cycle - 1, stage)
                batch.append(order[pos - cycle_start])
            yield batch
