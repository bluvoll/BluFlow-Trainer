import type { Flat } from './types';

export type ResolutionRow = {
  id: number;
  resolution: number | string;
  batch: number | string;
  share: number | string | null;
  epochs: number | string | null;
  lr_mul: number | string | null;
};

const STANDARD_TIERS = [512, 768, 1024, 1280, 1536, 2048];

export function isPositiveInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 1;
}

export function isTokenPacking(flat: Flat): boolean {
  return (
    Boolean(flat['train.pack_resolutions']) &&
    (flat['train.pack_mode'] ?? 'samples') === 'tokens' &&
    !flat['resolution_schedule.enabled']
  );
}

function isPlainRecord(value: unknown): value is Record<string, any> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function lookupBatch(batchSize: unknown, resolution: unknown): number | string {
  if (isPlainRecord(batchSize)) {
    const key = String(resolution);
    if (Object.prototype.hasOwnProperty.call(batchSize, key)) {
      const found = batchSize[key];
      return found == null ? '' : found;
    }
    return '';
  }
  if (typeof batchSize === 'number' || typeof batchSize === 'string') return batchSize;
  return '';
}

function fallbackBatch(batchSize: unknown): number {
  if (isPositiveInt(batchSize)) return batchSize;
  if (isPlainRecord(batchSize)) {
    for (const value of Object.values(batchSize)) {
      if (isPositiveInt(value)) return value;
    }
  }
  return 1;
}

export function rowsFromFlat(flat: Flat, allocateId: () => number): ResolutionRow[] {
  const staged = Boolean(flat['resolution_schedule.enabled']);
  const stages: Flat[] = Array.isArray(flat['resolution_schedule.stages'])
    ? flat['resolution_schedule.stages']
    : [];
  const batchSize = flat['train.batch_size'];

  if (staged && stages.length > 0) {
    return stages.map((stage) => {
      const resolution = stage?.resolution ?? '';
      return {
        id: allocateId(),
        resolution,
        batch: lookupBatch(batchSize, resolution),
        share: stage?.share ?? null,
        epochs: stage?.epochs ?? null,
        lr_mul: stage?.lr_mul ?? 1,
      };
    });
  }

  const resolutions = flat['dataset.resolutions'];
  const tiers: any[] =
    Array.isArray(resolutions) && resolutions.length > 0
      ? resolutions
      : [flat['dataset.resolution'] ?? 1024];

  return tiers.map((resolution) => {
    const stage = stages.find((entry) => entry?.resolution === resolution);
    return {
      id: allocateId(),
      resolution: resolution ?? '',
      batch: lookupBatch(batchSize, resolution),
      share: stage?.share ?? null,
      epochs: stage?.epochs ?? null,
      lr_mul: stage?.lr_mul ?? null,
    };
  });
}

export function patchFromRows(rows: ResolutionRow[], flat: Flat): Flat {
  const staged = Boolean(flat['resolution_schedule.enabled']);
  const explicitEpochs = flat['resolution_schedule.unit'] === 'stage_epochs';
  const tokenPacking = isTokenPacking(flat);
  const existingStages = Array.isArray(flat['resolution_schedule.stages'])
    ? flat['resolution_schedule.stages']
    : [];

  const patch: Flat = {};

  if (rows.length <= 1) {
    const first = rows[0];
    patch['dataset.resolution'] = first ? first.resolution : '';
    patch['dataset.resolutions'] = null;
  } else {
    const firstValid = rows.find((row) => isPositiveInt(row.resolution))?.resolution;
    patch['dataset.resolution'] = firstValid ?? flat['dataset.resolution'] ?? 1024;
    patch['dataset.resolutions'] = rows.map((row) => row.resolution);
  }

  if (tokenPacking) {
    if (isPlainRecord(flat['train.batch_size'])) {
      patch['train.batch_size'] = fallbackBatch(flat['train.batch_size']);
    }
  } else if (staged) {
    const map: Record<string, any> = {};
    for (const row of rows) map[String(row.resolution)] = row.batch;
    patch['train.batch_size'] = map;
  } else if (rows.length <= 1) {
    patch['train.batch_size'] = rows[0]?.batch ?? '';
  } else {
    const firstBatch = rows[0].batch;
    const allSamePositive =
      isPositiveInt(firstBatch) && rows.every((row) => row.batch === firstBatch);
    const allSameInvalid =
      !isPositiveInt(firstBatch) && rows.every((row) => row.batch === firstBatch);
    if (allSamePositive || allSameInvalid) {
      patch['train.batch_size'] = firstBatch;
    } else {
      const map: Record<string, any> = {};
      for (const row of rows) map[String(row.resolution)] = row.batch;
      patch['train.batch_size'] = map;
    }
  }

  if (staged || existingStages.length > 0) {
    patch['resolution_schedule.stages'] = rows.map((row) =>
      explicitEpochs
        ? {
            resolution: row.resolution,
            epochs: row.epochs ?? 1,
            lr_mul: row.lr_mul ?? 1,
          }
        : {
            resolution: row.resolution,
            share: row.share ?? 0.2,
            lr_mul: row.lr_mul ?? 1,
          },
    );
  }

  return patch;
}

export function nextResolutionTier(rows: ResolutionRow[], maxBucketReso = 4096): number {
  const cap = isPositiveInt(maxBucketReso) ? maxBucketReso : 4096;
  const used = new Set(rows.map((row) => row.resolution).filter(isPositiveInt));
  if (!used.size) return Math.min(1024, cap);
  const highest = Math.max(...used);
  const stepped = highest + 256;
  if (stepped <= cap && !used.has(stepped)) return stepped;
  const standard = STANDARD_TIERS.find((tier) => tier <= cap && !used.has(tier));
  if (standard !== undefined) return standard;
  return Math.min(1024, cap);
}

export function findDuplicateResolutions(rows: ResolutionRow[]): number[] {
  const seen = new Set<number>();
  const duplicates = new Set<number>();
  for (const row of rows) {
    if (!isPositiveInt(row.resolution)) continue;
    if (seen.has(row.resolution)) duplicates.add(row.resolution);
    else seen.add(row.resolution);
  }
  return [...duplicates];
}

export function detectMismatch(flat: Flat): string | null {
  const staged = Boolean(flat['resolution_schedule.enabled']);
  const resolutions = flat['dataset.resolutions'];
  const rawTiers: any[] =
    Array.isArray(resolutions) && resolutions.length > 0
      ? resolutions
      : [flat['dataset.resolution'] ?? 1024];
  if (!rawTiers.every(isPositiveInt)) return null;
  const tierSet = new Set(rawTiers);
  const sameSet = (other: Set<number>) =>
    other.size === tierSet.size && [...tierSet].every((value) => other.has(value));

  const bs = flat['train.batch_size'];
  if (isPlainRecord(bs)) {
    const keys = Object.keys(bs);
    if (keys.every((k) => /^\d+$/.test(k) && Number(k) >= 1)) {
      const bsSet = new Set(keys.map(Number));
      if (!sameSet(bsSet)) {
        return 'Batch size tiers do not match dataset resolutions.';
      }
    }
  } else if (staged) {
    return 'Staged resolutions require per-tier batch sizes.';
  }

  if (staged) {
    const stages: Flat[] = Array.isArray(flat['resolution_schedule.stages'])
      ? flat['resolution_schedule.stages']
      : [];
    if (!stages.length) return 'Staged resolutions are enabled but no stage tiers are defined.';
    if (stages.every((s) => isPositiveInt(s?.resolution))) {
      const stageSet = new Set(stages.map((s) => s.resolution as number));
      if (!sameSet(stageSet)) {
        return 'Stage resolutions do not match dataset resolutions.';
      }
    }
  }

  return null;
}

export function externalSignature(flat: Flat): string {
  const bs = flat['train.batch_size'];
  const canonicalBatch = isPlainRecord(bs)
    ? Object.keys(bs)
        .sort()
        .map((key) => [key, bs[key]])
    : (bs ?? null);
  return JSON.stringify([
    flat['dataset.resolution'] ?? null,
    flat['dataset.resolutions'] ?? null,
    canonicalBatch,
    flat['resolution_schedule.stages'] ?? [],
    Boolean(flat['resolution_schedule.enabled']),
    flat['resolution_schedule.unit'] ?? 'steps',
  ]);
}
