import type { DatasetSubfolderScan, Flat, SimpleDataset } from './types';

export interface DatasetCard {
  id: number;
  path: string;
  num_repeats: number | string;
  target_images: number | string | null;
  mask_path: string;
  texture: boolean;
  extra?: Record<string, any>;
}

const KNOWN_SUBSET_KEYS = new Set(['path', 'num_repeats', 'target_images', 'mask_path', 'texture']);

export function hasTextureCurriculum(flat: Flat): boolean {
  return Array.isArray(flat.curriculum) && flat.curriculum.some((phase: any) => phase?.mode === 'texture');
}

export function externalDatasetSignature(flat: Flat): string {
  return JSON.stringify({
    path: flat['dataset.path'] ?? null,
    num_repeats: flat['dataset.num_repeats'] ?? 1,
    target_images: flat['dataset.target_images'] ?? null,
    mask_path: flat['dataset.mask_path'] ?? null,
    subsets: flat['dataset.subsets'] ?? [],
  });
}

function asText(value: any): string {
  if (value === null || value === undefined) return '';
  return typeof value === 'string' ? value : String(value);
}

export function cardsFromFlat(flat: Flat, allocateId: () => number): DatasetCard[] {
  const subsets = flat['dataset.subsets'];
  if (Array.isArray(subsets) && subsets.length > 0) {
    return subsets.map((entry: any) => {
      const obj = entry && typeof entry === 'object' ? entry : {};
      const extra: Record<string, any> = {};
      for (const [k, v] of Object.entries(obj)) {
        if (!KNOWN_SUBSET_KEYS.has(k)) extra[k] = v;
      }
      return {
        id: allocateId(),
        path: asText(obj.path),
        num_repeats: obj.num_repeats === undefined || obj.num_repeats === null ? 1 : obj.num_repeats,
        target_images: obj.target_images === undefined ? null : obj.target_images,
        mask_path: asText(obj.mask_path),
        texture: obj.texture === undefined ? true : Boolean(obj.texture),
        ...(Object.keys(extra).length ? { extra } : {}),
      };
    });
  }
  return [
    {
      id: allocateId(),
      path: asText(flat['dataset.path']),
      num_repeats:
        flat['dataset.num_repeats'] === undefined || flat['dataset.num_repeats'] === null
          ? 1
          : flat['dataset.num_repeats'],
      target_images: flat['dataset.target_images'] === undefined ? null : flat['dataset.target_images'],
      mask_path: asText(flat['dataset.mask_path']),
      texture: true,
    },
  ];
}

function serializeSubset(card: DatasetCard): Flat {
  const out: Flat = {
    ...(card.extra || {}),
    path: card.path,
    num_repeats: card.num_repeats,
    texture: card.texture,
  };
  if (card.target_images !== null && card.target_images !== undefined) {
    out.target_images = card.target_images;
  }
  if (card.mask_path) {
    out.mask_path = card.mask_path;
  }
  return out;
}

export function patchFromCards(cards: DatasetCard[]): Flat {
  if (!cards.length) {
    return {
      'dataset.subsets': [],
      'dataset.path': null,
      'dataset.num_repeats': 1,
      'dataset.target_images': null,
      'dataset.mask_path': null,
    };
  }
  if (cards.length === 1) {
    const [card] = cards;
    const needsSubset =
      card.texture === false || Boolean(card.extra && Object.keys(card.extra).length > 0);
    if (!needsSubset) {
      return {
        'dataset.subsets': [],
        'dataset.path': card.path || null,
        'dataset.num_repeats': card.num_repeats,
        'dataset.target_images': card.target_images ?? null,
        'dataset.mask_path': card.mask_path || null,
      };
    }
  }
  return {
    'dataset.path': null,
    'dataset.mask_path': null,
    'dataset.num_repeats': 1,
    'dataset.target_images': null,
    'dataset.subsets': cards.map(serializeSubset),
  };
}

function normalizePathKey(raw: string, caseInsensitive = false): string {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return '';
  let normalized = trimmed.replace(/[\\/]+/g, '/');
  if (normalized.length > 1 && !/^[a-zA-Z]:\/$/.test(normalized)) {
    normalized = normalized.replace(/\/+$/, '');
  }
  return caseInsensitive ? normalized.toLowerCase() : normalized;
}

export function mergeSubfolderCards(
  existing: DatasetCard[],
  scan: DatasetSubfolderScan,
  allocateId: () => number,
  caseInsensitive = false,
): { cards: DatasetCard[]; added: number; duplicates: number } {
  const nonEmpty = existing.filter((card) => card.path.trim() !== '');
  const seen = new Set(nonEmpty.map((card) => normalizePathKey(card.path, caseInsensitive)));
  const additions: DatasetCard[] = [];
  let duplicates = 0;

  for (const folder of scan.folders || []) {
    const key = normalizePathKey(folder.path, caseInsensitive);
    if (!key) continue;
    if (seen.has(key)) {
      duplicates++;
      continue;
    }
    seen.add(key);
    additions.push({
      id: allocateId(),
      path: folder.path,
      num_repeats: 1,
      target_images: null,
      mask_path: '',
      texture: true,
    });
  }

  if (additions.length === 0) {
    return { cards: existing, added: 0, duplicates };
  }
  const base =
    existing.length === 1 && existing[0].path.trim() === '' ? [] : existing;
  return {
    cards: [...base, ...additions],
    added: additions.length,
    duplicates,
  };
}

export function mergeSimpleSubfolders(
  existing: SimpleDataset[],
  scan: DatasetSubfolderScan,
  caseInsensitive = false,
): { datasets: SimpleDataset[]; added: number; duplicates: number } {
  const base = existing.filter((row) => row.path.trim() !== '');
  const seen = new Set(base.map((row) => normalizePathKey(row.path, caseInsensitive)));
  const additions: SimpleDataset[] = [];
  let duplicates = 0;

  for (const folder of scan.folders || []) {
    const key = normalizePathKey(folder.path, caseInsensitive);
    if (!key) continue;
    if (seen.has(key)) {
      duplicates++;
      continue;
    }
    seen.add(key);
    additions.push({ path: folder.path, num_repeats: 1 });
  }

  if (additions.length === 0) {
    return { datasets: existing, added: 0, duplicates };
  }
  return {
    datasets: [...base, ...additions],
    added: additions.length,
    duplicates,
  };
}

export function formatSubfolderScanSummary(
  scan: DatasetSubfolderScan,
  added: number,
  duplicates: number,
): string {
  const rootParts = String(scan.root || '').replace(/[\\/]+$/, '').split(/[\\/]/);
  const rootName = rootParts[rootParts.length - 1] || scan.root || 'selected folder';
  const skipped = Array.isArray(scan.skipped) ? scan.skipped : [];
  const noImages = skipped.filter((s) => s.reason === 'no_images').map((s) => s.name);
  const unreadable = skipped.filter((s) => s.reason === 'unreadable');

  if (added === 0) {
    if (duplicates > 0) {
      return `All ${duplicates} valid subfolder${duplicates === 1 ? '' : 's'} from ${rootName} are already listed.`;
    }
    if ((scan.root_images || 0) > 0 || (scan.root_latents || 0) > 0) {
      const note =
        scan.root_images > 0
          ? `${scan.root_images} image${scan.root_images === 1 ? '' : 's'}`
          : `${scan.root_latents} cached latent${scan.root_latents === 1 ? '' : 's'}`;
      return `No subfolders with images found in ${rootName} (the folder itself contains ${note} — add it directly instead).`;
    }
    if (noImages.length > 0) {
      return `No subfolders with images found in ${rootName} (skipped ${noImages.length} folder${noImages.length === 1 ? '' : 's'} without images).`;
    }
    return `No subfolders with images found in ${rootName}.`;
  }

  const details: string[] = [];
  if (noImages.length > 0) {
    const preview = noImages.slice(0, 3).join(', ') + (noImages.length > 3 ? `, +${noImages.length - 3} more` : '');
    details.push(`skipped ${noImages.length} without images (${preview})`);
  }
  if (unreadable.length > 0) {
    details.push(`${unreadable.length} unreadable`);
  }
  if (duplicates > 0) {
    details.push(`${duplicates} already listed`);
  }
  if (scan.truncated) {
    details.push(`capped at ${scan.max_folders} of ${scan.total_matching} matching folders`);
  }
  const head = `Added ${added} dataset folder${added === 1 ? '' : 's'} from ${rootName}`;
  return details.length ? `${head} (${details.join('; ')}).` : `${head}.`;
}
