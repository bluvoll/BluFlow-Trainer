import type { Flat } from './types';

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
