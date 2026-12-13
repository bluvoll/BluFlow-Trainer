import type { Flat } from './types';

export type TextEncoderMode = 'live_gpu' | 'live_offload' | 'cached' | 'invalid';

export interface TextEncoderCacheDraft {
  caption_variations: number | string;
  caption_cache_path: string | null;
}

export function textEncoderModeFromFlat(flat: Flat): TextEncoderMode {
  const cached = Boolean(flat['train.cache_text_embeddings']);
  const offload = Boolean(flat['train.offload_text_encoder']);
  if (cached && offload) return 'invalid';
  if (cached) return 'cached';
  if (offload) return 'live_offload';
  return 'live_gpu';
}

export function captureCachedTextDraft(flat: Flat): TextEncoderCacheDraft {
  return {
    caption_variations: flat['train.caption_variations'] ?? 0,
    caption_cache_path: flat['train.caption_cache_path'] ?? null,
  };
}

export function patchTextEncoderMode(
  mode: Exclude<TextEncoderMode, 'invalid'>,
  cachedDraft?: TextEncoderCacheDraft | null,
): Flat {
  const patch: Flat = {
    'train.cache_text_embeddings': mode === 'cached',
    'train.offload_text_encoder': mode === 'live_offload',
  };
  if (mode === 'cached' && cachedDraft) {
    patch['train.caption_variations'] = cachedDraft.caption_variations;
    patch['train.caption_cache_path'] = cachedDraft.caption_cache_path;
  }
  return patch;
}
