import type { Flat } from './types';

export type ResolutionShiftMode = 'none' | 'flux' | 'cabal' | 'res' | 'invalid';

export function resolutionShiftModeFromFlat(flat: Flat): ResolutionShiftMode {
  const flux = Boolean(flat['flow.flux_shift']);
  const cabal = Boolean(flat['flow.cabal_shift']);
  const res = Boolean(flat['flow.res_shift']);
  const active = Number(flux) + Number(cabal) + Number(res);
  if (active > 1) return 'invalid';
  if (flux) return 'flux';
  if (cabal) return 'cabal';
  if (res) return 'res';
  return 'none';
}

export function patchResolutionShift(mode: Exclude<ResolutionShiftMode, 'invalid'>): Flat {
  return {
    'flow.flux_shift': mode === 'flux',
    'flow.cabal_shift': mode === 'cabal',
    'flow.res_shift': mode === 'res',
  };
}
