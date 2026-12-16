import { useRef, useSyncExternalStore } from 'react';
import type { Bootstrap, DesktopEvent, State, Metrics, SimplePatch } from './types';
type Store = {
  data: Bootstrap | null;
  state: State | null;
  metrics: Metrics;
  logs: { text: string; progress: boolean }[];
  consoleTotal: number;
  error: string;
  category: string;
  simpleSection: string;
  simpleSectionSeq: number;
  panel: string;
  paused: boolean;
  configRevision: number;
  revision: number;
};
let current: Store = {
  data: null,
  state: null,
  metrics: { records: [], latest: {}, reports: [], startedAt: null, elapsed: null },
  logs: [],
  consoleTotal: 0,
  error: '',
  category: 'Training',
  simpleSection: 'model',
  simpleSectionSeq: 0,
  panel: 'settings',
  paused: false,
  configRevision: 0,
  revision: 0,
};
const listeners = new Set<() => void>(),
  events = new Set<(event: DesktopEvent) => void>();
let pending: Record<string, { value: any; revision: number }> = {},
  simplePending: Record<string, { value: any; revision: number }> = {},
  timer: ReturnType<typeof setTimeout>,
  flight: Promise<void> | null = null,
  editRevision = 0;
function publish(patch: Partial<Store>) {
  current = { ...current, ...patch, revision: current.revision + 1 };
  for (const listener of listeners) listener();
}
export const state = () => current;
export function useStore<T = Store>(
  selector: (store: Store) => T = (value) => value as unknown as T,
) {
  const cache = useRef<{ value: T } | null>(null);
  const snapshot = () => {
    const value = selector(current),
      previous = cache.current?.value;
    if (
      cache.current &&
      (Object.is(value, previous) ||
        (value &&
          previous &&
          typeof value === 'object' &&
          typeof previous === 'object' &&
          Object.keys(value).length === Object.keys(previous).length &&
          Object.keys(value).every((key) =>
            Object.is((value as any)[key], (previous as any)[key]),
          )))
    )
      return previous as T;
    cache.current = { value };
    return value;
  };
  return useSyncExternalStore((listener) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }, snapshot);
}
function optimisticSimple(simple: State['simple']): State['simple'] {
  if (!Object.keys(simplePending).length) return simple;
  const next = { ...simple };
  for (const [key, item] of Object.entries(simplePending)) {
    (next as any)[key] = item.value;
  }
  if (simplePending.captionMode && !simplePending.mixedWeights) {
    next.mixedWeights = {};
  }
  return next;
}
function optimisticState(value: State): State {
  const blockLRPending = ['enabled', 'min_lr_mul', 'ranges'].some(
    (key) => pending[`block_lr.${key}`],
  );
  let validation = blockLRPending ? { ...value.validation, blockLRPreview: null } : value.validation;
  if (pending['dataset.caption.caption_mode']) {
    // The backend supplies the new mode's weights. Keep an edit from copying
    // the previous mode's entire weight table into the new recipe.
    validation = {
      ...validation,
      enabled: { ...validation.enabled, 'dataset.caption.mixed_weights': false },
    };
  }
  return {
    ...value,
    flat: {
      ...value.flat,
      ...Object.fromEntries(Object.entries(pending).map(([key, edit]) => [key, edit.value])),
    },
    ...(value.simple ? { simple: optimisticSimple(value.simple) } : {}),
    validation,
  };
}
export function accept(result: any, opened = false) {
  const value: State | undefined = result?.state || (result?.flat && result);
  if (value)
    publish({
      state: optimisticState(value),
      // Opening, including Reload of the same path, discards editor-only drafts.
      // Saving/renaming keeps the current editing session and its disabled drafts.
      configRevision: current.configRevision + (opened ? 1 : 0),
    });
  return result;
}
export function error(error: unknown) {
  publish({ error: error instanceof Error ? error.message : String(error) });
}
export function clearError() {
  publish({ error: '' });
}
export function chooseCategory(category: string) {
  publish({ category, panel: 'settings' });
}
export function chooseSimpleSection(simpleSection: string) {
  publish({ simpleSection, simpleSectionSeq: current.simpleSectionSeq + 1, panel: 'settings' });
}
export function choosePanel(panel: string) {
  publish({ panel });
}
export function subscribeEvents(callback: (event: DesktopEvent) => void) {
  events.add(callback);
  return () => {
    events.delete(callback);
  };
}
export function edit(key: string, value: any) {
  editMany({ [key]: value });
}
export function editMany(patch: Record<string, any>) {
  const keys = Object.keys(patch);
  if (!keys.length) return;
  for (const key of keys) pending[key] = { value: patch[key], revision: ++editRevision };
  if (current.state) publish({ state: optimisticState(current.state) });
  clearTimeout(timer);
  timer = setTimeout(() => void flush().catch(error), 180);
}
export function editSimple(patch: SimplePatch, immediate = false) {
  for (const [key, value] of Object.entries(patch)) {
    simplePending[key] = { value, revision: ++editRevision };
  }
  if (current.state) publish({ state: optimisticState(current.state) });
  clearTimeout(timer);
  if (immediate) return flush().catch(error);
  timer = setTimeout(() => void flush().catch(error), 180);
  return undefined;
}
export function flush(): Promise<void> {
  clearTimeout(timer);
  if (flight) return flight;
  flight = (async () => {
    while (Object.keys(pending).length || Object.keys(simplePending).length) {
      if (Object.keys(pending).length) {
        const batch = { ...pending },
          patch = Object.fromEntries(Object.entries(batch).map(([key, item]) => [key, item.value]));
        const clearBatch = () => {
          for (const [key, item] of Object.entries(batch))
            if (pending[key]?.revision === item.revision) delete pending[key];
        };
        try {
          const result = await window.bluflow.request<State>('config.edit', { patch });
          clearBatch();
          accept(result);
        } catch (err) {
          clearBatch();
          throw err;
        }
      } else {
        const batch = { ...simplePending },
          patch = Object.fromEntries(Object.entries(batch).map(([key, item]) => [key, item.value]));
        const clearBatch = () => {
          for (const [key, item] of Object.entries(batch))
            if (simplePending[key]?.revision === item.revision) delete simplePending[key];
        };
        try {
          const result = await window.bluflow.request<State>('simple.edit', { patch });
          clearBatch();
          accept(result);
        } catch (err) {
          clearBatch();
          throw err;
        }
      }
    }
  })().finally(() => {
    flight = null;
  });
  return flight;
}
export async function command(method: string, params: any = {}) {
  const resetsDraft =
    method === 'config.open' ||
    method === 'simple.new' ||
    (method === 'mode.set' && Boolean(params?.resetToSimple));
  if (resetsDraft) {
    clearTimeout(timer);
    pending = {};
    simplePending = {};
    if (flight) await flight.catch(() => {});
  } else if (
    ![
      'job.stop',
      'metrics.control',
      'utility.run',
      'queue.start',
      'queue.add',
      'queue.edit',
      'preferences.set',
      'console.read',
      'console.text',
      'console.clear',
    ].includes(method)
  )
    await flush();
  return accept(await window.bluflow.request(method, params), resetsDraft);
}
export async function initialize() {
  window.bluflow.onEvent((event) => {
    if (event.event === 'state') accept(event.state);
    else if (event.event === 'log') {
      const logs = [...current.logs];
      if (event.progress && logs.at(-1)?.progress) logs.pop();
      logs.push({ text: event.text, progress: event.progress });
      publish({ logs: logs.slice(-10000), consoleTotal: event.total ?? logs.length });
    } else if (event.event === 'console_clear') {
      publish({ logs: [], consoleTotal: 0 });
    } else if (event.event === 'metrics_reset') publish({ metrics: event.metrics });
    else if (event.event === 'metric')
      publish({
        metrics: {
          ...current.metrics,
          records: [...current.metrics.records, event.record].slice(-60000),
          latest: event.record,
        },
      });
    else if (event.event === 'metrics_compact')
      publish({ metrics: { ...current.metrics, records: event.records } });
    else if (event.event === 'report')
      publish({ metrics: { ...current.metrics, reports: event.reports } });
    else if (event.event === 'stage')
      publish({
        metrics: {
          ...current.metrics,
          latest: { ...current.metrics.latest, resolution_stage: event.stage },
        },
      });
    else if (event.event === 'metrics_finished')
      publish({ metrics: { ...current.metrics, startedAt: null, elapsed: event.elapsed } });
    else if (event.event === 'activate') choosePanel(event.panel);
    else if (event.event === 'backend_failure' || event.event === 'warning') error(event.message);
    for (const callback of events) callback(event);
  });
  const data = await window.bluflow.request<Bootstrap>('bootstrap');
  publish({
    data,
    state: data.state,
    metrics: data.metrics,
    logs: data.logs,
    consoleTotal: data.consoleTotal,
  });
}
export function setPaused(paused: boolean) {
  publish({ paused });
}
