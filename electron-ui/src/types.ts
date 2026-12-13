export type Flat = Record<string, any>;
export type Field = {
  key: string;
  label: string;
  tooltip: string;
  inline: boolean;
  kind: string;
  args: any[];
  kwargs: Record<string, any>;
  covers?: string[];
};
export type Page = [string, [string, string[]][]];
export type Metrics = {
  records: Flat[];
  latest: Flat;
  reports: string[];
  startedAt: number | null;
  elapsed: number | null;
};
export type QueueEntry = {
  id: number;
  source: string;
  snapshot: string;
  digest: string;
  status: string;
  error: string;
};
export type TimestepDistribution = {
  probabilities: number[];
  median: number;
  high_noise: number;
  shift: number;
};
export type ResolutionDistribution = TimestepDistribution & { resolution: number };
export type BlockLRPreviewData = { multipliers: number[] | null; error: string };
export type LRSchedulePoint = {
  x: number;
  step: number | null;
  lr: number;
  mul: number;
  segment: number;
};
export type LRScheduleSegment = {
  label: string;
  start: number;
  end: number;
  lr_mul: number;
  warmup: number;
};
export type LRSchedulePreviewData = {
  kind?: string;
  baseLr?: number;
  peakLr?: number;
  endLr?: number;
  warmup?: number;
  restartEachStage?: boolean;
  axis?: 'steps' | 'epochs';
  exact?: boolean;
  total?: number;
  segments?: LRScheduleSegment[];
  points: LRSchedulePoint[] | null;
  note?: string;
  error: string;
};
export type State = {
  previewGrid: [number, number];
  flat: Flat;
  path: string | null;
  configDir: string;
  preferences: Flat;
  presets: { path: string; name: string }[];
  gpus: { index: number; name: string }[];
  selectedGpus: number[];
  multiGpu: boolean;
  platform: string;
  busy: boolean;
  queueActive: boolean;
  active: { label: string; training: boolean; entryId: number | null } | null;
  queue: QueueEntry[];
  continueErrors: boolean;
  validation: {
    valid: boolean;
    error: string;
    summary: string;
    enabled: Record<string, boolean>;
    advisories: [string, string][];
    experimental: boolean;
    distribution: TimestepDistribution | null;
    resolutionDistributions: ResolutionDistribution[];
    timestepError: string;
    stages: Flat[] | null;
    blockLRPreview: BlockLRPreviewData | null;
    lrSchedulePreview?: LRSchedulePreviewData | null;
    windowsRepair: boolean;
  };
};
export type Bootstrap = {
  consoleTotal: number;
  fields: Record<string, Field>;
  pages: Page[];
  state: State;
  metrics: Metrics;
  logs: { text: string; progress: boolean }[];
  curriculumPreset: Flat[];
};
export type DesktopEvent = { event: string; [key: string]: any };
export type Presentation = { layout?: any; collapsed?: string[]; category?: string };
declare global {
  interface Window {
    bluflow: {
      request<T = any>(method: string, params?: any): Promise<T>;
      file(options: any): Promise<any>;
      preferences(patch?: Presentation): Promise<Presentation>;
      restart(options?: any): Promise<void>;
      snapshot(): Promise<Metrics>;
      ready(plots?: {
        charts: { x: number; y: number; width: number; height: number }[];
        width: number;
        height: number;
      }): void;
      onEvent(callback: (event: DesktopEvent) => void): () => void;
    };
  }
}
