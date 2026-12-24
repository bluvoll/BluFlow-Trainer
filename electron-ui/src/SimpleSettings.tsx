import { useEffect, useRef, useState } from 'react';
import { CloseIcon, FolderIcon, PathInput } from './Fields';
import { formatSubfolderScanSummary, mergeSimpleSubfolders } from './datasetCards';
import { StageExposure } from './StageExposure';
import { command, editSimple, error, useStore } from './store';
import type {
  CaptionMode,
  DatasetSubfolderScan,
  SimpleDataset,
  SimpleModelFamily,
  SimpleResolutionRow,
} from './types';

const RANK_PRESETS = [8, 16, 32, 64] as const;
const RESOLUTION_SUGGESTIONS = [512, 768, 1024, 1280, 1536, 2048] as const;
const CAPTION_MODE_OPTIONS: { value: CaptionMode; label: string; shortLabel: string }[] = [
  { value: 'tags', label: 'Tags (.txt)', shortLabel: 'Tags' },
  { value: 'nl', label: 'Natural Language (_nl.txt or .nl.txt)', shortLabel: 'Natural Language' },
  { value: 'mixed', label: 'Mixed (tags + NL)', shortLabel: 'Mixed' },
  { value: 'mixed_json', label: 'Tags + JSON captions', shortLabel: 'Tags + JSON' },
  {
    value: 'mixed_json_layout',
    label: 'Tags + JSON captions + bounding boxes',
    shortLabel: 'Tags + JSON + Boxes',
  },
];
const MIXED_CAPTION_MODES = new Set<string>(['mixed', 'mixed_json', 'mixed_json_layout']);
const CAPTION_WEIGHT_LABELS: Record<string, string> = {
  tags: 'Tags',
  nl: 'Natural language',
  tags_nl: 'Tags + NL',
  nl_tags: 'NL + tags',
  tags_moss_long: 'Tags + long prose',
  moss_long_tags: 'Long prose + tags',
  moss_short: 'Short prose',
  moss_medium: 'Medium prose',
  moss_long: 'Long prose',
  layout: 'Boxes + medium',
  layout_long: 'Boxes + long',
};

function parseProtectedTags(text: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of text.split(',')) {
    const cleaned = part.trim().toLowerCase();
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      out.push(cleaned);
    }
  }
  return out;
}

const cleanPct = (value: number) => Number((value * 100).toPrecision(12));

function formatSci(value: number): string {
  if (!Number.isFinite(value)) return '';
  if (value !== 0 && (Math.abs(value) < 1e-3 || Math.abs(value) >= 1e5)) {
    return value.toExponential().replace(/e([+-])(\d+)$/, (_, sign, exp) => `e${sign}${Number(exp)}`);
  }
  return String(Number(value.toPrecision(12)));
}

function DraftTextInput({
  value,
  onCommit,
  revision,
  ...props
}: {
  value: string;
  onCommit: (next: string) => void;
  revision: number;
  [key: string]: any;
}) {
  const [text, setText] = useState(value);
  const focused = useRef(false);
  const last = useRef(value);
  useEffect(() => {
    last.current = value;
    setText(value);
  }, [revision]);
  useEffect(() => {
    if (value !== last.current) {
      last.current = value;
      if (!focused.current) setText(value);
    }
  }, [value]);
  return (
    <input
      {...props}
      value={text}
      onFocus={() => {
        focused.current = true;
      }}
      onBlur={() => {
        focused.current = false;
        setText(value);
      }}
      onChange={(event) => {
        const next = event.target.value;
        setText(next);
        last.current = next;
        onCommit(next);
      }}
    />
  );
}

function DraftNumberInput({
  value,
  onCommit,
  revision,
  integer = false,
  min,
  max,
  format = String,
  parse,
  ...props
}: {
  value: number;
  onCommit: (next: number) => void;
  revision: number;
  integer?: boolean;
  min?: number;
  max?: number;
  format?: (value: number) => string;
  parse?: (text: string) => number | null;
  [key: string]: any;
}) {
  const [text, setText] = useState(() => format(value));
  const focused = useRef(false);
  const last = useRef(value);
  useEffect(() => {
    last.current = value;
    setText(format(value));
  }, [revision]);
  useEffect(() => {
    if (value !== last.current) {
      last.current = value;
      if (!focused.current) setText(format(value));
    }
  }, [value, format]);

  const parseValue = (raw: string): number | null => {
    if (parse) return parse(raw);
    const trimmed = raw.trim();
    if (!trimmed) return null;
    const valid = integer
      ? /^[+-]?\d+$/.test(trimmed)
      : /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(trimmed);
    if (!valid) return null;
    const num = Number(trimmed);
    if (!Number.isFinite(num)) return null;
    if (min !== undefined && num < min) return null;
    if (max !== undefined && num > max) return null;
    return integer ? Math.trunc(num) : num;
  };

  return (
    <input
      {...props}
      value={text}
      onFocus={() => {
        focused.current = true;
      }}
      onBlur={() => {
        focused.current = false;
        setText(format(value));
      }}
      onChange={(event) => {
        const next = event.target.value;
        setText(next);
        const parsed = parseValue(next);
        if (parsed !== null) {
          last.current = parsed;
          onCommit(parsed);
        }
      }}
    />
  );
}

export default function SimpleSettings() {
  const { state, configRevision, simpleSection, simpleSectionSeq } = useStore((value) => ({
    state: value.state,
    configRevision: value.configRevision,
    simpleSection: value.simpleSection,
    simpleSectionSeq: value.simpleSectionSeq,
  }));
  const panelRef = useRef<HTMLDivElement>(null);
  const [scanNote, setScanNote] = useState('');
  const [scanningSubfolders, setScanningSubfolders] = useState(false);

  useEffect(() => {
    setScanNote('');
  }, [configRevision]);

  useEffect(() => {
    if (!simpleSectionSeq) return;
    const scrollToCard = () => {
      const scroller = panelRef.current;
      const target = scroller?.querySelector(`#simple-card-${simpleSection}`);
      if (!scroller || !(target instanceof HTMLElement)) return;
      const top =
        simpleSection === 'model'
          ? 0
          : Math.max(
              0,
              scroller.scrollTop +
                target.getBoundingClientRect().top -
                scroller.getBoundingClientRect().top -
                12,
            );
      scroller.scrollTo({ top, behavior: 'smooth' });
    };
    if (panelRef.current && panelRef.current.clientHeight > 0) {
      scrollToCard();
      return;
    }
    const frame = requestAnimationFrame(scrollToCard);
    return () => cancelAnimationFrame(frame);
  }, [simpleSection, simpleSectionSeq]);

  if (!state?.simple) return null;
  const simple = state.simple;
  const fallbackRepeats =
    typeof state.flat['dataset.num_repeats'] === 'number' &&
    Number.isFinite(state.flat['dataset.num_repeats']) &&
    state.flat['dataset.num_repeats'] >= 0
      ? state.flat['dataset.num_repeats']
      : 1;
  const datasetRows: SimpleDataset[] = simple.datasets.length
    ? simple.datasets
    : [{ path: '', num_repeats: fallbackRepeats }];

  const updateDatasetRow = (index: number, patch: Partial<SimpleDataset>, immediate = false) => {
    const next = datasetRows.map((row, i) => (i === index ? { ...row, ...patch } : row));
    void editSimple({ datasets: next }, immediate);
  };

  const addDatasetRow = () => {
    const next = [...datasetRows, { path: '', num_repeats: 1 }];
    void editSimple({ datasets: next }, true);
  };

  const addDatasetSubfolders = async () => {
    const lastPath = [...datasetRows]
      .reverse()
      .find((row) => row.path.trim() !== '')?.path;
    try {
      const chosen = await window.bluflow.file({
        kind: 'folder',
        defaultPath: lastPath || undefined,
      });
      if (!chosen || typeof chosen !== 'string') return;
      setScanningSubfolders(true);
      const scan = (await window.bluflow.request('dataset.scanSubfolders', {
        path: chosen,
      })) as DatasetSubfolderScan;
      const merged = mergeSimpleSubfolders(
        datasetRows,
        scan,
        state.platform === 'win32',
      );
      if (merged.added > 0) {
        void editSimple({ datasets: merged.datasets }, true);
      }
      setScanNote(formatSubfolderScanSummary(scan, merged.added, merged.duplicates));
    } catch (err) {
      error(err);
    } finally {
      setScanningSubfolders(false);
    }
  };

  const removeDatasetRow = (index: number) => {
    const remaining = datasetRows.filter((_, i) => i !== index);
    void editSimple({ datasets: remaining }, true);
  };

  const updateResolutionRow = (
    index: number,
    patch: Partial<SimpleResolutionRow>,
    immediate = false,
  ) => {
    const next = simple.resolutionRows.map((row, i) => (i === index ? { ...row, ...patch } : row));
    void editSimple({ resolutionRows: next }, immediate);
  };

  const addResolutionRow = () => {
    const rows = simple.resolutionRows;
    const used = new Set(rows.map((r) => r.resolution));
    const nextRes =
      RESOLUTION_SUGGESTIONS.find((r) => !used.has(r)) ??
      (rows.at(-1)?.resolution ?? 1024) + 256;
    const nextRow: SimpleResolutionRow = {
      resolution: nextRes,
      batch_size: rows.at(-1)?.batch_size ?? 4,
      share: Number((1 / (rows.length + 1)).toPrecision(6)),
      epochs: 1,
      lr_mul: 1,
    };
    void editSimple({ resolutionRows: [...rows, nextRow] }, true);
  };

  const removeResolutionRow = (index: number) => {
    if (simple.resolutionRows.length <= 1) return;
    const next = simple.resolutionRows.filter((_, i) => i !== index);
    void editSimple({ resolutionRows: next }, true);
  };

  const modelFamily: SimpleModelFamily = simple.modelFamily === 'anima' ? 'anima' : 'moss_image';
  const isAnima = modelFamily === 'anima';
  const liveTextEncoder = Boolean(simple.liveTextEncoder);
  const defaultLr =
    typeof simple.defaultLr === 'number' && Number.isFinite(simple.defaultLr)
      ? simple.defaultLr
      : isAnima
        ? 2e-5
        : 4e-4;
  const isStaged = simple.resolutionMode === 'staged';
  const isMultiRes = simple.resolutionMode === 'multires';
  const isStageEpochs = isStaged && simple.stageUnit === 'stage_epochs';
  const stageTotalEpochs = isStageEpochs
    ? Number(simple.resolutionRows.reduce((sum, r) => sum + (r.epochs || 0), 0).toPrecision(6))
    : 0;
  const showWindowsFlashSwitch =
    state.platform === 'win32' && !simple.flashAttnAvailable && simple.batchingMode === 'packed';
  const alphaSynced = Math.abs(simple.alpha - simple.rank) < 1e-6;
  const isMixedCaption = MIXED_CAPTION_MODES.has(simple.captionMode);
  const mixedWeightEntries = Object.entries(simple.mixedWeights || {});
  const captionModeOptions = isAnima
    ? CAPTION_MODE_OPTIONS.filter(
        (opt) =>
          opt.value === simple.captionMode ||
          (opt.value !== 'mixed_json' && opt.value !== 'mixed_json_layout'),
      )
    : CAPTION_MODE_OPTIONS;
  const captionModeShortLabel =
    CAPTION_MODE_OPTIONS.find((opt) => opt.value === simple.captionMode)?.shortLabel ??
    simple.captionMode;

  return (
    <div className="settings-panel simple-settings-panel" ref={panelRef} data-testid="simple-settings">
      <div className="content-heading simple-header">
        <div>
          <span className="eyebrow">
            SIMPLE TRAINING — {isAnima ? 'ANIMA LoRA' : 'MOSS-IMAGE LoRA'}
          </span>
          <h2>Quick Training Setup</h2>
        </div>
        <div className="button-row">
          <button
            type="button"
            onClick={() => void command('simple.new').catch(error)}
          >
            New Simple Config
          </button>
          <button
            type="button"
            onClick={() => void command('mode.set', { mode: 'expert' }).catch(error)}
          >
            Switch to Expert Mode
          </button>
        </div>
      </div>

      {simple.compatErrors.length > 0 && (
        <div className="simple-banner error" role="alert">
          <div className="simple-banner-title">
            Incompatible configuration — Start Training is disabled until resolved
          </div>
          <ul>
            {simple.compatErrors.map((msg, i) => (
              <li key={i}>{msg}</li>
            ))}
          </ul>
          {showWindowsFlashSwitch && (
            <div className="simple-banner-actions">
              <button
                type="button"
                onClick={() => void editSimple({ batchingMode: 'bucketing' }, true)}
              >
                Switch to Bucketing (SDPA)
              </button>
            </div>
          )}
        </div>
      )}

      {simple.autoNotes.length > 0 && (
        <div className="simple-banner info" role="status">
          <div className="simple-banner-title">Automatic adjustments applied</div>
          <ul>
            {simple.autoNotes.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
        </div>
      )}

      {simple.hasExpertSettings && (
        <div className="simple-banner warn" role="status">
          <div className="simple-banner-row">
            <div>
              <div className="simple-banner-title">
                Hidden Expert settings preserved from this config
              </div>
              <div className="simple-expert-chips">
                {simple.expertReasons.map((reason, i) => (
                  <span className="simple-chip" key={i}>
                    {reason}
                  </span>
                ))}
              </div>
            </div>
            <button
              type="button"
              onClick={() => void command('mode.set', { mode: 'expert' }).catch(error)}
            >
              Switch to Expert Mode
            </button>
          </div>
        </div>
      )}

      <div className="simple-columns" data-testid="simple-columns">
        <div className="simple-col simple-col-left">
          {/* Card 1 — Model */}
        <section className="settings-group simple-card" id="simple-card-model">
          <div className="simple-card-heading">
            <span>1. Model ({isAnima ? 'Anima' : 'MOSS-Image'})</span>
            <span className={'simple-pill' + (isAnima ? ' simple-pill-anima' : '')}>
              {isAnima ? 'Native BF16 · Live frozen Qwen3-0.6B' : 'BF16 / FP16 unquantized'}
            </span>
          </div>
          <div className="simple-card-body">
            <div className="simple-field">
              <span className="simple-label">Model type</span>
              <div className="segmented-control" role="group" aria-label="Model type">
                <button
                  type="button"
                  className={!isAnima ? 'selected' : ''}
                  aria-pressed={!isAnima}
                  onClick={() => void editSimple({ modelFamily: 'moss_image' }, true)}
                >
                  MOSS-Image
                </button>
                <button
                  type="button"
                  className={isAnima ? 'selected' : ''}
                  aria-pressed={isAnima}
                  onClick={() => void editSimple({ modelFamily: 'anima' }, true)}
                >
                  Anima
                </button>
              </div>
              {isAnima && (
                <div className="simple-badge-row" data-testid="simple-anima-badges">
                  <span className="simple-spec-badge">Live frozen Qwen3-0.6B</span>
                  <span className="simple-spec-badge">Sigmoid 1.2 · shift 1.0</span>
                  <span className="simple-spec-badge">bucket step 16</span>
                </div>
              )}
            </div>

            <div className="simple-field">
              <span className="simple-label">Model source</span>
              <div className="segmented-control" role="group" aria-label="Model source">
                <button
                  type="button"
                  className={simple.modelSourceMode === 'directory' ? 'selected' : ''}
                  aria-pressed={simple.modelSourceMode === 'directory'}
                  onClick={() => void editSimple({ modelSourceMode: 'directory' }, true)}
                >
                  Model Directory
                </button>
                <button
                  type="button"
                  className={simple.modelSourceMode === 'single_files' ? 'selected' : ''}
                  aria-pressed={simple.modelSourceMode === 'single_files'}
                  onClick={() => void editSimple({ modelSourceMode: 'single_files' }, true)}
                >
                  Single Files (Transformer + Text Encoder + VAE)
                </button>
              </div>
            </div>

            {simple.modelSourceMode === 'directory' ? (
              <div className="simple-field">
                <span className="simple-label">Model directory</span>
                <PathInput
                  value={simple.modelPath}
                  kind="folder"
                  label="Model directory"
                  placeholder={
                    isAnima
                      ? 'Select Anima diffusers folder or repo ID…'
                      : 'Select MOSS-Image diffusers folder or repo ID…'
                  }
                  onChange={(next) => void editSimple({ modelPath: String(next ?? '') })}
                />
                {simple.fieldErrors.transformer_path && (
                  <div className="simple-field-error" role="alert">
                    {simple.fieldErrors.transformer_path}
                  </div>
                )}
                {simple.fieldErrors.text_encoder_path && (
                  <div className="simple-field-error" role="alert">
                    {simple.fieldErrors.text_encoder_path}
                  </div>
                )}
                <p className="hint">
                  {isAnima
                    ? 'Point to an Anima diffusers directory (AnimaPipeline), or switch to Single Files for anima-base-v1.0.safetensors + qwen_3_06b_base.safetensors + qwen_image_vae.safetensors.'
                    : 'Point to a diffusers-style MOSS-Image directory (or Hugging Face repo ID). Pre-quantized and ConvRot checkpoints are blocked automatically.'}
                </p>
              </div>
            ) : (
              <div className="simple-stack">
                <div className="simple-field">
                  <span className="simple-label">
                    {isAnima ? 'Anima Transformer (.safetensors)' : 'Transformer (.safetensors)'}
                  </span>
                  <PathInput
                    value={simple.transformerPath}
                    kind="file"
                    label="Transformer safetensors"
                    placeholder={
                      isAnima
                        ? 'Select anima-base-v1.0.safetensors…'
                        : 'Select unquantized BF16/FP16 MOSS transformer…'
                    }
                    onChange={(next) => void editSimple({ transformerPath: String(next ?? '') })}
                  />
                  {simple.fieldErrors.transformer_path && (
                    <div className="simple-field-error" role="alert">
                      {simple.fieldErrors.transformer_path}
                    </div>
                  )}
                </div>

                <div className="simple-field">
                  <span className="simple-label">
                    {isAnima
                      ? 'Text Encoder — Qwen3-0.6B (.safetensors or folder)'
                      : 'Text Encoder — Qwen3.5 (.safetensors or folder)'}
                  </span>
                  <div className="simple-dual-path">
                    <PathInput
                      value={simple.textEncoderPath}
                      kind="file"
                      label="Text Encoder path"
                      placeholder={
                        isAnima
                          ? 'Select qwen_3_06b_base.safetensors or Qwen3-0.6B folder…'
                          : 'Select unquantized BF16/FP16 Qwen3.5 safetensors file or sharded folder…'
                      }
                      onChange={(next) => void editSimple({ textEncoderPath: String(next ?? '') })}
                    />
                    <button
                      type="button"
                      title="Browse Text Encoder folder"
                      aria-label="Browse Text Encoder folder"
                      onClick={() =>
                        void window.bluflow
                          .file({
                            kind: 'folder',
                            defaultPath: simple.textEncoderPath || undefined,
                          })
                          .then((path) => {
                            if (path) void editSimple({ textEncoderPath: String(path) }, true);
                          })
                          .catch(error)
                      }
                    >
                      <FolderIcon />
                      <span className="simple-btn-sublabel">Dir</span>
                    </button>
                  </div>
                  {simple.fieldErrors.text_encoder_path && (
                    <div className="simple-field-error" role="alert">
                      {simple.fieldErrors.text_encoder_path}
                    </div>
                  )}
                </div>

                <div className="simple-field">
                  <span className="simple-label">
                    {isAnima ? 'VAE — Wan2.1 / Qwen-Image (.safetensors)' : 'VAE (.safetensors)'}
                  </span>
                  <PathInput
                    value={simple.vaePath}
                    kind="file"
                    label="VAE safetensors"
                    placeholder={
                      isAnima ? 'Select qwen_image_vae.safetensors…' : 'Select MOSS VAE .safetensors…'
                    }
                    onChange={(next) => void editSimple({ vaePath: String(next ?? '') })}
                  />
                </div>

                <p className="hint">
                  {isAnima ? (
                    <>
                      Qwen3 &amp; T5XXL tokenizers load from bundled offline assets automatically.
                      Latents cache to non-colliding <code>*_anima_trainer.safetensors</code>{' '}
                      (bucket step 16).
                    </>
                  ) : (
                    <>
                      Model configs and the Qwen3.5 tokenizer load from bundled assets automatically
                      (<code>model_path</code> syncs from the Transformer folder).
                    </>
                  )}
                </p>
              </div>
            )}
          </div>
        </section>

        {/* Card 2 — Run & Datasets */}
        <section className="settings-group simple-card" id="simple-card-run">
          <div className="simple-card-heading">
            <span>2. Run &amp; Datasets</span>
            <span className="simple-pill">
              {simple.datasets.length === 0
                ? 'No folder selected'
                : `${simple.datasets.length} dataset${simple.datasets.length === 1 ? '' : 's'}`}
            </span>
          </div>
          <div className="simple-card-body">
            <div className="simple-grid-2">
              <label className="simple-field">
                <span className="simple-label">Run name</span>
                <DraftTextInput
                  aria-label="Run name"
                  value={simple.runName}
                  revision={configRevision}
                  placeholder={isAnima ? 'anima-lora' : 'moss-lora'}
                  onCommit={(next) => void editSimple({ runName: next })}
                />
              </label>
              <div className="simple-field">
                <span className="simple-label">Output directory</span>
                <PathInput
                  value={simple.outputDir}
                  kind="folder"
                  label="Output directory"
                  placeholder="output"
                  onChange={(next) => void editSimple({ outputDir: String(next ?? '') })}
                />
              </div>
            </div>

            <label className="check simple-autosave">
              <input
                type="checkbox"
                checked={state.preferences.autosave !== false}
                onChange={(event) =>
                  void command('preferences.set', {
                    patch: { autosave: event.target.checked },
                  }).catch(error)
                }
              />
              Save settings automatically when starting a run
            </label>

            <div className="simple-subsection">
              <div className="simple-subsection-header">
                <span className="simple-label">Dataset folders</span>
                <div className="simple-subsection-actions">
                  <button
                    type="button"
                    disabled={scanningSubfolders}
                    title="Pick a root folder and add every direct subfolder containing training images (or cached latents). Empty and non-image folders are skipped."
                    onClick={() => void addDatasetSubfolders()}
                  >
                    {scanningSubfolders ? 'Scanning…' : '+ Add subfolders…'}
                  </button>
                  <button type="button" onClick={addDatasetRow}>
                    + Add dataset folder
                  </button>
                </div>
              </div>
              {scanNote && (
                <div className="dataset-scan-note" role="status">
                  <span>{scanNote}</span>
                  <button
                    type="button"
                    className="dataset-scan-note-close"
                    aria-label="Dismiss subfolder scan message"
                    onClick={() => setScanNote('')}
                  >
                    <CloseIcon />
                  </button>
                </div>
              )}
              <div className="table-editor simple-table-editor">
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Dataset folder</th>
                        <th style={{ width: '96px' }}>Repeats</th>
                        <th />
                      </tr>
                    </thead>
                    <tbody>
                      {datasetRows.map((row, index) => (
                        <tr key={index}>
                          <td>
                            <PathInput
                              value={row.path}
                              kind="folder"
                              label={`Dataset ${index + 1} folder`}
                              placeholder="Select image or cached latent folder…"
                              onChange={(next) =>
                                updateDatasetRow(index, { path: String(next ?? '') })
                              }
                            />
                          </td>
                          <td>
                            <DraftNumberInput
                              aria-label={`Dataset ${index + 1} repeats`}
                              type="number"
                              min={0}
                              step="any"
                              value={row.num_repeats}
                              revision={configRevision}
                              onCommit={(num_repeats) => updateDatasetRow(index, { num_repeats })}
                            />
                          </td>
                          <td>
                            <button
                              type="button"
                              aria-label={`Remove dataset ${index + 1}`}
                              title={
                                datasetRows.length === 1 ? 'Clear dataset folder' : 'Remove dataset'
                              }
                              disabled={datasetRows.length === 1 && !row.path}
                              onClick={() => removeDatasetRow(index)}
                            >
                              <CloseIcon />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <p className="hint">
                {isAnima
                  ? 'Anima caches Wan2.1 latents to *_anima_trainer.safetensors (bucket step 16, coexisting cleanly with MOSS caches) and runs live frozen Qwen3-0.6B on GPU for on-the-fly caption augmentations.'
                  : 'Latents and UINT8 cached Qwen3.5 text embeddings are prepared automatically before training. Use Repeats (including decimals like 0.5 or 2.5) to balance multiple folders.'}
              </p>
            </div>
          </div>
        </section>

        {/* Card 5 — Captions & Augmentations */}
        <section className="settings-group simple-card" id="simple-card-captions">
          <div className="simple-card-heading">
            <span>5. Captions &amp; Augmentations</span>
            <span className="simple-pill">
              {liveTextEncoder
                ? `Live frozen Qwen3-0.6B · ${captionModeShortLabel}`
                : `${simple.captionVariations} variant${simple.captionVariations === 1 ? '' : 's'} · ${captionModeShortLabel}`}
            </span>
          </div>
          <div className="simple-card-body">
            <div className="simple-caption-top-row">
              <label className="simple-field">
                <span className="simple-label">Caption variants per image</span>
                <DraftNumberInput
                  aria-label="Caption variants per image"
                  type="number"
                  integer
                  min={0}
                  max={200}
                  step={1}
                  value={simple.captionVariations}
                  revision={configRevision}
                  onCommit={(captionVariations) => void editSimple({ captionVariations })}
                />
                <span className="simple-subhint">
                  {liveTextEncoder
                    ? 'Live frozen Qwen3-0.6B applies augmentations on the fly every step (set >0 only to cache)'
                    : '0 = static caption · 15 = default cached variants'}
                </span>
              </label>

              <label className="simple-field">
                <span className="simple-label">Caption mode</span>
                <select
                  aria-label="Caption mode"
                  value={simple.captionMode}
                  onChange={(event) =>
                    void editSimple({ captionMode: event.target.value as CaptionMode }, true)
                  }
                >
                  {captionModeOptions.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {isMixedCaption && mixedWeightEntries.length > 0 && (
              <div className="simple-weights-box" data-testid="simple-mixed-weights">
                <span className="simple-label">Mixed format weights</span>
                <div className="simple-weights-grid">
                  {mixedWeightEntries.map(([key, weight]) => {
                    const label = CAPTION_WEIGHT_LABELS[key] ?? key;
                    return (
                      <label className="simple-weight-item" key={key}>
                        <span>{label}</span>
                        <DraftNumberInput
                          aria-label={`Mixed weight ${label}`}
                          type="number"
                          min={0}
                          step="any"
                          value={weight}
                          revision={configRevision}
                          onCommit={(nextWeight) =>
                            void editSimple({
                              mixedWeights: { ...simple.mixedWeights, [key]: nextWeight },
                            })
                          }
                        />
                      </label>
                    );
                  })}
                </div>
                <span className="simple-subhint">
                  Relative sampling weights across formats (set 0 to disable a format).
                </span>
              </div>
            )}

            <div className="simple-divider" />

            <div className="simple-grid-2">
              <div className="simple-field simple-check-field">
                <label className="check">
                  <input
                    type="checkbox"
                    aria-label="Shuffle tags"
                    checked={simple.shuffleTags}
                    onChange={(event) =>
                      void editSimple({ shuffleTags: event.target.checked }, true)
                    }
                  />
                  Shuffle tags
                </label>
                <span className="simple-subhint">Randomize tag order across variants</span>
              </div>

              <label className="simple-field">
                <span className="simple-label">Pin first N tags</span>
                <DraftNumberInput
                  aria-label="Pin first N tags"
                  type="number"
                  integer
                  min={0}
                  step={1}
                  disabled={!simple.shuffleTags}
                  value={simple.shuffleKeepFirstN}
                  revision={configRevision}
                  onCommit={(shuffleKeepFirstN) => void editSimple({ shuffleKeepFirstN })}
                />
              </label>
            </div>

            <div className="simple-grid-2">
              <label className="simple-field">
                <span className="simple-label">Tag dropout (0–1)</span>
                <DraftNumberInput
                  aria-label="Tag dropout"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={simple.tagDropout}
                  revision={configRevision}
                  onCommit={(tagDropout) => void editSimple({ tagDropout })}
                />
              </label>

              <label className="simple-field">
                <span className="simple-label">Min tags kept</span>
                <DraftNumberInput
                  aria-label="Min tags kept"
                  type="number"
                  integer
                  min={0}
                  step={1}
                  disabled={simple.tagDropout <= 0}
                  value={simple.minTagsKept}
                  revision={configRevision}
                  onCommit={(minTagsKept) => void editSimple({ minTagsKept })}
                />
              </label>
            </div>

            <div className="simple-grid-2">
              <label className="simple-field">
                <span className="simple-label">Caption dropout (CFG, 0–1)</span>
                <DraftNumberInput
                  aria-label="Caption dropout"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={simple.captionDropout}
                  revision={configRevision}
                  onCommit={(captionDropout) => void editSimple({ captionDropout })}
                />
              </label>

              <label className="simple-field">
                <span className="simple-label">Protected tags</span>
                <DraftTextInput
                  aria-label="Protected tags"
                  value={simple.protectedTags.join(', ')}
                  revision={configRevision}
                  placeholder="e.g. trigger_word, 1girl"
                  onCommit={(next) =>
                    void editSimple({ protectedTags: parseProtectedTags(next) })
                  }
                />
                <span className="simple-subhint">Comma-separated tags never dropped</span>
              </label>
            </div>

            <div className="simple-check-row">
              <label className="check">
                <input
                  type="checkbox"
                  aria-label="Shuffle prose sentences"
                  checked={simple.nlShuffleSentences}
                  onChange={(event) =>
                    void editSimple({ nlShuffleSentences: event.target.checked }, true)
                  }
                />
                Shuffle prose sentences
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  aria-label="Pin first sentence"
                  disabled={!simple.nlShuffleSentences}
                  checked={simple.nlKeepFirstSentence}
                  onChange={(event) =>
                    void editSimple({ nlKeepFirstSentence: event.target.checked }, true)
                  }
                />
                Pin first sentence
              </label>
            </div>
          </div>
        </section>
        </div>

        <div className="simple-col simple-col-right">
        {/* Card 3 — Resolution & Batching */}
        <section className="settings-group simple-card" id="simple-card-resolution">
          <div className="simple-card-heading">
            <span>3. Resolution &amp; Batching</span>
            <div className="simple-pill-group">
              {isAnima && <span className="simple-pill simple-pill-anima">bucket step 16</span>}
              <span className="simple-pill">Attention: {simple.attentionBackend}</span>
            </div>
          </div>
          <div className="simple-card-body">
            <div className="simple-controls-bar">
              <div className="simple-field">
                <span className="simple-label">Batching</span>
                <div className="segmented-control" role="group" aria-label="Batching mode">
                  <button
                    type="button"
                    className={simple.batchingMode === 'bucketing' ? 'selected' : ''}
                    aria-pressed={simple.batchingMode === 'bucketing'}
                    onClick={() => void editSimple({ batchingMode: 'bucketing' }, true)}
                  >
                    Bucketing
                  </button>
                  <button
                    type="button"
                    className={simple.batchingMode === 'packed' ? 'selected' : ''}
                    aria-pressed={simple.batchingMode === 'packed'}
                    onClick={() => void editSimple({ batchingMode: 'packed' }, true)}
                  >
                    Packed Native
                  </button>
                </div>
              </div>

              <div className="simple-field">
                <span className="simple-label">Resolution mode</span>
                <div className="segmented-control" role="group" aria-label="Resolution mode">
                  <button
                    type="button"
                    className={simple.resolutionMode === 'single' ? 'selected' : ''}
                    aria-pressed={simple.resolutionMode === 'single'}
                    onClick={() => void editSimple({ resolutionMode: 'single' }, true)}
                  >
                    Single
                  </button>
                  <button
                    type="button"
                    className={simple.resolutionMode === 'multires' ? 'selected' : ''}
                    aria-pressed={simple.resolutionMode === 'multires'}
                    onClick={() => void editSimple({ resolutionMode: 'multires' }, true)}
                  >
                    Multi-Res
                  </button>
                  <button
                    type="button"
                    className={simple.resolutionMode === 'staged' ? 'selected' : ''}
                    aria-pressed={simple.resolutionMode === 'staged'}
                    onClick={() => void editSimple({ resolutionMode: 'staged' }, true)}
                  >
                    Staged
                  </button>
                </div>
              </div>

              {isStaged && (
                <label className="simple-field simple-stage-unit">
                  <span className="simple-label">Stage duration unit</span>
                  <select
                    aria-label="Stage duration unit"
                    value={simple.stageUnit}
                    onChange={(event) =>
                      void editSimple(
                        {
                          stageUnit: event.target.value as 'steps' | 'epochs' | 'stage_epochs',
                        },
                        true,
                      )
                    }
                  >
                    <option value="steps">Steps (Share %)</option>
                    <option value="epochs">Total Epochs (Share %)</option>
                    <option value="stage_epochs">Epochs per Stage</option>
                  </select>
                </label>
              )}
            </div>

            <div className="table-editor simple-table-editor">
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Resolution (px)</th>
                      <th>Batch Size</th>
                      {isStaged && <th>{isStageEpochs ? 'Epochs' : 'Share %'}</th>}
                      {isStaged && <th>LR %</th>}
                      {simple.resolutionMode !== 'single' && <th />}
                    </tr>
                  </thead>
                  <tbody>
                    {simple.resolutionRows.map((row, index) => (
                      <tr key={index}>
                        <td>
                          <DraftNumberInput
                            aria-label={`Resolution row ${index + 1} resolution`}
                            type="number"
                            integer
                            min={64}
                            step={isAnima ? 16 : 32}
                            value={row.resolution}
                            revision={configRevision}
                            onCommit={(resolution) => updateResolutionRow(index, { resolution })}
                          />
                        </td>
                        <td>
                          <DraftNumberInput
                            aria-label={`Resolution row ${index + 1} batch size`}
                            type="number"
                            integer
                            min={1}
                            step={1}
                            value={row.batch_size}
                            revision={configRevision}
                            onCommit={(batch_size) => updateResolutionRow(index, { batch_size })}
                          />
                        </td>
                        {isStaged && (
                          <td>
                            {isStageEpochs ? (
                              <DraftNumberInput
                                aria-label={`Stage ${index + 1} epochs`}
                                type="number"
                                min={0.0001}
                                step="any"
                                value={row.epochs}
                                revision={configRevision}
                                onCommit={(epochs) => updateResolutionRow(index, { epochs })}
                              />
                            ) : (
                              <DraftNumberInput
                                aria-label={`Stage ${index + 1} share percent`}
                                type="number"
                                min={0.01}
                                step="any"
                                value={row.share}
                                revision={configRevision}
                                format={(val) => String(cleanPct(val))}
                                parse={(raw) => {
                                  const trimmed = raw.trim();
                                  if (!trimmed) return null;
                                  const num = Number(trimmed);
                                  if (!Number.isFinite(num) || num <= 0) return null;
                                  return num / 100;
                                }}
                                onCommit={(share) => updateResolutionRow(index, { share })}
                              />
                            )}
                          </td>
                        )}
                        {isStaged && (
                          <td>
                            <DraftNumberInput
                              aria-label={`Stage ${index + 1} LR percent`}
                              type="number"
                              min={1}
                              max={300}
                              step="any"
                              value={row.lr_mul}
                              revision={configRevision}
                              format={(val) => String(cleanPct(val))}
                              parse={(raw) => {
                                const trimmed = raw.trim();
                                if (!trimmed) return null;
                                const num = Number(trimmed);
                                if (!Number.isFinite(num) || num <= 0 || num > 300) return null;
                                return num / 100;
                              }}
                              onCommit={(lr_mul) => updateResolutionRow(index, { lr_mul })}
                            />
                          </td>
                        )}
                        {simple.resolutionMode !== 'single' && (
                          <td>
                            <button
                              type="button"
                              aria-label={`Remove resolution row ${index + 1}`}
                              title="Remove row"
                              disabled={simple.resolutionRows.length <= 1}
                              onClick={() => removeResolutionRow(index)}
                            >
                              <CloseIcon />
                            </button>
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {simple.resolutionMode !== 'single' && (
                <div className="table-actions">
                  <button type="button" onClick={addResolutionRow}>
                    {isStaged ? '+ Add stage' : '+ Add resolution'}
                  </button>
                </div>
              )}
            </div>

            {isMultiRes && simple.batchingMode === 'packed' && (
              <p className="hint">
                Packed Native Multi-Res shares one batch size across all tiers. Switch to Staged or
                Bucketing to set per-resolution batch sizes.
              </p>
            )}

            {isStaged && (
              <div className="simple-stage-footer">
                {state.validation.stages && (
                  <div className="stage-preview">
                    {state.validation.stages.map((stage, i) => (
                      <div key={i}>
                        {stage.resolution}px · {stage.epochs ?? stage.steps}{' '}
                        {stage.unit !== 'steps' ? 'epochs' : 'updates'} · effective batch{' '}
                        {stage.effective_batch}
                      </div>
                    ))}
                  </div>
                )}
                <StageExposure flat={state.flat} world={state.selectedGpus.length} />
              </div>
            )}
          </div>
        </section>

        {/* Card 4 — Training Length & LoRA */}
        <section className="settings-group simple-card" id="simple-card-lora">
          <div className="simple-card-heading">
            <span>4. Training Length &amp; LoRA</span>
            <span className="simple-pill">
              {isAnima ? 'Anima' : 'MOSS'} LoRA · rank {simple.rank}
            </span>
          </div>
          <div className="simple-card-body">
            <div className="simple-grid-2">
              <div className="simple-field">
                <span className="simple-label">Training length</span>
                {isStageEpochs ? (
                  <div className="simple-readonly-box">
                    Durations are set per stage above (<strong>{stageTotalEpochs}</strong> total
                    epochs across {simple.resolutionRows.length} stages).
                  </div>
                ) : (
                  <div className="simple-inline-pair">
                    <div className="segmented-control" role="group" aria-label="Length unit">
                      <button
                        type="button"
                        className={simple.lengthUnit === 'epochs' ? 'selected' : ''}
                        aria-pressed={simple.lengthUnit === 'epochs'}
                        onClick={() => void editSimple({ lengthUnit: 'epochs' }, true)}
                      >
                        Epochs
                      </button>
                      <button
                        type="button"
                        className={simple.lengthUnit === 'steps' ? 'selected' : ''}
                        aria-pressed={simple.lengthUnit === 'steps'}
                        onClick={() => void editSimple({ lengthUnit: 'steps' }, true)}
                      >
                        Steps
                      </button>
                    </div>
                    <DraftNumberInput
                      aria-label={simple.lengthUnit === 'epochs' ? 'Total epochs' : 'Total steps'}
                      type="number"
                      integer
                      min={1}
                      step={1}
                      value={simple.lengthValue}
                      revision={configRevision}
                      onCommit={(lengthValue) => void editSimple({ lengthValue })}
                    />
                  </div>
                )}
              </div>

              <label className="simple-field">
                <span className="simple-label">Learning rate</span>
                <DraftNumberInput
                  aria-label="Learning rate"
                  type="text"
                  inputMode="decimal"
                  value={simple.lr}
                  revision={configRevision}
                  format={formatSci}
                  parse={(raw) => {
                    const trimmed = raw.trim();
                    if (!trimmed) return null;
                    if (!/^[+]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(trimmed)) return null;
                    const num = Number(trimmed);
                    return Number.isFinite(num) && num > 0 ? num : null;
                  }}
                  onCommit={(lr) => void editSimple({ lr })}
                />
                <span className="simple-subhint">
                  {isAnima
                    ? `Default: ${formatSci(defaultLr)} (Sigmoid 1.2 · shift 1.0 · AdamW8bit + Kahan + ReREX)`
                    : `Default: ${formatSci(defaultLr)} (AdamW8bit + ReREX)`}
                </span>
              </label>
            </div>

            <div className="simple-field">
              <span className="simple-label">LoRA Rank</span>
              <div className="simple-rank-row">
                <div className="segmented-control" role="group" aria-label="LoRA rank presets">
                  {RANK_PRESETS.map((preset) => (
                    <button
                      type="button"
                      key={preset}
                      className={simple.rank === preset ? 'selected' : ''}
                      aria-pressed={simple.rank === preset}
                      onClick={() => void editSimple({ rank: preset }, true)}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
                <DraftNumberInput
                  className="simple-rank-custom"
                  aria-label="Custom LoRA rank"
                  type="number"
                  integer
                  min={1}
                  step={1}
                  value={simple.rank}
                  revision={configRevision}
                  onCommit={(rank) => void editSimple({ rank })}
                />
                <span className="simple-subhint">
                  {alphaSynced
                    ? `alpha = ${simple.rank} (synced)`
                    : `Preserved custom alpha = ${simple.alpha}`}
                </span>
              </div>
            </div>

            <div className="simple-defaults-pill" aria-label="Managed Simple Mode defaults">
              <span className="eyebrow">MANAGED BY SIMPLE MODE</span>
              <span>{simple.defaultsSummary}</span>
            </div>
          </div>
        </section>
        </div>
      </div>
    </div>
  );
}
