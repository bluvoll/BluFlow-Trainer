import { useRef, useState } from 'react';
import type { Field, Flat, State } from './types';
import { edit, editMany, error, useStore } from './store';
import { BlockLRPreview } from './BlockLRPreview';
import { DatasetCardsEditor } from './DatasetCardsEditor';
import { ResolutionBatchEditor } from './ResolutionBatchEditor';
import { patchResolutionShift, resolutionShiftModeFromFlat } from './flowShift';
import {
  captureCachedTextDraft,
  patchTextEncoderMode,
  textEncoderModeFromFlat,
  type TextEncoderCacheDraft,
} from './textEncoderMode';

export const editorKinds = [
  'TextEditor',
  'OptTextEditor',
  'PathEditor',
  'IntEditor',
  'OptIntEditor',
  'ImageTargetEditor',
  'FloatEditor',
  'SciEditor',
  'BoolEditor',
  'TrainComponentEditor',
  'ChoiceEditor',
  'OptimizerEditor',
  'NumListEditor',
  'IntListEditor',
  'FloatListEditor',
  'StrListEditor',
  'CheckSetEditor',
  'BucketMapEditor',
  'WeightsEditor',
  'CanvasListEditor',
  'CurriculumEditor',
  'SubsetEditor',
  'BlockLRRangesEditor',
  'ResolutionStagesEditor',
  'ResolutionShiftEditor',
  'TextEncoderModeEditor',
];
export const cleanPct = (v: number) => Number((v * 100).toPrecision(12));
export const numeric = (text: string, integer = false) =>
  text.trim() === ''
    ? null
    : (integer ? /^[+-]?\d+$/ : /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i).test(text) &&
        Number.isFinite(Number(text))
      ? Number(text)
      : text;
const same = (a: any, b: any) => JSON.stringify(a) === JSON.stringify(b);

export function ValueInput({
  value,
  onChange,
  format = String,
  parse = (v: string) => v,
  multiline = false,
  ...props
}: {
  value: any;
  onChange: (v: any) => void;
  format?: (v: any) => string;
  parse?: (v: string) => any;
  [key: string]: any;
}) {
  const formatValue = (v: any) => (v == null ? '' : format(v));
  const [text, setText] = useState(() => formatValue(value));
  const last = useRef(value),
    focused = useRef(false);
  if (!same(value, last.current)) {
    last.current = value;
    if (!focused.current) setText(formatValue(value));
  }
  const Input = multiline ? 'textarea' : 'input';
  return (
    <Input
      {...props}
      value={text}
      onFocus={() => (focused.current = true)}
      onBlur={() => {
        focused.current = false;
        setText(formatValue(value));
      }}
      onChange={(event) => {
        const text = event.target.value;
        setText(text);
        const parsed = parse(text);
        last.current = parsed;
        onChange(parsed);
      }}
    />
  );
}

export function PathInput({
  value,
  onChange,
  kind = 'file',
  placeholder = '',
  label = 'Path',
}: {
  value: any;
  onChange: (v: any) => void;
  kind?: string;
  placeholder?: string;
  label?: string;
}) {
  return (
    <div className="path-input">
      <ValueInput aria-label={label} value={value} placeholder={placeholder} onChange={onChange} />
      <button
        type="button"
        title={'Browse ' + label}
        aria-label={'Browse ' + label}
        onClick={() =>
          void window.bluflow
            .file({ kind: kind === 'folder' ? 'folder' : 'open', defaultPath: value || undefined })
            .then((path) => {
              if (path) onChange(path);
            })
            .catch(error)
        }
      >
        <FolderIcon />
      </button>
    </div>
  );
}
export function FolderIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
    >
      <path d="M3 7V5h6l2 2h10v13H3z" />
      <path d="M3 10h18" />
    </svg>
  );
}
export function CloseIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      aria-hidden="true"
    >
      <path d="m4 4 8 8m0-8-8 8" />
    </svg>
  );
}
function DiceIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
    >
      <rect x="3" y="3" width="14" height="14" rx="2.5" />
      <circle cx="7" cy="7" r="1" fill="currentColor" stroke="none" />
      <circle cx="13" cy="7" r="1" fill="currentColor" stroke="none" />
      <circle cx="10" cy="10" r="1" fill="currentColor" stroke="none" />
      <circle cx="7" cy="13" r="1" fill="currentColor" stroke="none" />
      <circle cx="13" cy="13" r="1" fill="currentColor" stroke="none" />
    </svg>
  );
}

const tableDrafts = new Map<string, { revision: number; rows: Flat[] }>();
let cachedTextDraft: { revision: number; draft: TextEncoderCacheDraft } | null = null;
function TargetInput({
  value,
  onChange,
  label = 'Image weighting',
}: {
  value: any;
  onChange: (value: any) => void;
  label?: string;
}) {
  const retained = useRef(1);
  if (typeof value === 'number') retained.current = value;
  return (
    <div className="image-weighting">
      <label className="check">
        <span className="weight-switch">
          <input
            type="checkbox"
            role="switch"
            aria-label={`${label}: use target images`}
            checked={value != null}
            onChange={(e) => onChange(e.target.checked ? retained.current : null)}
          />
          <span className="switch-track" aria-hidden="true" />
        </span>
        {value == null ? 'Repeats' : 'Target images'}
      </label>
      {value != null && (
        <ValueInput
          aria-label={`${label}: target image count`}
          type="number"
          min="0"
          step="1"
          value={value}
          parse={(text) => numeric(text, true) ?? ''}
          onChange={onChange}
        />
      )}
    </div>
  );
}

function TableEditor({
  field,
  value,
  onChange,
}: {
  field: Field;
  value: any;
  onChange: (v: any) => void;
}) {
  const { data, state, configRevision } = useStore((value) => ({
    data: value.data,
    state: value.state,
    configRevision: value.configRevision,
  }));
  const kind = field.kind,
    curriculum = kind === 'CurriculumEditor',
    blockRanges = kind === 'BlockLRRangesEditor';
  const cacheKey = field.key;
  const [retained, setRetained] = useState<Flat[]>(() => {
    const draft = tableDrafts.get(cacheKey);
    return draft?.revision === configRevision ? draft.rows : [];
  });
  const rows: Flat[] = Array.isArray(value) && value.length ? value : curriculum ? retained : [];
  const enabled = !curriculum || (Array.isArray(value) && value.length > 0);
  const commit = (next: Flat[], forceEnable = false) => {
    setRetained(next);
    tableDrafts.set(cacheKey, { revision: configRevision, rows: next });
    onChange(curriculum && !enabled && !forceEnable ? [] : next);
  };
  const columns = curriculum
    ? ['Start %', 't min', 't max', 'Mode', 'LR ×']
    : ['First block', 'Last block', 'LR target (×)', 'Scale LR by depth'];
  const blockCount = state?.flat['train.model_family'] === 'anima' ? 28 : 42;
  const firstBlock = blockRanges
    ? Array.from({ length: blockCount }, (_, i) => i).find(
        (i) => !rows.some((row) => i >= row.start && i <= row.end),
      )
    : undefined;
  const add = () => {
    const row = curriculum
      ? {
          at: rows.length ? Math.min(0.99, Number(rows.at(-1)?.at || 0) + 0.1) : 0,
          t_range: [0, 1],
          mode: 'fullres',
          lr_mul: 1,
        }
      : { start: firstBlock, end: firstBlock, lr_mul: 1 };
    commit([...rows, row], curriculum);
  };
  const cell = (row: Flat, index: number, column: number) => {
    const set = (key: string, v: any) =>
      commit(rows.map((r, i) => (i === index ? { ...r, [key]: v } : r)));
    if (curriculum) {
      const rowDisabled = !enabled;
      if (column === 3)
        return (
          <select
            aria-label={`Phase ${index + 1} mode`}
            value={row.mode}
            disabled={rowDisabled}
            onChange={(e) => set('mode', e.target.value)}
          >
            <option value="fullres">fullres</option>
            <option value="texture">texture</option>
          </select>
        );
      const v =
        column === 0
          ? row.at
          : column === 4
            ? (row.lr_mul ?? 1)
            : (row.t_range?.[column - 1] ?? (column === 1 ? 0 : 1));
      return (
        <ValueInput
          aria-label={`Phase ${index + 1} ${columns[column]}`}
          type="number"
          step="any"
          disabled={rowDisabled}
          value={v}
          format={(val) =>
            column === 0 && typeof val === 'number' ? String(cleanPct(val)) : String(val)
          }
          parse={(text) => {
            const n = numeric(text);
            if (n === null) return '';
            return column === 0 && typeof n === 'number' ? n / 100 : n;
          }}
          onChange={(val) => {
            if (column === 0) set('at', val);
            else if (column === 4) set('lr_mul', val);
            else
              set(
                't_range',
                column === 1 ? [val, row.t_range?.[1] ?? 1] : [row.t_range?.[0] ?? 0, val],
              );
          }}
        />
      );
    }
    const label = `Range ${index + 1} ${columns[column]}`;
    if (column === 3)
      return (
        <input
          aria-label={label}
          type="checkbox"
          checked={row.scale_by_depth === true}
          onChange={(event) => set('scale_by_depth', event.target.checked)}
        />
      );
    const key = ['start', 'end', 'lr_mul'][column];
    return (
      <ValueInput
        aria-label={label}
        type="number"
        min="0"
        max={column < 2 ? blockCount - 1 : undefined}
        step={column < 2 ? 1 : 'any'}
        value={row[key]}
        parse={(text) => numeric(text, column < 2)}
        onChange={(value) => set(key, value)}
      />
    );
  };
  return (
    <div className={'table-editor ' + (blockRanges ? 'block-lr-ranges' : '')}>
      {curriculum && (
        <label className="check">
          <input
            type="checkbox"
            checked={enabled}
            onChange={(e) => {
              if (e.target.checked) {
                const next = retained.length
                  ? retained
                  : [{ at: 0, t_range: [0, 1], mode: 'fullres', lr_mul: 1 }];
                setRetained(next);
                onChange(next);
              } else {
                setRetained(rows);
                tableDrafts.set(cacheKey, { revision: configRevision, rows });
                onChange([]);
              }
            }}
          />
          Enable curriculum
        </label>
      )}
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c}>{c}</th>
              ))}
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index}>
                {columns.map((_, column) => (
                  <td key={column}>{cell(row, index, column)}</td>
                ))}
                <td>
                  <button
                    aria-label={`Remove row ${index + 1}`}
                    title="Remove row"
                    disabled={curriculum && !enabled}
                    onClick={() => commit(rows.filter((_, i) => i !== index))}
                  >
                    <CloseIcon />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && <div className="empty-table">No rows configured.</div>}
      </div>
      <div className="table-actions">
        <button onClick={add} disabled={blockRanges && firstBlock === undefined}>
          Add {curriculum ? 'phase' : 'range'}
        </button>
        {curriculum && (
          <button
            onClick={() => {
              const next = data?.curriculumPreset || [];
              setRetained(next);
              tableDrafts.set(cacheKey, { revision: configRevision, rows: next });
              onChange(next);
            }}
          >
            TrainTrain schedule
          </button>
        )}
        <button
          disabled={curriculum && !enabled}
          onClick={() => {
            setRetained([]);
            tableDrafts.delete(cacheKey);
            onChange([]);
          }}
        >
          Clear
        </button>
      </div>
      {blockRanges && <BlockLRPreview preview={state?.validation.blockLRPreview ?? null} />}
    </div>
  );
}

function Editor({ field, value }: { field: Field; value: any }) {
  const { state, configRevision } = useStore((value) => ({
    state: value.state,
    configRevision: value.configRevision,
  }));
  const set = (v: any) => edit(field.key, v),
    a = field.args,
    k = field.kwargs;
  const label = field.label;
  if (field.kind === 'ImageTargetEditor') return <TargetInput value={value} onChange={set} />;
  if (field.kind === 'SubsetEditor') return <DatasetCardsEditor />;
  if (field.kind === 'ResolutionStagesEditor') return <ResolutionBatchEditor />;
  if (field.kind === 'ResolutionShiftEditor') {
    const flat = state?.flat ?? {};
    const isMoss = flat['flow.timestep_sample_method'] === 'moss';
    const mode = resolutionShiftModeFromFlat(flat);
    return (
      <select
        aria-label={label}
        value={mode}
        onChange={(e) => {
          const next = e.target.value as 'none' | 'flux' | 'cabal' | 'res';
          editMany(patchResolutionShift(next));
        }}
      >
        {mode === 'invalid' && <option value="invalid">Multiple shifts (invalid)</option>}
        <option value="none">{isMoss ? 'None' : 'Static / None'}</option>
        {(!isMoss || mode === 'flux') && <option value="flux">Flux shift</option>}
        {(!isMoss || mode === 'cabal') && <option value="cabal">Cabal shift</option>}
        <option value="res">SNR shift (√(N/4096))</option>
      </select>
    );
  }
  if (field.kind === 'TextEncoderModeEditor') {
    const flat = state?.flat ?? {};
    const mode = textEncoderModeFromFlat(flat);
    return (
      <select
        aria-label={label}
        value={mode}
        onChange={(e) => {
          const next = e.target.value as 'live_gpu' | 'live_offload' | 'cached';
          if (mode === 'cached' && next !== 'cached') {
            cachedTextDraft = { revision: configRevision, draft: captureCachedTextDraft(flat) };
          }
          const restore =
            next === 'cached' && cachedTextDraft?.revision === configRevision
              ? cachedTextDraft.draft
              : null;
          editMany(patchTextEncoderMode(next, restore));
        }}
      >
        {mode === 'invalid' && <option value="invalid">Cached + offload (invalid)</option>}
        <option value="live_gpu">Live (GPU)</option>
        <option value="live_offload">Live (CPU offload)</option>
        <option value="cached">Cached (unloaded)</option>
      </select>
    );
  }
  if (['CurriculumEditor', 'BlockLRRangesEditor'].includes(field.kind))
    return <TableEditor field={field} value={value} onChange={set} />;
  if (field.kind === 'BoolEditor')
    return (
      <label className="check">
        <input
          aria-label={label}
          type="checkbox"
          checked={!!value}
          onChange={(e) => set(e.target.checked)}
        />
        {a[0] || label}
      </label>
    );
  if (field.kind === 'PathEditor')
    return <PathInput label={label} value={value} kind={a[0]} onChange={(v) => set(v || (k.optional === false ? '' : null))} />;
  if (field.kind === 'ChoiceEditor' || field.kind === 'OptimizerEditor') {
    const labels = a[0] || [],
      values: any[] = k.values ?? a[1] ?? labels;
    const index = values.findIndex((v) => same(v, value));
    return (
      <select
        aria-label={label}
        value={index < 0 ? 'unknown' : String(index)}
        onChange={(e) => set(values[Number(e.target.value)])}
      >
        {index < 0 && (
          <option value="unknown">{k.imported_labels?.[value] || `${value} (not in this build)`}</option>
        )}
        {labels.map((text: string, i: number) => (
          <option
            key={i}
            value={i}
            disabled={
              field.key === 'train.attention_backend' &&
              values[i] === 'torch_varlen' &&
              state?.platform === 'win32'
            }
          >
            {text}
          </option>
        ))}
      </select>
    );
  }
  if (field.kind === 'TrainComponentEditor')
    return (
      <div className="component-lr">
        <label className="check">
          <input
            type="checkbox"
            aria-label={a[0] || label}
            checked={value !== 0}
            onChange={(e) => set(e.target.checked ? null : 0)}
          />
          {a[0] || label}
        </label>
        <ValueInput
          aria-label="AdaLN learning rate"
          disabled={value === 0}
          value={value === 0 ? null : value}
          placeholder="Blank = main optimizer LR"
          onChange={set}
          parse={(s) => numeric(s)}
        />
      </div>
    );
  if (field.kind === 'WeightsEditor') {
    const mode = state?.flat._imported_caption?.mode === 'mixed_custom'
      ? 'mixed_custom'
      : state?.flat['dataset.caption.caption_mode'];
    return (
      <div className="weights">
        {(a[0]?.[mode] || []).map((key: string) => (
          <label key={key}>
            {k.labels?.[key] || key}
            <input
              aria-label={`${label} ${k.labels?.[key] || key}`}
              type="number"
              min="0"
              max="1000"
              step="any"
              value={value?.[key] ?? 0}
              onChange={(e) => set({ ...value, [key]: numeric(e.target.value) ?? 0 })}
            />
          </label>
        ))}
      </div>
    );
  }
  if (field.kind === 'CheckSetEditor')
    return (
      <div className="check-set">
        {a[0].map((option: string) => (
          <label className="check" key={option} title={k.tooltips?.[option]}>
            <input
              aria-label={option}
              type="checkbox"
              checked={value?.includes(option) || false}
              onChange={(e) =>
                set(
                  e.target.checked
                    ? [...(value || []), option]
                    : (value || []).filter((v: string) => v !== option),
                )
              }
            />
            {option}
          </label>
        ))}
      </div>
    );
  if (field.kind === 'BucketMapEditor')
    return (
      <ValueInput
        aria-label={label}
        value={value}
        placeholder="4 or 768=16, 1024=12"
        format={(v) =>
          typeof v === 'object'
            ? Object.entries(v)
                .map(([k, v]) => `${k}=${v}`)
                .join(', ')
            : String(v)
        }
        parse={(s) => {
          if (!s.includes('=')) return numeric(s, true) ?? 1;
          const result: Flat = {};
          for (const item of s.split(',')) {
            const [key, val] = item.split('=');
            if (
              !/^\s*\d+\s*$/.test(key) ||
              val === undefined ||
              typeof numeric(val, true) !== 'number'
            )
              return s;
            result[Number(key)] = Number(val);
          }
          return result;
        }}
        onChange={set}
      />
    );
  if (
    [
      'IntListEditor',
      'FloatListEditor',
      'NumListEditor',
      'StrListEditor',
      'CanvasListEditor',
    ].includes(field.kind)
  ) {
    const canvas = field.kind === 'CanvasListEditor',
      strings = field.kind === 'StrListEditor';
    return (
      <ValueInput
        aria-label={label}
        value={value}
        multiline={strings || canvas}
        style={strings || canvas ? { minHeight: k.height || 54, resize: 'vertical' } : undefined}
        placeholder={a[0] || 'Comma-separated values'}
        format={(v) =>
          Array.isArray(v)
            ? v.map((v) => (Array.isArray(v) ? v.join('x') : v)).join(', ')
            : String(v)
        }
        parse={(s) => {
          if (!s.trim()) return strings || canvas ? [] : null;
          const pieces = s
            .replaceAll('\n', ',')
            .replaceAll(';', ',')
            .split(',')
            .map((p) => p.trim())
            .filter(Boolean);
          if (strings) return k.as_set || a[1] === true ? [...new Set(pieces)].sort() : pieces;
          if (canvas) {
            const values = pieces.map((p) => p.toLowerCase().split('x').map(Number));
            return values.every(
              (p) => p.length === 2 && p.every((n) => Number.isFinite(n) && n > 0),
            )
              ? values
              : s;
          }
          const values = pieces.map((v) => numeric(v, field.kind === 'IntListEditor'));
          return values.every((v) => typeof v === 'number') ? values : s;
        }}
        onChange={set}
      />
    );
  }
  if (['FloatEditor', 'IntEditor', 'OptIntEditor', 'SciEditor'].includes(field.kind)) {
    const integer = field.kind === 'IntEditor' || field.kind === 'OptIntEditor';
    const optional = field.kind === 'OptIntEditor' || Boolean(k.optional);
    const input = (
      <ValueInput
        aria-label={label}
        value={value}
        type={field.kind === 'SciEditor' ? 'text' : 'number'}
        inputMode="decimal"
        min={a[0] !== undefined && typeof a[0] === 'number' ? a[0] : undefined}
        max={a[1]}
        step={k.step ?? a[2] ?? (integer ? 1 : 'any')}
        placeholder={
          field.key === 'block_lr.min_lr_mul'
            ? '0.1'
            : field.key === 'train.seed'
              ? '-1 = random'
              : typeof a[0] === 'string'
                ? a[0]
                : k.optional
                  ? 'Unset'
                  : ''
        }
        parse={(s) => {
          const v = numeric(s, integer);
          return v === null && !optional ? '' : v;
        }}
        onChange={set}
      />
    );
    if (field.key === 'train.seed') {
      const randomActive = value === -1;
      const rollFixed = () => {
        const buf = new Uint32Array(1);
        crypto.getRandomValues(buf);
        return buf[0] & 0x7fffffff;
      };
      return (
        <div className="seed-input">
          {input}
          <button
            type="button"
            className={randomActive ? 'selected' : ''}
            aria-label="Random seed each start (-1)"
            aria-pressed={randomActive}
            title={
              randomActive
                ? 'Random seed on each start (-1) — click to pick a fixed random seed'
                : 'Use random seed on each start (-1)'
            }
            onClick={() => set(randomActive ? rollFixed() : -1)}
          >
            <DiceIcon />
          </button>
        </div>
      );
    }
    return input;
  }
  if (['TextEditor', 'OptTextEditor'].includes(field.kind))
    return (
      <ValueInput
        aria-label={label}
        value={value}
        placeholder={a[0] || ''}
        parse={(s) =>
          field.kind === 'OptTextEditor' && !s.trim()
            ? null
            : k.strip === false || a[1] === false
              ? s
              : s.trim()
        }
        onChange={set}
      />
    );
  throw Error('Unimplemented editor: ' + field.kind);
}

const AUTO_HIDE_WHEN_DISABLED = new Set([
  'schedule.min_lr_ratio',
  'schedule.d',
  'schedule.global_d',
  'schedule.local_d',
  'schedule.weight_power',
  'schedule.num_segments',
  'flow.logit_mean',
  'flow.sigmoid_scale',
  'flow.shift',
  'flow.cabal_shift_offset',
  'flow.moss_mu',
  'flow.moss_std',
  'flow.moss_cutoff',
  'flow.moss_uniform_mix',
  'flow.moss_p_full',
  'flow.moss_steps',
  'flow.phase_mapping',
  'component_lr.adaln',
  'adapter.lycoris_algo',
  'adapter.lokr_factor',
  'adapter.lokr_decompose_both',
  'adapter.lokr_init',
  'adapter.lycoris_bypass',
  'adapter.lycoris_wd_on_output',
  'adapter.rank',
  'adapter.dtype',
  'adapter.alpha',
  'adapter.dropout',
  'adapter.loraplus_lr_ratio',
  'adapter.moss_train_text_refiner',
  'adapter.anima_train_llm_adapter',
  'adapter.init',
  'optimizer.mnd_beta2',
  'optimizer.mnd_centered',
  'optimizer.mnd_num_sweeps',
  'optimizer.mnd_angular_ball',
  'optimizer.mnd_angular_ball_clip',
  'optimizer.mnd_cautious',
  'optimizer.mnd_lr_1d',
  'optimizer.mnd_compile_step',
  'optimizer.riemann_loi_batches',
  'optimizer.riemann_loi_scale',
  'optimizer.riemann_loi_zero_offset',
  'quant.backend',
  'quant.mode',
  'quant.weights_dtype',
  'quant.use_quantized_matmul',
  'quant.use_hadamard',
  'quant.matmul_tuning',
  'quant.skip_policy',
  'quant.extra_skip',
  'quant.text_encoder_weights_dtype',
  'quant.use_stochastic_rounding',
  'quant.group_size',
  'quant.dynamic_loss_threshold',
  'train.text_cache_batch_size',
  'train.caption_variations',
  'train.caption_cache_path',
  'train.compile_text_encoder',
  'train.text_encoder_embedding_only',
  'train.activation_offload_budget_mb',
  'train.activation_offload_pin_memory',
  'train.activation_offload_prefetch',
  'train.pack_mode',
  'train.pack_token_budget',
  'train.compile_dynamic',
  'train.compile_regional',
  'train.tokenizer_2_path',
  'train.grad_align_eta',
  'train.grad_align_steps',
  'train.grad_align_targets',
]);

export function isFieldRowHidden(field: Field, state: State, searching = false): boolean {
  const flowShiftInactive =
    field.key === 'flow.shift' &&
    (state.flat['flow.timestep_sample_method'] === 'moss' ||
      Boolean(state.flat['flow.flux_shift']));
  const explicitNonMage =
    state.flat['train.model_family'] === 'moss_image' ||
    state.flat['train.model_family'] === 'flux3' ||
    state.flat['train.model_family'] === 'anima';
  const liveTextNonMageHidden =
    (field.key === 'train.compile_text_encoder' ||
      field.key === 'train.text_encoder_embedding_only') &&
    explicitNonMage &&
    !state.flat[field.key];
  const compressedAdalnHidden =
    field.key === 'train.compressed_adaln_dtype' &&
    explicitNonMage &&
    (state.flat[field.key] ?? 'float32') === 'float32';
  const checkpointBlocksHidden =
    field.key === 'train.checkpoint_blocks' &&
    (!state.flat['train.gradient_checkpointing'] ||
      state.flat['train.model_family'] === 'flux3') &&
    (!Array.isArray(state.flat[field.key]) || state.flat[field.key].length === 0);
  const disabled =
    field.kind !== 'ResolutionStagesEditor' &&
    field.kind !== 'SubsetEditor' &&
    (state.validation.enabled[field.key] === false || flowShiftInactive);
  if (field.kind === 'WeightsEditor' && disabled) return true;
  if (
    !searching &&
    ((AUTO_HIDE_WHEN_DISABLED.has(field.key) && disabled) ||
      liveTextNonMageHidden ||
      compressedAdalnHidden ||
      checkpointBlocksHidden)
  )
    return true;
  if (
    state.flat['resolution_schedule.enabled'] &&
    ((state.flat['resolution_schedule.unit'] !== 'epochs' && field.key === 'train.epochs') ||
      (state.flat['resolution_schedule.unit'] === 'steps' &&
        field.key === 'train.save_every_epochs'))
  )
    return true;
  if (
    state.flat['resolution_schedule.enabled'] &&
    state.flat['resolution_schedule.unit'] !== 'steps' &&
    field.key === 'train.max_steps'
  )
    return true;
  if (field.key === 'dataset.num_repeats' && state.flat['dataset.target_images'] != null)
    return true;
  return false;
}

export default function FieldRow({
  field,
  searching = false,
  compact = false,
}: {
  field: Field;
  searching?: boolean;
  compact?: boolean;
}) {
  const { state, configRevision } = useStore((value) => ({
    state: value.state,
    configRevision: value.configRevision,
  }));
  if (!state) return null;
  if (isFieldRowHidden(field, state, searching)) return null;
  const flowShiftInactive =
    field.key === 'flow.shift' &&
    (state.flat['flow.timestep_sample_method'] === 'moss' ||
      Boolean(state.flat['flow.flux_shift']));
  const disabled =
    field.kind !== 'ResolutionStagesEditor' &&
    field.kind !== 'SubsetEditor' &&
    (state.validation.enabled[field.key] === false || flowShiftInactive);
  const full = [
    'CurriculumEditor',
    'SubsetEditor',
    'BlockLRRangesEditor',
    'ResolutionStagesEditor',
  ].includes(field.kind);
  return (
    <fieldset
      className={
        'field-row ' +
        (full ? 'field-full ' : '') +
        (field.inline ? 'field-inline ' : '') +
        (compact ? 'field-compact' : '')
      }
      disabled={disabled}
      title={field.tooltip}
      data-field={field.key}
      data-covers={field.covers?.length ? field.covers.join(' ') : undefined}
    >
      {!field.inline && <label className="field-label">{field.label}</label>}
      <div className="field-control">
        <Editor key={configRevision} field={field} value={state.flat[field.key]} />
      </div>
    </fieldset>
  );
}
