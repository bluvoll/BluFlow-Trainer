import { useEffect, useRef, useState } from 'react';
import { useActions } from './actions';
import {
  chooseCategory,
  chooseSimpleSection,
  command,
  edit,
  error,
  subscribeEvents,
  useStore,
} from './store';
import FieldRow, { isFieldRowHidden } from './Fields';
import LRSchedulePreview from './LRSchedulePreview';
import MetricsPanel from './Metrics';
import SettingsGrid from './SettingsGrid';
import { StageExposure } from './StageExposure';
import SimpleSettings from './SimpleSettings';
import TimestepPreview from './TimestepPreview';

const SIMPLE_SECTIONS = [
  { id: 'model', title: 'Model', subtitle: 'MOSS-Image weights' },
  { id: 'run', title: 'Run & Datasets', subtitle: 'Name, output & folders' },
  { id: 'resolution', title: 'Resolution & Batch', subtitle: 'Single, Multi-Res, Staged' },
  { id: 'lora', title: 'Length & LoRA', subtitle: 'Epochs/steps, rank & LR' },
  { id: 'captions', title: 'Captions', subtitle: 'Modes, variants & dropout' },
] as const;

export function Navigation() {
  const { data, state, category, simpleSection } = useStore((value) => ({
      data: value.data,
      state: value.state,
      category: value.category,
      simpleSection: value.simpleSection,
    })),
    { search, setSearch, reveal } = useActions();
  if (!data || !state) return null;
  if (state.uiMode === 'simple') {
    const isAnima = state.simple?.modelFamily === 'anima';
    const modelIssue = Boolean(
      state.simple?.fieldErrors?.transformer_path || state.simple?.fieldErrors?.text_encoder_path,
    );
    const resIssue = Boolean(
      state.platform === 'win32' &&
        state.simple &&
        !state.simple.flashAttnAvailable &&
        state.simple.batchingMode === 'packed',
    );
    return (
      <div className="navigation-panel simple-navigation">
        <div className="simple-nav-header">
          <span className="eyebrow">SIMPLE TRAINING</span>
        </div>
        <div className="section-navigation">
          {SIMPLE_SECTIONS.map((section, idx) => {
            const hasIssue =
              (section.id === 'model' && modelIssue) ||
              (section.id === 'resolution' && resIssue);
            const subtitle =
              section.id === 'model'
                ? isAnima
                  ? 'Anima weights'
                  : 'MOSS-Image weights'
                : section.subtitle;
            return (
              <button
                key={section.id}
                type="button"
                className={simpleSection === section.id ? 'selected' : ''}
                onClick={() => {
                  chooseSimpleSection(section.id);
                  reveal('settings');
                }}
              >
                <span className="simple-nav-index">{idx + 1}</span>
                <span>
                  {section.title}
                  <small>{subtitle}</small>
                </span>
                {hasIssue && (
                  <span className="nav-count nav-count-error" title="Compatibility issue">
                    !
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <div className="simple-nav-footer">
          <p className="hint">
            Need Full Finetuning, LyCORIS, Block LR, or custom quantization?
          </p>
          <button
            type="button"
            onClick={() => {
              void command('mode.set', { mode: 'expert' })
                .then(() => reveal('settings'))
                .catch(error);
            }}
          >
            Switch to Expert Mode
          </button>
        </div>
      </div>
    );
  }
  return (
    <div className="navigation-panel">
      <input
        className="search-input"
        type="search"
        aria-label="Search settings"
        placeholder="Find a setting…"
        value={search}
        onChange={(e) => setSearch(e.target.value)}
      />
      <div className="section-navigation">
        {data.pages
          .filter(([title]) => title !== 'Experimental' || state.validation.experimental)
          .map(([title, groups]) => (
            <button
              key={title}
              className={category === title ? 'selected' : ''}
              onClick={() => {
                chooseCategory(title);
                reveal('settings');
              }}
            >
              <span className="navigation-icon">
                {title === 'Dataset' ? (
                  <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor">
                    <rect x="3" y="3" width="14" height="14" rx="2" />
                    <path d="m4 14 4-4 3 3 2-2 4 4" />
                    <circle cx="13" cy="7" r="1" />
                  </svg>
                ) : title === 'Training' ? (
                  <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor">
                    <path d="m6 3 10 7-10 7z" />
                  </svg>
                ) : (
                  <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor">
                    <path d="M3 5h14M3 10h14M3 15h14" />
                    <circle cx="7" cy="5" r="2" />
                    <circle cx="13" cy="10" r="2" />
                    <circle cx="8" cy="15" r="2" />
                  </svg>
                )}
              </span>
              <span>
                {title}
                <small>{groups.length} sections</small>
              </span>
              <span className="nav-count">
                {groups.reduce((sum, [, keys]) => sum + keys.length, 0)}
              </span>
            </button>
          ))}
      </div>
    </div>
  );
}

export function Settings() {
  const { data, state, category } = useStore((value) => ({
      data: value.data,
      state: value.state,
      category: value.category,
    })),
    { search, setSearch, start } = useActions();
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  useEffect(() => {
    void window.bluflow
      .preferences()
      .then((p) => setCollapsed(new Set(p.collapsed || [])))
      .catch(error);
    const onReset = () => setCollapsed(new Set());
    window.addEventListener('bluflow:preferences-reset', onReset);
    return () => window.removeEventListener('bluflow:preferences-reset', onReset);
  }, []);
  if (!data || !state) return null;
  if (state.uiMode === 'simple') return <SimpleSettings />;
  const pages = search.trim()
    ? data.pages.filter(([title]) => title !== 'Experimental' || state.validation.experimental)
    : data.pages.filter(
        ([title]) =>
          title === category && (title !== 'Experimental' || state.validation.experimental),
      );
  const matching = pages
    .flatMap(([page, groups]) =>
      groups.map(([title, keys]) => ({
        page,
        title,
        keys: keys.filter((key) => {
          if (!search.trim()) return true;
          const query = search.toLowerCase();
          const field = data.fields[key];
          return [key, ...(field.covers || [])].some((candidate) => {
            const meta = data.fields[candidate];
            return meta
              ? `${meta.label} ${meta.tooltip} ${candidate}`.toLowerCase().includes(query)
              : candidate.toLowerCase().includes(query);
          });
        }),
      })),
    )
    .filter((g) => {
      if (!g.keys.length) return false;
      if (search.trim()) return true;
      return g.keys.some((key) => !isFieldRowHidden(data.fields[key], state, false));
    });
  const toggle = (name: string) => {
    const next = new Set(collapsed);
    next.has(name) ? next.delete(name) : next.add(name);
    setCollapsed(next);
    void window.bluflow.preferences({ collapsed: [...next] }).catch(error);
  };
  const all = (collapse: boolean) => {
    const next = new Set(collapsed);
    for (const group of matching) collapse ? next.add(group.title) : next.delete(group.title);
    setCollapsed(next);
    void window.bluflow.preferences({ collapsed: [...next] }).catch(error);
  };
  return (
    <div className="settings-panel">
      <div className="content-heading">
        <div>
          <span className="eyebrow">{search ? 'SEARCH RESULTS' : 'TRAINING SETTINGS'}</span>
          <h2>{search ? `“${search}”` : category}</h2>
        </div>
        <div className="button-row">
          {search && <button onClick={() => setSearch('')}>Clear search</button>}
          <button onClick={() => all(false)}>Expand all</button>
          <button onClick={() => all(true)}>Collapse all</button>
        </div>
      </div>
      <SettingsGrid maxColumns={state.preferences.electron_max_columns}>
        {matching.map((group) => (
          <section className="settings-group" key={group.title}>
            <button
              className="group-heading"
              aria-expanded={search ? true : !collapsed.has(group.title)}
              onClick={() => toggle(group.title)}
            >
              <span>
                {search && <small>{group.page} / </small>}
                {group.title}
              </span>
              <svg
                width="12"
                height="12"
                viewBox="0 0 12 12"
                style={{
                  transform: collapsed.has(group.title) && !search ? 'rotate(-90deg)' : undefined,
                }}
                fill="none"
                stroke="currentColor"
              >
                <path d="m3 4 3 3 3-3" />
              </svg>
            </button>
            {(!collapsed.has(group.title) || search) && (
              <div className="group-content">
                {group.title === 'Dataset Source' &&
                !search.trim() &&
                group.keys.includes('dataset.subsets') &&
                group.keys.includes('dataset.source') &&
                group.keys.includes('dataset.cache_validation') &&
                group.keys.includes('dataset.allow_missing_captions') ? (
                  <>
                    <FieldRow field={data.fields['dataset.subsets']} />
                    <div className="dataset-shared-bar">
                      <div className="section-caption dataset-shared-caption">
                        SHARED DATASET OPTIONS
                      </div>
                      <div className="dataset-shared-pair">
                        <FieldRow field={data.fields['dataset.source']} compact />
                        <FieldRow field={data.fields['dataset.cache_validation']} compact />
                      </div>
                      <FieldRow field={data.fields['dataset.allow_missing_captions']} />
                    </div>
                  </>
                ) : (
                  group.keys.map((key) => (
                    <div key={key}>
                      <FieldRow field={data.fields[key]} searching={Boolean(search.trim())} />
                      {group.title === 'Flow Matching' && key === 'flow.use_ot' && (
                        <TimestepPreview />
                      )}
                      {group.title === 'Resolutions and Batching' &&
                        key === 'train.gradient_accumulation_steps' &&
                        state.flat['resolution_schedule.enabled'] && (
                          <StageExposure flat={state.flat} world={state.selectedGpus.length} />
                        )}
                      {group.title === 'Learning Rate Schedule' &&
                        key === 'resolution_schedule.restart_lr_each_stage' && (
                          <LRSchedulePreview />
                        )}
                    </div>
                  ))
                )}
                {group.keys.includes('quant.matmul_tuning') &&
                  (Boolean(search.trim()) || state.validation.enabled['quant.matmul_tuning']) && (
                    <button
                      disabled={
                        state.busy ||
                        !state.validation.valid ||
                        !state.validation.enabled['quant.matmul_tuning']
                      }
                      onClick={() => void start('calibrate').catch(error)}
                    >
                      Calibrate INT8 kernels
                    </button>
                  )}
              </div>
            )}
          </section>
        ))}
      </SettingsGrid>
      {!matching.length && <div className="empty-panel">No matching settings.</div>}
    </div>
  );
}

export function RunControls() {
  const { state } = useStore((value) => ({ state: value.state })),
    { start, addCurrent, openPreferences } = useActions();
  if (!state) return null;
  const v = state.validation,
    blocked = !v.valid || v.advisories.some(([level]) => level === 'error');
  return (
    <div className="run-panel">
      <section className="run-section">
        <div className="section-caption">COMPUTE</div>
        <div className="gpu-list">
          {state.gpus.map((g) => (
            <label
              key={g.index}
              title={g.name}
              className={'gpu-option ' + (state.selectedGpus.includes(g.index) ? 'chosen' : '')}
            >
              <input
                type={state.multiGpu ? 'checkbox' : 'radio'}
                name="gpu"
                checked={state.selectedGpus.includes(g.index)}
                disabled={state.busy || state.gpus.length === 1}
                onChange={(e) =>
                  void command('gpus.set', {
                    selected: state.multiGpu
                      ? e.target.checked
                        ? [...state.selectedGpus, g.index]
                        : state.selectedGpus.filter((i) => i !== g.index)
                      : [g.index],
                  }).catch(error)
                }
              />
              <span>
                GPU {g.index}
                <small>{g.name}</small>
              </span>
            </label>
          ))}
        </div>
        <p className="hint">
          {state.selectedGpus.length} process{state.selectedGpus.length === 1 ? '' : 'es'}
          {!state.multiGpu ? ' · single GPU on Windows' : ''}
        </p>
        <label className="check">
          <input
            type="checkbox"
            checked={state.preferences.autosave !== false}
            onChange={(e) =>
              void command('preferences.set', { patch: { autosave: e.target.checked } }).catch(
                error,
              )
            }
          />
          Save settings when starting
        </label>
      </section>
      <section className="run-section">
        <div className="section-caption">PREPARATION</div>
        <div className="prep-buttons">
          <button disabled={state.busy} onClick={() => void start('audit').catch(error)}>
            Audit dataset
          </button>
          <button disabled={state.busy} onClick={() => void start('cache').catch(error)}>
            Cache latents
          </button>
          <button disabled={state.busy} onClick={() => void start('dry-run').catch(error)}>
            Cache · dry run
          </button>
        </div>
      </section>
      <section className="run-section validation">
        <div className="section-caption">CONFIGURATION STATUS</div>
        <div className={v.valid ? 'validation-ok' : 'validation-error'}>
          {v.valid ? 'Configuration valid' : v.error}
        </div>
        <p>{v.summary}</p>
        {v.advisories.map(([level, text], i) => (
          <p className={'advisory ' + level} key={i}>
            {text}
          </p>
        ))}
        {v.windowsRepair && (
          <button
            onClick={() => {
              edit('train.attention_backend', 'sdpa');
              edit('train.pack_resolutions', false);
            }}
          >
            Use SDPA and disable native-resolution packing
          </button>
        )}
      </section>
      <div className="run-actions">
        {state.busy ? (
          <button className="danger primary" onClick={() => void command('job.stop').catch(error)}>
            Stop
          </button>
        ) : (
          <button
            className="primary"
            disabled={blocked}
            onClick={() => void start('train').catch(error)}
          >
            Start Training
          </button>
        )}
        <button disabled={blocked} onClick={() => void addCurrent().catch(error)}>
          Save &amp; add to queue
        </button>
        <button className="text-button" onClick={openPreferences}>
          Preferences
        </button>
      </div>
    </div>
  );
}

export function Queue() {
  const { state } = useStore((value) => ({ state: value.state })),
    { ask } = useActions();
  const [selected, setSelected] = useState<number[]>([]),
    [continuing, setContinuing] = useState(false);
  if (!state) return null;
  const chosen = state.queue.find((e) => selected.includes(e.id));
  const perform = (operation: string, direction = 0) =>
    void command('queue.edit', { operation, ids: selected, direction }).catch(error);
  return (
    <div className="queue-panel">
      <div className="queue-toolbar">
        <div className="button-row">
          <button
            onClick={() =>
              void window.bluflow
                .file({ kind: 'toml', multiple: true, defaultPath: state.configDir })
                .then((paths) => paths && command('queue.add', { paths }))
                .catch(error)
            }
          >
            Add TOMLs
          </button>
          <button disabled={!selected.length} onClick={() => perform('move', -1)}>
            Move up
          </button>
          <button disabled={!selected.length} onClick={() => perform('move', 1)}>
            Move down
          </button>
          <button disabled={!selected.length} onClick={() => perform('remove')}>
            Remove selected
          </button>
          <button onClick={() => perform('clear')}>Clear pending</button>
          <button disabled={!selected.length} onClick={() => perform('retry')}>
            Retry selected
          </button>
        </div>
        <div className="button-row">
          <label className="check">
            <input
              type="checkbox"
              checked={continuing}
              disabled={state.busy}
              onChange={(e) => setContinuing(e.target.checked)}
            />
            Continue after errors
          </label>
          <button
            className="primary"
            disabled={state.busy || !state.queue.some((e) => e.status === 'Pending')}
            onClick={() => void command('queue.start', { continueErrors: continuing }).catch(error)}
          >
            Start queue
          </button>
        </div>
      </div>
      <div className="queue-summary">
        {['Pending', 'Caching', 'Training', 'Completed', 'Failed', 'Stopped', 'Skipped'].map(
          (status) => (
            <span key={status}>
              {status} <b>{state.queue.filter((e) => e.status === status).length}</b>
            </span>
          ),
        )}
      </div>
      <div className="queue-list">
        {state.queue.length ? (
          <table>
            <thead>
              <tr>
                <th />
                <th>Status</th>
                <th>Source configuration</th>
              </tr>
            </thead>
            <tbody>
              {state.queue.map((entry) => (
                <tr
                  key={entry.id}
                  className={selected.includes(entry.id) ? 'selected' : ''}
                  onClick={() => setSelected([entry.id])}
                >
                  <td>
                    <input
                      aria-label={'Select ' + entry.source}
                      type="checkbox"
                      checked={selected.includes(entry.id)}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) =>
                        setSelected(
                          e.target.checked
                            ? [...selected, entry.id]
                            : selected.filter((id) => id !== entry.id),
                        )
                      }
                    />
                  </td>
                  <td>
                    <span className={'status-badge ' + entry.status.toLowerCase()}>
                      {entry.status}
                    </span>
                  </td>
                  <td title={entry.source}>{entry.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="empty-panel">
            <strong>No runs queued</strong>
            <span>Add TOMLs or save the current settings to create independent snapshots.</span>
          </div>
        )}
      </div>
      {chosen && (
        <div className="queue-details">
          <span>Source: {chosen.source}</span>
          <span>Snapshot: {chosen.snapshot}</span>
          {chosen.error && <pre className="validation-error">{chosen.error}</pre>}
        </div>
      )}
      <div className="panel-footnote">
        Queued settings are session snapshots. Later source edits do not change them. Stop cancels
        the remaining jobs.
      </div>
    </div>
  );
}

export function Console() {
  const { logs, consoleTotal } = useStore((value) => ({
    logs: value.logs,
    consoleTotal: value.consoleTotal,
  }));
  const [follow, setFollow] = useState(true),
    [history, setHistory] = useState<{ start: number; lines: string[] } | null>(null),
    ref = useRef<HTMLDivElement>(null),
    historyRequest = useRef(0);
  useEffect(
    () =>
      subscribeEvents((event) => {
        if (event.event === 'console_clear') {
          historyRequest.current++;
          setHistory(null);
          setFollow(true);
        }
      }),
    [],
  );
  useEffect(() => {
    if (follow && ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [logs, follow]);
  const read = async (start?: number) => {
    const request = ++historyRequest.current;
    setFollow(false);
    const page = await command('console.read', { start, count: 900 });
    if (request !== historyRequest.current) return;
    setHistory(page);
    if (ref.current) ref.current.scrollTop = 0;
  };
  // The complete compressed history stays in Python; only one page reaches the DOM.
  const visible = history
    ? history.lines.map((text) => ({ text, progress: false }))
    : logs.slice(-900);
  const start = history?.start ?? Math.max(0, consoleTotal - visible.length);
  return (
    <div className="console-panel">
      <div className="console-toolbar">
        <span>{consoleTotal.toLocaleString()} lines</span>
        <button
          disabled={!consoleTotal || start === 0}
          onClick={() => void read(Math.max(0, start - 900)).catch(error)}
        >
          Older
        </button>
        <button
          disabled={!history || history.start + 900 >= consoleTotal}
          onClick={() => void read(start + 900).catch(error)}
        >
          Newer
        </button>
        {history && (
          <input
            className="console-position"
            type="range"
            aria-label="Console history position"
            min={0}
            max={Math.max(0, consoleTotal - 900)}
            value={start}
            onChange={(event) => void read(Number(event.target.value)).catch(error)}
          />
        )}
        <label className="check">
          <input
            type="checkbox"
            checked={follow}
            onChange={(e) => {
              if (e.target.checked) {
                historyRequest.current++;
                setHistory(null);
                setFollow(true);
              } else void read().catch(error);
            }}
          />
          Follow output
        </label>
        <button
          onClick={() =>
            void command('console.text')
              .then((text) => navigator.clipboard.writeText(text))
              .catch(error)
          }
        >
          Copy log
        </button>
        <button onClick={() => void command('console.clear').catch(error)}>Clear console</button>
      </div>
      <div className="console-output" ref={ref} role="log" aria-label="Process console">
        {visible.length ? (
          visible.map((line, i) => (
            <div className={line.progress ? 'progress-line' : ''} key={start + i}>
              {line.text}
            </div>
          ))
        ) : (
          <span className="muted">Process output appears here.</span>
        )}
      </div>
    </div>
  );
}

export const panels: Record<string, { title: string; component: () => React.JSX.Element | null }> =
  {
    navigation: { title: 'Configuration', component: Navigation },
    settings: { title: 'Settings', component: Settings },
    run: { title: 'Run controls', component: RunControls },
    metrics: { title: 'Live Metrics', component: MetricsPanel },
    queue: { title: 'Run Queue', component: Queue },
    console: { title: 'Console', component: Console },
  };
