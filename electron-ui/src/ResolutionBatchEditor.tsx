import { useEffect, useRef, useState } from 'react';
import { CloseIcon, ValueInput, cleanPct, numeric } from './Fields';
import { editMany, useStore } from './store';
import {
  detectMismatch,
  externalSignature,
  findDuplicateResolutions,
  isPositiveInt,
  isTokenPacking,
  nextResolutionTier,
  patchFromRows,
  rowsFromFlat,
  type ResolutionRow,
} from './resolutionBatch';

export function ResolutionBatchEditor() {
  const { state, configRevision } = useStore((value) => ({
    state: value.state,
    configRevision: value.configRevision,
  }));
  const nextId = useRef(1);
  const allocateId = () => nextId.current++;

  const flat = state?.flat ?? {};
  const signature = externalSignature(flat);
  const lastCommitted = useRef<{ revision: number; signature: string }>({
    revision: configRevision,
    signature,
  });

  const [rows, setRows] = useState<ResolutionRow[]>(() => rowsFromFlat(flat, allocateId));

  useEffect(() => {
    if (
      lastCommitted.current.revision !== configRevision ||
      lastCommitted.current.signature !== signature
    ) {
      lastCommitted.current = { revision: configRevision, signature };
      setRows(rowsFromFlat(flat, allocateId));
    }
  }, [configRevision, signature]);

  if (!state) return null;

  const staged = Boolean(flat['resolution_schedule.enabled']);
  const explicitEpochs = flat['resolution_schedule.unit'] === 'stage_epochs';
  const tokenPacking = isTokenPacking(flat);
  const batchDisabled = state.validation.enabled['train.batch_size'] === false || tokenPacking;
  const durationHeader = explicitEpochs ? 'Epochs' : 'Share %';
  const durationKey = explicitEpochs ? 'epochs' : 'share';

  const commit = (nextRows: ResolutionRow[]) => {
    const patch = patchFromRows(nextRows, flat);
    const merged = { ...flat, ...patch };
    lastCommitted.current = {
      revision: configRevision,
      signature: externalSignature(merged),
    };
    setRows(nextRows);
    editMany(patch);
  };

  const updateRow = (index: number, patch: Partial<ResolutionRow>) => {
    commit(rows.map((row, i) => (i === index ? { ...row, ...patch } : row)));
  };

  const addRow = () => {
    const lastBatch = rows.at(-1)?.batch;
    const defaultBatch = isPositiveInt(lastBatch) ? lastBatch : 1;
    const resolution = nextResolutionTier(rows, flat['dataset.max_bucket_reso']);
    const nextRow: ResolutionRow = {
      id: allocateId(),
      resolution,
      batch: defaultBatch,
      share: staged && !explicitEpochs ? 0.2 : null,
      epochs: staged && explicitEpochs ? 1 : null,
      lr_mul: staged ? 1 : null,
    };
    commit([...rows, nextRow]);
  };

  const removeRow = (index: number) => {
    if (rows.length <= 1) return;
    commit(rows.filter((_, i) => i !== index));
  };

  const syncTiers = () => {
    const repaired = rows.map((row) => ({
      ...row,
      batch: isPositiveInt(row.batch) ? row.batch : 1,
      share: staged && !explicitEpochs ? (row.share ?? 0.2) : row.share,
      epochs: staged && explicitEpochs ? (row.epochs ?? 1) : row.epochs,
      lr_mul: staged ? (row.lr_mul ?? 1) : row.lr_mul,
    }));
    commit(repaired);
  };

  const duplicates = findDuplicateResolutions(rows);
  const mismatch = detectMismatch(flat);
  const shareSum =
    staged && !explicitEpochs && rows.every((r) => typeof r.share === 'number')
      ? cleanPct(rows.reduce((sum, r) => sum + (r.share as number), 0))
      : null;

  const gradAccum = flat['train.gradient_accumulation_steps'];
  const processes = Math.max(1, state.selectedGpus.length);
  const showNonStagedPreview =
    !staged &&
    !batchDisabled &&
    isPositiveInt(gradAccum) &&
    rows.length > 0 &&
    duplicates.length === 0 &&
    rows.every((r) => isPositiveInt(r.resolution) && isPositiveInt(r.batch));

  return (
    <div className="table-editor resolution-batch-editor">
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Resolution</th>
              <th>Batch</th>
              <th className={!staged ? 'col-muted' : undefined}>{durationHeader}</th>
              <th className={!staged ? 'col-muted' : undefined}>LR %</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={row.id}>
                <td>
                  <ValueInput
                    aria-label={`Row ${index + 1} Resolution`}
                    type="number"
                    min="1"
                    step="1"
                    value={row.resolution}
                    parse={(text) => numeric(text, true) ?? ''}
                    onChange={(val) => updateRow(index, { resolution: val })}
                  />
                </td>
                <td>
                  <ValueInput
                    aria-label={`Row ${index + 1} Batch`}
                    type="number"
                    min="1"
                    step="1"
                    disabled={batchDisabled}
                    placeholder={batchDisabled ? '—' : ''}
                    value={batchDisabled ? null : row.batch}
                    parse={(text) => numeric(text, true) ?? ''}
                    onChange={(val) => updateRow(index, { batch: val })}
                  />
                </td>
                <td>
                  <ValueInput
                    aria-label={`Row ${index + 1} ${durationHeader}`}
                    type="number"
                    step="any"
                    disabled={!staged}
                    placeholder={!staged ? '—' : ''}
                    value={row[durationKey]}
                    format={(val) =>
                      !explicitEpochs && typeof val === 'number'
                        ? String(cleanPct(val))
                        : String(val)
                    }
                    parse={(text) => {
                      const n = numeric(text);
                      if (n === null) return '';
                      return !explicitEpochs && typeof n === 'number' ? n / 100 : n;
                    }}
                    onChange={(val) => updateRow(index, { [durationKey]: val })}
                  />
                </td>
                <td>
                  <ValueInput
                    aria-label={`Row ${index + 1} LR %`}
                    type="number"
                    max={300}
                    step="any"
                    disabled={!staged}
                    placeholder={!staged ? '—' : ''}
                    value={row.lr_mul}
                    format={(val) =>
                      typeof val === 'number' ? String(cleanPct(val)) : String(val)
                    }
                    parse={(text) => {
                      const n = numeric(text);
                      if (n === null) return '';
                      return typeof n === 'number' ? n / 100 : n;
                    }}
                    onChange={(val) => updateRow(index, { lr_mul: val })}
                  />
                </td>
                <td>
                  <button
                    type="button"
                    aria-label={`Remove row ${index + 1}`}
                    title={
                      rows.length <= 1 ? 'At least one resolution tier is required' : 'Remove row'
                    }
                    disabled={rows.length <= 1}
                    onClick={() => removeRow(index)}
                  >
                    <CloseIcon />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="table-actions">
        <button type="button" onClick={addRow}>
          Add resolution
        </button>
        {mismatch && (
          <button type="button" onClick={syncTiers}>
            Sync tiers
          </button>
        )}
      </div>
      {duplicates.length > 0 && (
        <p className="resolution-warning">
          Duplicate resolution{duplicates.length === 1 ? '' : 's'}:{' '}
          {duplicates.map((r) => `${r}px`).join(', ')}. Each row must have a unique resolution.
        </p>
      )}
      {mismatch && <p className="resolution-warning">{mismatch}</p>}
      {shareSum !== null && Math.abs(shareSum - 100) > 1e-6 && (
        <p className="resolution-warning">Share total is {shareSum}% (must equal 100%).</p>
      )}
      {batchDisabled && (
        <p className="stage-preview">
          Batch column is inactive while MOSS token-budget packing is active.
        </p>
      )}
      {staged && state.validation.stages && (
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
      {showNonStagedPreview && (
        <div className="stage-preview">
          {rows.map((row) => (
            <div key={row.id}>
              {row.resolution}px · effective batch{' '}
              {(row.batch as number) * processes * (gradAccum as number)}
            </div>
          ))}
        </div>
      )}
      {staged && explicitEpochs && (
        <p className="hint">
          Enter epochs per stage, including fractions. Switching from step shares starts at 1 epoch
          per stage; review each duration.
        </p>
      )}
    </div>
  );
}
