import { useEffect, useRef, useState } from 'react';
import { CloseIcon, FolderIcon, PathInput, ValueInput, numeric } from './Fields';
import { editMany, error, useStore } from './store';
import {
  cardsFromFlat,
  externalDatasetSignature,
  formatSubfolderScanSummary,
  hasTextureCurriculum,
  mergeSubfolderCards,
  patchFromCards,
  type DatasetCard,
} from './datasetCards';
import type { DatasetSubfolderScan } from './types';

function PlusIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      aria-hidden="true"
    >
      <path d="M8 3v10M3 8h10" />
    </svg>
  );
}

export function DatasetCardsEditor() {
  const { state, configRevision } = useStore((value) => ({
    state: value.state,
    configRevision: value.configRevision,
  }));
  const nextId = useRef(1);
  const allocateId = () => nextId.current++;
  const retainedTargets = useRef<Map<number, number>>(new Map());

  const flat = state?.flat ?? {};
  const signature = externalDatasetSignature(flat);
  const lastCommitted = useRef<{ revision: number; signature: string }>({
    revision: configRevision,
    signature,
  });

  const [cards, setCards] = useState<DatasetCard[]>(() => cardsFromFlat(flat, allocateId));
  const [scanNote, setScanNote] = useState('');
  const [scanning, setScanning] = useState(false);

  useEffect(() => {
    if (
      lastCommitted.current.revision !== configRevision ||
      lastCommitted.current.signature !== signature
    ) {
      const revisionChanged = lastCommitted.current.revision !== configRevision;
      lastCommitted.current = { revision: configRevision, signature };
      retainedTargets.current.clear();
      setCards(cardsFromFlat(flat, allocateId));
      if (revisionChanged) setScanNote('');
    }
  }, [configRevision, signature]);

  if (!state) return null;

  const showTexture = hasTextureCurriculum(flat);

  const commit = (nextCards: DatasetCard[]) => {
    const patch = patchFromCards(nextCards);
    const merged = { ...flat, ...patch };
    lastCommitted.current = {
      revision: configRevision,
      signature: externalDatasetSignature(merged),
    };
    setCards(nextCards);
    editMany(patch);
  };

  const updateCard = (index: number, patch: Partial<DatasetCard>) => {
    commit(cards.map((card, i) => (i === index ? { ...card, ...patch } : card)));
  };

  const toggleWeightMode = (index: number, useTarget: boolean) => {
    const card = cards[index];
    if (!card) return;
    if (useTarget) {
      const remembered = retainedTargets.current.get(card.id) ?? 1;
      updateCard(index, { target_images: remembered });
    } else {
      if (typeof card.target_images === 'number') {
        retainedTargets.current.set(card.id, card.target_images);
      }
      updateCard(index, { target_images: null });
    }
  };

  const updateTarget = (index: number, value: number | string | null) => {
    const card = cards[index];
    if (card && typeof value === 'number') {
      retainedTargets.current.set(card.id, value);
    }
    updateCard(index, { target_images: value });
  };

  const addCard = () => {
    const nextCard: DatasetCard = {
      id: allocateId(),
      path: '',
      num_repeats: 1,
      target_images: null,
      mask_path: '',
      texture: true,
    };
    commit([...cards, nextCard]);
  };

  const addSubfolders = async () => {
    const lastPath = [...cards]
      .reverse()
      .find((card) => card.path.trim() !== '')?.path;
    try {
      const chosen = await window.bluflow.file({
        kind: 'folder',
        defaultPath: lastPath || undefined,
      });
      if (!chosen || typeof chosen !== 'string') return;
      setScanning(true);
      const scan = (await window.bluflow.request('dataset.scanSubfolders', {
        path: chosen,
      })) as DatasetSubfolderScan;
      const merged = mergeSubfolderCards(
        cards,
        scan,
        allocateId,
        state.platform === 'win32',
      );
      if (merged.added > 0) {
        commit(merged.cards);
      }
      setScanNote(formatSubfolderScanSummary(scan, merged.added, merged.duplicates));
    } catch (err) {
      error(err);
    } finally {
      setScanning(false);
    }
  };

  const removeCard = (index: number) => {
    if (cards.length <= 1) return;
    const removed = cards[index];
    if (removed) retainedTargets.current.delete(removed.id);
    commit(cards.filter((_, i) => i !== index));
  };

  return (
    <div className="dataset-cards">
      {cards.map((card, index) => {
        const useTarget = card.target_images !== null && card.target_images !== undefined;
        return (
          <div className="dataset-card" key={card.id} data-dataset-card={index + 1}>
            <div className="dataset-card-header">
              <span className="dataset-card-title">Dataset {index + 1}</span>
              <button
                type="button"
                className="dataset-card-remove"
                aria-label={`Remove dataset ${index + 1}`}
                title={
                  cards.length <= 1
                    ? 'At least one dataset is required'
                    : `Remove dataset ${index + 1}`
                }
                disabled={cards.length <= 1}
                onClick={() => removeCard(index)}
              >
                <CloseIcon />
              </button>
            </div>
            <div className="dataset-card-body">
              <div className="dataset-card-field">
                <span className="dataset-card-label">Dataset directory</span>
                <PathInput
                  label={`Dataset ${index + 1} directory`}
                  value={card.path}
                  kind="folder"
                  placeholder="Select image or latent folder…"
                  onChange={(v) => updateCard(index, { path: v || '' })}
                />
              </div>
              <div className="dataset-card-field">
                <span className="dataset-card-label">Image weighting</span>
                <div className="dataset-card-weight-row">
                  <select
                    aria-label={`Dataset ${index + 1} weighting mode`}
                    value={useTarget ? 'target' : 'repeats'}
                    onChange={(e) => toggleWeightMode(index, e.target.value === 'target')}
                  >
                    <option value="repeats">Repeats</option>
                    <option value="target">Target images</option>
                  </select>
                  {useTarget ? (
                    <ValueInput
                      key="target"
                      aria-label={`Dataset ${index + 1} target images`}
                      type="number"
                      min="0"
                      step="1"
                      placeholder="Images / epoch"
                      value={card.target_images}
                      parse={(text) => numeric(text, true) ?? ''}
                      onChange={(v) => updateTarget(index, v)}
                    />
                  ) : (
                    <ValueInput
                      key="repeats"
                      aria-label={`Dataset ${index + 1} repeats`}
                      type="number"
                      min="0"
                      step="any"
                      placeholder="1"
                      value={card.num_repeats}
                      parse={(text) => numeric(text) ?? ''}
                      onChange={(v) => updateCard(index, { num_repeats: v })}
                    />
                  )}
                </div>
              </div>
              <div className="dataset-card-field">
                <span className="dataset-card-label">Mask directory</span>
                <PathInput
                  label={`Dataset ${index + 1} mask directory`}
                  value={card.mask_path}
                  kind="folder"
                  placeholder="Optional loss masks folder"
                  onChange={(v) => updateCard(index, { mask_path: v || '' })}
                />
              </div>
              {showTexture && (
                <label className="check dataset-card-texture">
                  <input
                    type="checkbox"
                    aria-label={`Dataset ${index + 1} texture crops`}
                    checked={card.texture}
                    onChange={(e) => updateCard(index, { texture: e.target.checked })}
                  />
                  Allow texture crops
                </label>
              )}
            </div>
          </div>
        );
      })}
      <div className="dataset-add-actions">
        <button type="button" className="dataset-add-card" aria-label="Add dataset" onClick={addCard}>
          <PlusIcon />
          <span>Add dataset</span>
        </button>
        <button
          type="button"
          className="dataset-add-card"
          aria-label="Add subfolders from root folder"
          title="Pick a root folder and add every direct subfolder that contains training images (or cached latents). Empty and non-image folders are skipped."
          disabled={scanning}
          onClick={() => void addSubfolders()}
        >
          <FolderIcon />
          <span>{scanning ? 'Scanning…' : 'Add subfolders…'}</span>
        </button>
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
    </div>
  );
}
