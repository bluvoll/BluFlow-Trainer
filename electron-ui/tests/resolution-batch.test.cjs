const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

function loadModule() {
  const filename = path.resolve(__dirname, '../src/resolutionBatch.ts');
  const compiled = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const compiledModule = new Module(filename, module);
  compiledModule.filename = filename;
  compiledModule.paths = Module._nodeModulePaths(path.dirname(filename));
  compiledModule._compile(compiled, filename);
  return compiledModule.exports;
}

const helper = loadModule();
const seq = () => {
  let id = 1;
  return () => id++;
};

test('single-tier config maps to one row and edits stay scalar without dirtying stages', () => {
  const flat = {
    'dataset.resolution': 1024,
    'dataset.resolutions': null,
    'train.batch_size': 4,
    'resolution_schedule.enabled': false,
    'resolution_schedule.unit': 'steps',
    'resolution_schedule.stages': [],
  };
  const rows = helper.rowsFromFlat(flat, seq());
  assert.equal(rows.length, 1);
  assert.deepEqual(rows[0], {
    id: 1,
    resolution: 1024,
    batch: 4,
    share: null,
    epochs: null,
    lr_mul: null,
  });

  const patch = helper.patchFromRows([{ ...rows[0], resolution: 768, batch: 8 }], flat);
  assert.deepEqual(patch, {
    'dataset.resolution': 768,
    'dataset.resolutions': null,
    'train.batch_size': 8,
  });
  assert.equal('resolution_schedule.stages' in patch, false);
});

test('multi-tier unstaged config collapses uniform batches to scalar int and expands differing batches to a map', () => {
  const flat = {
    'dataset.resolution': 1024,
    'dataset.resolutions': null,
    'train.batch_size': 4,
    'resolution_schedule.enabled': false,
    'resolution_schedule.unit': 'steps',
    'resolution_schedule.stages': [],
  };
  const uniformRows = [
    { id: 1, resolution: 512, batch: 4, share: null, epochs: null, lr_mul: null },
    { id: 2, resolution: 1024, batch: 4, share: null, epochs: null, lr_mul: null },
  ];
  assert.deepEqual(helper.patchFromRows(uniformRows, flat), {
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 1024],
    'train.batch_size': 4,
  });

  const mixedRows = [
    { id: 1, resolution: 512, batch: 16, share: null, epochs: null, lr_mul: null },
    { id: 2, resolution: 1024, batch: 8, share: null, epochs: null, lr_mul: null },
  ];
  assert.deepEqual(helper.patchFromRows(mixedRows, flat), {
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 1024],
    'train.batch_size': { 512: 16, 1024: 8 },
  });
});

test('staged mode propagates resolution, batch, share/epochs, and lr_mul atomically', () => {
  const flat = {
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 768, 1024],
    'train.batch_size': { 512: 9, 768: 5, 1024: 3 },
    'resolution_schedule.enabled': true,
    'resolution_schedule.unit': 'epochs',
    'resolution_schedule.stages': [
      { resolution: 512, share: 0.2, lr_mul: 0.7 },
      { resolution: 768, share: 0.2, lr_mul: 0.9 },
      { resolution: 1024, share: 0.6, lr_mul: 1.0 },
    ],
  };
  const rows = helper.rowsFromFlat(flat, seq());
  assert.deepEqual(
    rows.map(({ resolution, batch, share, lr_mul }) => ({ resolution, batch, share, lr_mul })),
    [
      { resolution: 512, batch: 9, share: 0.2, lr_mul: 0.7 },
      { resolution: 768, batch: 5, share: 0.2, lr_mul: 0.9 },
      { resolution: 1024, batch: 3, share: 0.6, lr_mul: 1.0 },
    ],
  );

  // Rename tier 768 -> 640 and update its batch to 6; all 3 places stay aligned.
  const updated = rows.map((row, i) => (i === 1 ? { ...row, resolution: 640, batch: 6 } : row));
  assert.deepEqual(helper.patchFromRows(updated, flat), {
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 640, 1024],
    'train.batch_size': { 512: 9, 640: 6, 1024: 3 },
    'resolution_schedule.stages': [
      { resolution: 512, share: 0.2, lr_mul: 0.7 },
      { resolution: 640, share: 0.2, lr_mul: 0.9 },
      { resolution: 1024, share: 0.6, lr_mul: 1.0 },
    ],
  });

  // Single staged row still emits a per-tier batch dict (required by ResolutionSchedule.validate).
  assert.deepEqual(helper.patchFromRows([updated[2]], flat), {
    'dataset.resolution': 1024,
    'dataset.resolutions': null,
    'train.batch_size': { 1024: 3 },
    'resolution_schedule.stages': [{ resolution: 1024, share: 0.6, lr_mul: 1.0 }],
  });
});

test('explicit stage_epochs unit writes epochs without share keys', () => {
  const flat = {
    'dataset.resolutions': [512, 1024],
    'train.batch_size': { 512: 8, 1024: 4 },
    'resolution_schedule.enabled': true,
    'resolution_schedule.unit': 'stage_epochs',
    'resolution_schedule.stages': [
      { resolution: 512, epochs: 0.5, lr_mul: 0.8 },
      { resolution: 1024, epochs: 1.5, lr_mul: 1.0 },
    ],
  };
  const rows = helper.rowsFromFlat(flat, seq());
  const patch = helper.patchFromRows(rows, flat);
  assert.deepEqual(patch['resolution_schedule.stages'], [
    { resolution: 512, epochs: 0.5, lr_mul: 0.8 },
    { resolution: 1024, epochs: 1.5, lr_mul: 1.0 },
  ]);
  assert.ok(patch['resolution_schedule.stages'].every((s) => !('share' in s)));
});

test('token-budget packing updates resolutions without leaving a stale batch map', () => {
  const flat = {
    'dataset.resolutions': [512, 1024],
    'train.batch_size': { 512: 4, 1024: 2 },
    'train.pack_resolutions': true,
    'train.pack_mode': 'tokens',
    'resolution_schedule.enabled': false,
    'resolution_schedule.stages': [],
  };
  const rows = [
    { id: 1, resolution: 512, batch: 4, share: null, epochs: null, lr_mul: null },
    { id: 2, resolution: 1024, batch: 2, share: null, epochs: null, lr_mul: null },
    { id: 3, resolution: 1280, batch: 2, share: null, epochs: null, lr_mul: null },
  ];
  assert.deepEqual(helper.patchFromRows(rows, flat), {
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 1024, 1280],
    'train.batch_size': 4,
  });
});

test('detectMismatch, duplicate detection, nextResolutionTier, and canonical externalSignature', () => {
  assert.equal(
    helper.detectMismatch({
      'dataset.resolutions': [512, 768, 1024],
      'train.batch_size': { 512: 8, 768: 4 },
      'resolution_schedule.enabled': false,
    }),
    'Batch size tiers do not match dataset resolutions.',
  );
  assert.equal(
    helper.detectMismatch({
      'dataset.resolutions': [512, 1024],
      'train.batch_size': { 512: 8, 1024: 4 },
      'resolution_schedule.enabled': true,
      'resolution_schedule.stages': [
        { resolution: 512, share: 0.5, lr_mul: 1.0 },
        { resolution: 768, share: 0.5, lr_mul: 1.0 },
      ],
    }),
    'Stage resolutions do not match dataset resolutions.',
  );
  assert.equal(
    helper.detectMismatch({
      'dataset.resolutions': [512, 1024],
      'train.batch_size': { 512: 8, 1024: 4 },
      'resolution_schedule.enabled': true,
      'resolution_schedule.stages': [
        { resolution: 512, share: 0.5, lr_mul: 1.0 },
        { resolution: 1024, share: 0.5, lr_mul: 1.0 },
      ],
    }),
    null,
  );

  assert.deepEqual(
    helper.findDuplicateResolutions([
      { id: 1, resolution: 512, batch: 4, share: null, epochs: null, lr_mul: null },
      { id: 2, resolution: 512, batch: 8, share: null, epochs: null, lr_mul: null },
      { id: 3, resolution: 1024, batch: 2, share: null, epochs: null, lr_mul: null },
    ]),
    [512],
  );

  assert.equal(
    helper.nextResolutionTier([
      { id: 1, resolution: 512, batch: 4, share: null, epochs: null, lr_mul: null },
      { id: 2, resolution: 768, batch: 4, share: null, epochs: null, lr_mul: null },
      { id: 3, resolution: 1024, batch: 4, share: null, epochs: null, lr_mul: null },
    ]),
    1280,
  );
  assert.equal(
    helper.nextResolutionTier(
      [{ id: 1, resolution: 1024, batch: 4, share: null, epochs: null, lr_mul: null }],
      1024,
    ),
    512,
  );

  const a = helper.externalSignature({
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 1024],
    'train.batch_size': { 1024: 2, 512: 8 },
    'resolution_schedule.stages': [],
    'resolution_schedule.enabled': false,
    'resolution_schedule.unit': 'steps',
  });
  const b = helper.externalSignature({
    'dataset.resolution': 512,
    'dataset.resolutions': [512, 1024],
    'train.batch_size': { 512: 8, 1024: 2 },
    'resolution_schedule.stages': [],
    'resolution_schedule.enabled': false,
    'resolution_schedule.unit': 'steps',
  });
  assert.equal(a, b);
});
