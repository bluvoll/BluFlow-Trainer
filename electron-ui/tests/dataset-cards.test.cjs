const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

function loadTs(relPath) {
  const filename = path.resolve(__dirname, relPath);
  const compiled = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const compiledModule = new Module(filename, module);
  compiledModule.filename = filename;
  compiledModule.paths = Module._nodeModulePaths(path.dirname(filename));
  compiledModule._compile(compiled, filename);
  return compiledModule.exports;
}

const datasetHelper = loadTs('../src/datasetCards.ts');
const flowHelper = loadTs('../src/flowShift.ts');
const textEncoderHelper = loadTs('../src/textEncoderMode.ts');

const seq = () => {
  let id = 1;
  return () => id++;
};

test('single-folder config maps to one card and stays in canonical single-folder form on edit', () => {
  const flat = {
    'dataset.path': '/data/main',
    'dataset.num_repeats': 2,
    'dataset.target_images': null,
    'dataset.mask_path': '/data/masks',
    'dataset.subsets': [],
  };
  const cards = datasetHelper.cardsFromFlat(flat, seq());
  assert.equal(cards.length, 1);
  assert.deepEqual(cards[0], {
    id: 1,
    path: '/data/main',
    num_repeats: 2,
    target_images: null,
    mask_path: '/data/masks',
    texture: true,
  });

  const patch = datasetHelper.patchFromCards([
    { ...cards[0], path: '/data/updated', target_images: 120, mask_path: '' },
  ]);
  assert.deepEqual(patch, {
    'dataset.subsets': [],
    'dataset.path': '/data/updated',
    'dataset.num_repeats': 2,
    'dataset.target_images': 120,
    'dataset.mask_path': null,
  });
});

test('adding a second card promotes to dataset.subsets and removing back to one collapses to single-folder form', () => {
  const flat = {
    'dataset.path': '/data/a',
    'dataset.num_repeats': 1.5,
    'dataset.target_images': null,
    'dataset.mask_path': '/data/a_masks',
    'dataset.subsets': [],
  };
  const cards = datasetHelper.cardsFromFlat(flat, seq());
  const added = [
    ...cards,
    { id: 2, path: '/data/b', num_repeats: 1, target_images: 50, mask_path: '', texture: false },
  ];
  const multiPatch = datasetHelper.patchFromCards(added);
  assert.deepEqual(multiPatch, {
    'dataset.path': null,
    'dataset.mask_path': null,
    'dataset.num_repeats': 1,
    'dataset.target_images': null,
    'dataset.subsets': [
      { path: '/data/a', num_repeats: 1.5, texture: true, mask_path: '/data/a_masks' },
      { path: '/data/b', num_repeats: 1, texture: false, target_images: 50 },
    ],
  });

  const backToOne = datasetHelper.patchFromCards([added[0]]);
  assert.deepEqual(backToOne, {
    'dataset.subsets': [],
    'dataset.path': '/data/a',
    'dataset.num_repeats': 1.5,
    'dataset.target_images': null,
    'dataset.mask_path': '/data/a_masks',
  });
});

test('single card with texture=false stays in dataset.subsets so texture opt-out is preserved', () => {
  const patch = datasetHelper.patchFromCards([
    { id: 1, path: '/data/reg', num_repeats: 1, target_images: null, mask_path: '', texture: false },
  ]);
  assert.deepEqual(patch, {
    'dataset.path': null,
    'dataset.mask_path': null,
    'dataset.num_repeats': 1,
    'dataset.target_images': null,
    'dataset.subsets': [{ path: '/data/reg', num_repeats: 1, texture: false }],
  });
});

test('hasTextureCurriculum detects texture phases only', () => {
  assert.equal(datasetHelper.hasTextureCurriculum({ curriculum: [] }), false);
  assert.equal(
    datasetHelper.hasTextureCurriculum({ curriculum: [{ at: 0, mode: 'fullres' }] }),
    false,
  );
  assert.equal(
    datasetHelper.hasTextureCurriculum({
      curriculum: [
        { at: 0, mode: 'fullres' },
        { at: 0.5, mode: 'texture' },
      ],
    }),
    true,
  );
});

test('flow resolution shift helpers map all shift flags cleanly and detect invalid combinations', () => {
  assert.equal(
    flowHelper.resolutionShiftModeFromFlat({
      'flow.flux_shift': false,
      'flow.cabal_shift': false,
      'flow.res_shift': false,
    }),
    'none',
  );
  assert.equal(
    flowHelper.resolutionShiftModeFromFlat({
      'flow.flux_shift': true,
      'flow.cabal_shift': false,
      'flow.res_shift': false,
    }),
    'flux',
  );
  assert.equal(
    flowHelper.resolutionShiftModeFromFlat({
      'flow.flux_shift': false,
      'flow.cabal_shift': true,
      'flow.res_shift': false,
    }),
    'cabal',
  );
  assert.equal(
    flowHelper.resolutionShiftModeFromFlat({
      'flow.flux_shift': false,
      'flow.cabal_shift': false,
      'flow.res_shift': true,
    }),
    'res',
  );
  assert.equal(
    flowHelper.resolutionShiftModeFromFlat({
      'flow.flux_shift': true,
      'flow.cabal_shift': true,
      'flow.res_shift': false,
    }),
    'invalid',
  );

  assert.deepEqual(flowHelper.patchResolutionShift('none'), {
    'flow.flux_shift': false,
    'flow.cabal_shift': false,
    'flow.res_shift': false,
  });
  assert.deepEqual(flowHelper.patchResolutionShift('flux'), {
    'flow.flux_shift': true,
    'flow.cabal_shift': false,
    'flow.res_shift': false,
  });
  assert.deepEqual(flowHelper.patchResolutionShift('cabal'), {
    'flow.flux_shift': false,
    'flow.cabal_shift': true,
    'flow.res_shift': false,
  });
  assert.deepEqual(flowHelper.patchResolutionShift('res'), {
    'flow.flux_shift': false,
    'flow.cabal_shift': false,
    'flow.res_shift': true,
  });
});

test('text encoder mode helpers map live, offload, cached, and invalid states cleanly', () => {
  assert.equal(
    textEncoderHelper.textEncoderModeFromFlat({
      'train.cache_text_embeddings': false,
      'train.offload_text_encoder': false,
    }),
    'live_gpu',
  );
  assert.equal(
    textEncoderHelper.textEncoderModeFromFlat({
      'train.cache_text_embeddings': false,
      'train.offload_text_encoder': true,
    }),
    'live_offload',
  );
  assert.equal(
    textEncoderHelper.textEncoderModeFromFlat({
      'train.cache_text_embeddings': true,
      'train.offload_text_encoder': false,
    }),
    'cached',
  );
  assert.equal(
    textEncoderHelper.textEncoderModeFromFlat({
      'train.cache_text_embeddings': true,
      'train.offload_text_encoder': true,
    }),
    'invalid',
  );

  assert.deepEqual(textEncoderHelper.patchTextEncoderMode('live_gpu'), {
    'train.cache_text_embeddings': false,
    'train.offload_text_encoder': false,
  });
  assert.deepEqual(textEncoderHelper.patchTextEncoderMode('live_offload'), {
    'train.cache_text_embeddings': false,
    'train.offload_text_encoder': true,
  });
  assert.deepEqual(textEncoderHelper.patchTextEncoderMode('cached'), {
    'train.cache_text_embeddings': true,
    'train.offload_text_encoder': false,
  });

  const savedDraft = textEncoderHelper.captureCachedTextDraft({
    'train.caption_variations': 6,
    'train.caption_cache_path': 'custom/cache.sqlite',
  });
  assert.deepEqual(textEncoderHelper.patchTextEncoderMode('cached', savedDraft), {
    'train.cache_text_embeddings': true,
    'train.offload_text_encoder': false,
    'train.caption_variations': 6,
    'train.caption_cache_path': 'custom/cache.sqlite',
  });
});

test('mergeSubfolderCards replaces a single blank card, deduplicates, and formats scan summaries', () => {
  const id = seq();
  const blank = datasetHelper.cardsFromFlat({ 'dataset.path': null, 'dataset.subsets': [] }, id);
  const scan = {
    root: '/datasets/root',
    folders: [
      { path: '/datasets/root/alpha', name: 'alpha', images: 12, latents: 0 },
      { path: '/datasets/root/beta', name: 'beta', images: 8, latents: 0 },
    ],
    skipped: [{ name: 'empty', reason: 'no_images' }],
    root_images: 0,
    root_latents: 0,
    truncated: false,
    total_matching: 2,
    max_folders: 200,
  };

  const first = datasetHelper.mergeSubfolderCards(blank, scan, id);
  assert.equal(first.added, 2);
  assert.equal(first.duplicates, 0);
  assert.deepEqual(
    first.cards.map((c) => c.path),
    ['/datasets/root/alpha', '/datasets/root/beta'],
  );
  const msg1 = datasetHelper.formatSubfolderScanSummary(scan, first.added, first.duplicates);
  assert.match(msg1, /Added 2 dataset folders from root/);
  assert.match(msg1, /skipped 1 without images \(empty\)/);

  const second = datasetHelper.mergeSubfolderCards(first.cards, scan, id);
  assert.equal(second.added, 0);
  assert.equal(second.duplicates, 2);
  const msg2 = datasetHelper.formatSubfolderScanSummary(scan, second.added, second.duplicates);
  assert.match(msg2, /All 2 valid subfolders from root are already listed/);
});

test('mergeSimpleSubfolders deduplicates case-insensitively on Windows and drops blank rows', () => {
  const existing = [{ path: 'D:\\Sets\\Alpha\\', num_repeats: 2 }];
  const scan = {
    root: 'D:\\Sets',
    folders: [
      { path: 'D:\\sets\\alpha', name: 'alpha', images: 5, latents: 0 },
      { path: 'D:\\Sets\\Beta', name: 'Beta', images: 9, latents: 0 },
    ],
    skipped: [],
    root_images: 0,
    root_latents: 0,
    truncated: false,
    total_matching: 2,
    max_folders: 200,
  };
  const merged = datasetHelper.mergeSimpleSubfolders(existing, scan, true);
  assert.equal(merged.added, 1);
  assert.equal(merged.duplicates, 1);
  assert.deepEqual(merged.datasets, [
    { path: 'D:\\Sets\\Alpha\\', num_repeats: 2 },
    { path: 'D:\\Sets\\Beta', num_repeats: 1 },
  ]);
});
