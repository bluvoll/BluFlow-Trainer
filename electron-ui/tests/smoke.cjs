const { _electron: electron } = require('playwright');
const { verifyStartup } = require('./startup.cjs');
const { spawnSync } = require('node:child_process');
const { setTimeout: delay } = require('node:timers/promises');
const fs = require('node:fs'),
  path = require('node:path'),
  assert = require('node:assert/strict');
const root = path.resolve(__dirname, '../..');
const artifacts = path.join(root, '.artifacts/electron-smoke');
fs.mkdirSync(artifacts, { recursive: true });
const profile = fs.mkdtempSync(path.join(artifacts, 'profile-'));
const configs = path.join(profile, 'configs');
async function waitForFile(file) {
  const deadline = Date.now() + 5000;
  while (!fs.existsSync(file) && Date.now() < deadline) await delay(50);
  assert.ok(fs.existsSync(file), `Expected saved file: ${file}`);
}
fs.mkdirSync(configs);
fs.writeFileSync(
  path.join(configs, 'smoke.toml'),
  `[train]\nmodel_family="moss_image"\nmodel_path="unused-model"\nrun_name="electron-smoke"\noutput_dir="${profile.replaceAll('\\', '/')}/output"\n[dataset]\npath="${profile.replaceAll('\\', '/')}/images"\n[adapter]\nkind="lora"\n`,
);
fs.mkdirSync(path.join(profile, 'images'));
fs.writeFileSync(
  path.join(configs, 'block-lr.toml'),
  `[train]\nmodel_family="moss_image"\nmodel_path="unused-model"\nrun_name="block-lr"\n` +
    `[dataset]\npath="${profile.replaceAll('\\', '/')}/images"\n[adapter]\nkind="lora"\n` +
    '[block_lr]\nranges=[]\n',
);
const curriculumRecipe =
  `[train]\nmodel_family="moss_image"\nmodel_path="unused-model"\nrun_name="curriculum-test"\n` +
  `[dataset]\npath="${profile.replaceAll('\\', '/')}/images"\nsource="encode"\n[adapter]\nkind="lora"\n`;
fs.writeFileSync(path.join(configs, 'curriculum-empty.toml'), curriculumRecipe);
fs.writeFileSync(
  path.join(configs, 'curriculum-phases.toml'),
  curriculumRecipe +
    '[[curriculum]]\nat=0.0\nt_range=[0.0,1.0]\nmode="fullres"\nlr_mul=1.0\n' +
    '[[curriculum]]\nat=0.5\nt_range=[0.0,0.2]\nmode="texture"\nlr_mul=0.4\n',
);
const python =
  process.env.BLUFLOW_PYTHON ||
  path.join(root, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const fixture = spawnSync(
  python,
  [
    '-c',
    `
import sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from trainer.gui import bridge
from trainer.training.config import load_config
from trainer.modeling.checkpoint_metadata import encode_settings
folder=Path(sys.argv[1])
config=folder/'utility-recipe.toml'
bridge.write_toml(config,bridge.defaults()|{'dataset.path':str(folder/'images'),'train.model_family':'moss_image','adapter.kind':'lora'})
tensors={}
for p in ('q','k','v'):
    prefix='diffusion_model.layers.0.proj.'+p
    tensors[prefix+'.lora_down.weight']=torch.arange(8,dtype=torch.float32).reshape(2,4)
    tensors[prefix+'.lora_up.weight']=torch.arange(8,dtype=torch.float32).reshape(4,2)
    tensors[prefix+'.alpha']=torch.tensor(1.)
save_file(tensors,folder/'utility-adapter.safetensors',metadata={'training_config':encode_settings(load_config(config))})
`,
    profile,
  ],
  { cwd: root, encoding: 'utf8', windowsHide: true },
);
assert.equal(fixture.status, 0, fixture.stderr);
let app;
const electronEnv = { ...process.env };
delete electronEnv.ELECTRON_RUN_AS_NODE;
(async () => {
  await verifyStartup();
  app = await electron.launch({
    args: [
      path.join(root, 'electron-ui'),
      '--test',
      '--no-update-check',
      '--no-dependency-check',
      ...(process.platform === 'linux' && process.env.CI ? ['--no-sandbox'] : []),
    ],
    cwd: root,
    env: {
      ...electronEnv,
      BLUFLOW_PYTHON:
        process.env.BLUFLOW_PYTHON ||
        path.join(root, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'),
      BLUFLOW_TEST_PROFILE: profile,
      BLUFLOW_TEST_PREFS: path.join(profile, 'gui.json'),
      BLUFLOW_TEST_CONFIG_DIR: configs,
    },
    timeout: 60000,
  });
  const page = await app.firstWindow();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.getByTestId('app').waitFor({ timeout: 60000 });
  // Dock widths scale with the initial window, which depends on the host display.
  // Reset at a known viewport so later column-count assertions test identical
  // panel proportions on Windows CI, Xvfb, and a developer's desktop.
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.getByText('Panels', { exact: true }).click();
  await page.getByRole('button', { name: 'Reset workspace layout', exact: true }).click();
  // Keep stage/batch expectations independent of the host's detected GPU count.
  // This selects a fixture setting only; the smoke test never starts GPU work.
  await page.evaluate(async () => {
    const state = await window.bluflow.request('state');
    await window.bluflow.request('gpus.set', { selected: [state.gpus[0].index] });
  });
  const chooseConfig = async (filename) => {
    await page.getByRole('button', { name: 'Configuration preset', exact: true }).click();
    await page
      .getByRole('searchbox', { name: 'Find configuration' })
      .fill(filename.replace(/\.toml$/, ''));
    await page
      .getByRole('dialog', { name: 'Choose configuration' })
      .locator('button')
      .filter({ hasText: filename.replace(/\.toml$/, '') })
      .click();
  };
  await page.getByRole('button', { name: 'Configuration preset', exact: true }).click();
  await page.getByRole('searchbox', { name: 'Find configuration' }).fill('no-such-config');
  await page.getByText('No matching configurations', { exact: true }).waitFor();
  await page.getByRole('searchbox', { name: 'Find configuration' }).press('Escape');
  await chooseConfig('smoke.toml');
  await page.locator('[data-field="train.run_name"] input').waitFor();
  await page.screenshot({ path: path.join(artifacts, 'workspace.png') });
  const fields = await page.evaluate(async () =>
    Object.keys((await window.bluflow.request('bootstrap')).fields),
  );
  const qkvSelect = page.locator('[data-field="train.moss_qkv_format"] select');
  assert.equal(
    await qkvSelect.inputValue(),
    '0',
    'Keyword-based choice values preserve the auto default',
  );
  await qkvSelect.selectOption({ label: 'separated' });
  await page.waitForFunction(
    async () =>
      (await window.bluflow.request('state')).flat['train.moss_qkv_format'] === 'separated',
  );
  await qkvSelect.selectOption('0');
  assert.ok(
    await page.evaluate(async () =>
      Array.isArray(
        (await window.bluflow.request('bootstrap')).state.flat['dataset.caption.protected_tags'],
      ),
    ),
  );
  await page.locator('[data-field="train.run_name"] input').fill('electron-smoke-edited');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await page.waitForFunction(
    async () =>
      !!(await window.bluflow.request('state')).path?.endsWith('electron-smoke-edited.toml'),
  );
  assert.ok(
    fs.existsSync(path.join(configs, 'smoke.toml')),
    'Renaming must preserve the original config',
  );
  await waitForFile(path.join(configs, 'electron-smoke-edited.toml'));
  await page.getByRole('button', { name: 'Save & add to queue', exact: true }).click();
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).queue.length === 1,
  );
  await page.getByRole('button', { name: /Dataset.*sections/ }).click();
  await page.locator('[data-field="dataset.subsets"]').waitFor();
  const curriculum = page.locator('[data-field="curriculum"]');
  const curriculumToggle = curriculum.getByRole('checkbox', { name: 'Enable curriculum' });
  const openFixture = async (filename) => {
    const target = path.join(configs, filename);
    await chooseConfig(filename);
    await page.waitForFunction(
      async (target) => (await window.bluflow.request('state')).path === target,
      target,
    );
  };
  await openFixture('curriculum-phases.toml');
  await page.getByRole('checkbox', { name: 'Dataset 1 texture crops', exact: true }).waitFor();
  await curriculumToggle.uncheck();
  await page.waitForFunction(
    async () => !(await window.bluflow.request('state')).flat.curriculum.length,
  );
  // Navigation may unmount the table, but must retain the current file's draft.
  await page.getByRole('button', { name: /^Training.*sections/ }).click();
  await page.getByRole('button', { name: /Dataset.*sections/ }).click();
  assert.equal(await curriculum.locator('tbody tr').count(), 2);
  await curriculumToggle.check();
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat.curriculum?.[1]?.lr_mul === 0.4,
  );
  await curriculumToggle.uncheck();
  await openFixture('curriculum-empty.toml');
  assert.equal(
    await curriculum.locator('tbody tr').count(),
    0,
    'Opening another file discards the previous curriculum draft',
  );
  await curriculumToggle.check();
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat.curriculum?.length === 1,
  );
  await curriculum.getByRole('button', { name: 'Add phase', exact: true }).click();
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat.curriculum?.length === 2,
  );
  await curriculumToggle.uncheck();
  await page.getByRole('button', { name: 'Reload', exact: true }).click();
  await page.waitForFunction(
    () => document.querySelectorAll('[data-field="curriculum"] tbody tr').length === 0,
  );
  await curriculumToggle.check();
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat.curriculum?.length === 1,
  );
  assert.equal(
    await curriculum.locator('tbody tr').count(),
    1,
    'Reloading the same path also discards unsaved curriculum drafts',
  );
  await openFixture('curriculum-phases.toml');
  assert.equal(
    await curriculum.locator('tbody tr').count(),
    2,
    'Reopening restores the saved schedule',
  );
  await openFixture('electron-smoke-edited.toml');
  assert.equal(await curriculum.locator('tbody tr').count(), 0);
  assert.equal(
    await page.getByRole('checkbox', { name: 'Dataset 1 texture crops', exact: true }).count(),
    0,
    'Texture crops toggle hides when no texture curriculum phase is active',
  );
  assert.equal(
    await page.locator('[data-field="dataset.mask_path"]').count(),
    0,
    'Duplicate mask directory field is removed from Loss Masks',
  );
  const captionMode = page.getByLabel('Caption mode', { exact: true });
  assert.deepEqual(await captionMode.locator('option').allTextContents(), [
    'tags', 'nl', 'Mixed (tags + NL)', 'Tags + JSON captions', 'Tags + JSON captions + bounding boxes',
  ]);
  const weight = (name) => page.getByLabel('Mixed weights ' + name, { exact: true });
  await captionMode.selectOption({ label: 'Mixed (tags + NL)' });
  await weight('nl').waitFor();
  assert.equal(await weight('moss_long').count(), 0);
  await captionMode.selectOption({ label: 'Tags + JSON captions' });
  await weight('moss_long').waitFor();
  assert.equal(await weight('nl').count(), 0);
  assert.equal(await weight('Boxes + medium').count(), 0);
  await captionMode.selectOption({ label: 'Tags + JSON captions + bounding boxes' });
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['dataset.caption.mixed_weights'].layout === 20,
  );
  await weight('Boxes + long').fill('9.5');
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['dataset.caption.mixed_weights'].layout_long === 9.5,
  );
  const datasetSourceCard = page.locator('.settings-group').filter({
    has: page.locator('.group-heading', { hasText: 'Dataset Source' }),
  });
  await datasetSourceCard.waitFor();
  assert.equal(await datasetSourceCard.locator('[data-dataset-card]').count(), 1);
  assert.ok(
    await datasetSourceCard
      .getByRole('button', { name: 'Remove dataset 1', exact: true })
      .isDisabled(),
  );
  const weightMode1 = datasetSourceCard.getByLabel('Dataset 1 weighting mode', { exact: true });
  await datasetSourceCard.getByLabel('Dataset 1 repeats', { exact: true }).fill('1.56');
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['dataset.num_repeats'] === 1.56,
  );
  await weightMode1.selectOption('target');
  await datasetSourceCard.getByLabel('Dataset 1 target images', { exact: true }).fill('156');
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['dataset.target_images'] === 156,
  );
  assert.equal(await datasetSourceCard.getByLabel('Dataset 1 repeats', { exact: true }).count(), 0);
  await datasetSourceCard.screenshot({ path: path.join(artifacts, 'dataset-cards-single.png') });
  await weightMode1.selectOption('repeats');
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['dataset.target_images'] == null,
  );
  assert.equal(
    await datasetSourceCard.getByLabel('Dataset 1 repeats', { exact: true }).inputValue(),
    '1.56',
  );
  await datasetSourceCard.getByRole('button', { name: 'Add dataset', exact: true }).click();
  await datasetSourceCard.locator('[data-dataset-card="2"]').waitFor();
  await datasetSourceCard
    .getByLabel('Dataset 2 directory', { exact: true })
    .fill('日本語/dataset');
  await page.waitForFunction(
    async () =>
      (await window.bluflow.request('state')).flat['dataset.subsets']?.[1]?.path ===
      '日本語/dataset',
  );
  await datasetSourceCard.getByLabel('Dataset 2 repeats', { exact: true }).fill('2.5');
  await page.waitForFunction(
    async () =>
      (await window.bluflow.request('state')).flat['dataset.subsets']?.[1]?.num_repeats === 2.5,
  );
  const weightMode2 = datasetSourceCard.getByLabel('Dataset 2 weighting mode', { exact: true });
  await weightMode2.selectOption('target');
  await datasetSourceCard.getByLabel('Dataset 2 target images', { exact: true }).fill('75');
  await page.waitForFunction(
    async () =>
      (await window.bluflow.request('state')).flat['dataset.subsets']?.[1]?.target_images === 75,
  );
  await weightMode2.selectOption('repeats');
  await page.waitForFunction(
    async () =>
      (await window.bluflow.request('state')).flat['dataset.subsets']?.[1]?.target_images == null,
  );
  assert.equal(
    await datasetSourceCard.getByLabel('Dataset 2 repeats', { exact: true }).inputValue(),
    '2.5',
  );
  await datasetSourceCard
    .getByLabel('Dataset 2 mask directory', { exact: true })
    .fill(path.join(profile, 'masks'));
  await page.waitForFunction(
    () => document.querySelector('[data-field="dataset.use_masks"]')?.disabled === false,
  );
  await datasetSourceCard.screenshot({ path: path.join(artifacts, 'dataset-cards-multi.png') });
  await datasetSourceCard.getByRole('button', { name: 'Remove dataset 2', exact: true }).click();
  await page.waitForFunction(async () => {
    const { flat, validation } = await window.bluflow.request('state');
    return (
      (!flat['dataset.subsets'] || flat['dataset.subsets'].length === 0) &&
      flat['dataset.num_repeats'] === 1.56 &&
      validation.enabled['dataset.use_masks'] === false
    );
  });
  await page.locator('[data-field="dataset.source"] select').selectOption({ label: 'latents' });
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['dataset.source'] === 'latents',
  );
  await page.getByRole('button', { name: /^Training.*sections/ }).click();
  await page.getByRole('button', { name: 'Expand all', exact: true }).click();
  const resBatchCard = page.locator('.settings-group').filter({
    has: page.locator('.group-heading', { hasText: 'Resolutions and Batching' }),
  });
  await resBatchCard.waitFor();
  assert.equal(await page.locator('.group-heading', { hasText: /^Batching$/ }).count(), 0);
  assert.equal(
    await page.locator('.group-heading', { hasText: /^Staged Resolutions$/ }).count(),
    0,
  );
  assert.equal(await resBatchCard.getByLabel('Row 1 Resolution', { exact: true }).inputValue(), '1024');
  assert.equal(await resBatchCard.getByLabel('Row 1 Batch', { exact: true }).inputValue(), '1');
  assert.ok(await resBatchCard.getByLabel('Row 1 Share %', { exact: true }).isDisabled());
  assert.ok(await resBatchCard.getByLabel('Row 1 LR %', { exact: true }).isDisabled());
  await resBatchCard.getByLabel('Row 1 Batch', { exact: true }).fill('2');
  await resBatchCard.getByLabel('Gradient accumulation', { exact: true }).fill('3');
  await resBatchCard.getByText('1024px · effective batch 6', { exact: true }).waitFor();
  await resBatchCard.screenshot({ path: path.join(artifacts, 'resolutions-single.png') });
  await resBatchCard.getByLabel('Row 1 Batch', { exact: true }).fill('1');
  await resBatchCard.getByLabel('Gradient accumulation', { exact: true }).fill('1');
  await page.waitForFunction(async () => {
    const { flat } = await window.bluflow.request('state');
    return flat['train.batch_size'] === 1 && flat['train.gradient_accumulation_steps'] === 1;
  });
  const seedInput = page.locator('[data-field="train.seed"] input');
  const randomSeedButton = page.getByRole('button', {
    name: 'Random seed each start (-1)',
    exact: true,
  });
  await randomSeedButton.click();
  await page.waitForFunction(async () => {
    const { flat, validation } = await window.bluflow.request('state');
    return flat['train.seed'] === -1 && validation.valid;
  });
  assert.equal(await seedInput.inputValue(), '-1');
  assert.equal(await randomSeedButton.getAttribute('aria-pressed'), 'true');
  await randomSeedButton.click();
  await page.waitForFunction(async () => {
    const { flat, validation } = await window.bluflow.request('state');
    return Number.isInteger(flat['train.seed']) && flat['train.seed'] >= 0 && validation.valid;
  });
  assert.equal(await randomSeedButton.getAttribute('aria-pressed'), 'false');
  await seedInput.fill('42');
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['train.seed'] === 42,
  );
  await page.getByRole('checkbox', { name: 'Staged resolutions', exact: true }).check();
  await page.getByLabel('Stage duration', { exact: true }).selectOption({ label: 'Epochs' });
  await page.getByLabel('Epochs', { exact: true }).fill('50');
  await page.getByLabel('Save every N epochs', { exact: true }).fill('2');
  await page.waitForFunction(async () => {
    const state = await window.bluflow.request('state');
    return JSON.stringify(state.validation.stages?.map((s) => s.epochs)) === '[10,10,30]';
  });
  assert.equal(await page.locator('[data-field="train.max_steps"]').count(), 0);
  await page.getByText('1024px · 30 epochs · effective batch 1', { exact: true }).waitFor();
  // Editing resolution and batch in the unified table syncs dataset.resolutions, train.batch_size, and stages.
  await resBatchCard.getByLabel('Row 1 Batch', { exact: true }).fill('4');
  await resBatchCard.getByLabel('Row 2 Resolution', { exact: true }).fill('640');
  await resBatchCard.getByLabel('Row 2 Batch', { exact: true }).fill('2');
  await resBatchCard.getByLabel('Gradient accumulation', { exact: true }).fill('2');
  await page.waitForFunction(async () => {
    const { flat, validation } = await window.bluflow.request('state');
    return (
      validation.valid &&
      JSON.stringify(flat['dataset.resolutions']) === '[512,640,1024]' &&
      flat['train.batch_size']?.[640] === 2 &&
      flat['train.batch_size']?.[512] === 4 &&
      flat['resolution_schedule.stages']?.[1]?.resolution === 640
    );
  });
  await resBatchCard.getByText('512px · 10 epochs · effective batch 8', { exact: true }).waitFor();
  await resBatchCard.getByText('640px · 10 epochs · effective batch 4', { exact: true }).waitFor();
  await resBatchCard.getByText('1024px · 30 epochs · effective batch 2', { exact: true }).waitFor();
  await resBatchCard.getByLabel('Row 2 Resolution', { exact: true }).fill('768');
  await resBatchCard.getByLabel('Row 1 Batch', { exact: true }).fill('1');
  await resBatchCard.getByLabel('Row 2 Batch', { exact: true }).fill('1');
  await resBatchCard.getByLabel('Gradient accumulation', { exact: true }).fill('1');
  await page.waitForFunction(async () => {
    const { flat, validation } = await window.bluflow.request('state');
    return (
      validation.valid &&
      JSON.stringify(flat['dataset.resolutions']) === '[512,768,1024]' &&
      flat['train.gradient_accumulation_steps'] === 1
    );
  });
  await resBatchCard.getByText('768px · 10 epochs · effective batch 1', { exact: true }).waitFor();
  const stageLR = page.getByLabel('Row 3 LR %', { exact: true });
  assert.equal(await stageLR.getAttribute('max'), '300');
  await stageLR.fill('301');
  await page.waitForFunction(async () => {
    const { validation } = await window.bluflow.request('state');
    return !validation.valid && validation.error.includes('at most 3.0');
  });
  await stageLR.fill('300');
  await page.waitForFunction(async () => {
    const state = await window.bluflow.request('state');
    return state.validation.valid && state.flat['resolution_schedule.stages'][2].lr_mul === 3;
  });
  await stageLR.fill('150');
  await page.waitForFunction(async () => {
    const state = await window.bluflow.request('state');
    return state.validation.valid && state.flat['resolution_schedule.stages'][2].lr_mul === 1.5;
  });
  await resBatchCard.getByText('1024px · 30 epochs · effective batch 1', { exact: true }).waitFor();
  await resBatchCard.screenshot({ path: path.join(artifacts, 'resolutions-staged.png') });
  await page.screenshot({ path: path.join(artifacts, 'staged-epochs.png') });
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await page.waitForFunction(async () => !(await window.bluflow.request('state')).busy);
  const epochRecipe = fs.readFileSync(path.join(configs, 'electron-smoke-edited.toml'), 'utf8');
  assert.match(epochRecipe, /unit = "epochs"/);
  assert.match(epochRecipe, /epochs = 50/);
  assert.match(epochRecipe, /lr_mul = 1\.5\b/);
  assert.match(epochRecipe, /num_repeats = 1\.56/);
  assert.doesNotMatch(epochRecipe, /max_steps/);
  const stageValidation = await page.evaluate(
    async () => (await window.bluflow.request('state')).validation,
  );
  assert.equal(stageValidation.valid, true, stageValidation.error + '\n' + epochRecipe);
  await page
    .getByLabel('Stage duration', { exact: true })
    .selectOption({ label: 'Epochs per stage' });
  await page.getByLabel('Row 1 Epochs', { exact: true }).fill('0.5');
  await page.waitForFunction(async () => {
    const state = await window.bluflow.request('state');
    return (
      state.validation.valid &&
      state.flat['resolution_schedule.stages'][0].epochs === 0.5 &&
      state.flat['resolution_schedule.stages'].every((s) => !('share' in s))
    );
  });
  assert.equal(await page.locator('[data-field="train.epochs"]').count(), 0);
  assert.equal(await page.locator('[data-field="train.max_steps"]').count(), 0);
  await page.getByRole('button', { name: 'Calculate dataset exposure', exact: true }).waitFor();
  // Verify REX/ReREX merged into Learning Rate Schedule with dynamic reveal + LR schedule graph.
  await page.getByRole('button', { name: /^Optimizer.*sections/ }).click();
  assert.equal(
    await page.locator('.group-heading', { hasText: /^REX \/ ReREX$/ }).count(),
    0,
    'REX / ReREX separate card is retired',
  );
  const lrScheduleCard = page.locator('.settings-group').filter({
    has: page.locator('.group-heading', { hasText: 'Learning Rate Schedule' }),
  });
  await lrScheduleCard.waitFor();
  assert.equal(await lrScheduleCard.locator('[data-field="schedule.min_lr_ratio"]').count(), 0);
  assert.equal(await lrScheduleCard.locator('[data-field="schedule.d"]').count(), 0);
  assert.equal(await lrScheduleCard.locator('[data-field="schedule.global_d"]').count(), 0);
  await lrScheduleCard.locator('[data-field="schedule.kind"] select').selectOption({ label: 'rerex' });
  await lrScheduleCard.locator('[data-field="schedule.global_d"]').waitFor();
  await lrScheduleCard.locator('[data-field="schedule.num_segments"]').waitFor();
  assert.equal(await lrScheduleCard.locator('[data-field="schedule.d"]').count(), 0);
  await lrScheduleCard.locator('[data-field="schedule.kind"] select').selectOption({ label: 'rex' });
  await lrScheduleCard.locator('[data-field="schedule.d"]').waitFor();
  assert.equal(await lrScheduleCard.locator('[data-field="schedule.global_d"]').count(), 0);
  await lrScheduleCard.locator('[data-field="schedule.warmup_steps"] input').fill('20');
  const restartLR = lrScheduleCard.getByRole('checkbox', {
    name: 'Restart LR schedule at each resolution',
    exact: true,
  });
  await restartLR.check();
  await page.waitForFunction(
    () =>
      document.querySelector('[data-field="schedule.min_lr_ratio"]')?.disabled === false &&
      document.querySelector('.lr-schedule-summary')?.textContent?.includes('warmup') &&
      document.querySelector('[data-testid="lr-schedule-preview"] canvas')?.dataset.rendered ===
        'true',
  );
  const lrPlot = lrScheduleCard.getByRole('slider', {
    name: 'Inspect learning rate schedule',
    exact: true,
  });
  await lrPlot.waitFor();
  const initialReadout = await lrPlot.getAttribute('aria-valuetext');
  assert.match(initialReadout, /Epoch 0\/2\.5 · 512px/);
  await lrPlot.focus();
  await lrPlot.press('End');
  await page.waitForFunction(() =>
    document
      .querySelector('[data-testid="lr-schedule-preview"] canvas')
      ?.getAttribute('aria-valuetext')
      ?.includes('Epoch 2.5/2.5 · 1024px'),
  );
  const endReadout = await lrPlot.getAttribute('aria-valuetext');
  assert.notEqual(endReadout, initialReadout);
  await lrScheduleCard.screenshot({ path: path.join(artifacts, 'lr-schedule-card.png') });
  await page.screenshot({ path: path.join(artifacts, 'optimizer-lr-schedule.png') });
  await restartLR.uncheck();
  await lrScheduleCard
    .locator('[data-field="schedule.kind"] select')
    .selectOption({ label: 'constant' });
  await lrScheduleCard.locator('[data-field="schedule.warmup_steps"] input').fill('0');
  await page.getByRole('button', { name: /^Training.*sections/ }).click();
  await page.getByRole('checkbox', { name: 'Staged resolutions', exact: true }).uncheck();
  await page.waitForFunction(
    async () => !(await window.bluflow.request('state')).flat['resolution_schedule.enabled'],
  );
  // The timestep preview tests reopen this recipe after the block LR fixture.
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await page.getByLabel('Search settings', { exact: true }).fill('batch size');
  await page.locator('[data-field="resolution_schedule.stages"]').waitFor();
  await page.getByLabel('Search settings', { exact: true }).fill('dataset directory');
  await page.locator('[data-field="dataset.subsets"]').waitFor();
  await page.getByLabel('Search settings', { exact: true }).fill('flux');
  await page.locator('[data-field="flow.res_shift"]').waitFor();
  await page.getByLabel('Search settings', { exact: true }).fill('REX d');
  await page.locator('[data-field="schedule.d"]').waitFor();
  await page.getByLabel('Search settings', { exact: true }).fill('offload text encoder');
  await page.locator('[data-field="train.cache_text_embeddings"]').waitFor();
  await page.getByLabel('Search settings', { exact: true }).fill('text cache batch');
  await page.locator('[data-field="train.text_cache_batch_size"]').waitFor();
  await page.getByRole('button', { name: 'Clear search', exact: true }).click();
  await page.getByRole('button', { name: 'Preferences', exact: true }).first().click();
  await page.getByRole('dialog', { name: 'Preferences', exact: true }).waitFor();
  await page.screenshot({ path: path.join(artifacts, 'preferences.png') });
  await page
    .getByRole('checkbox', { name: 'Enable advanced experimental settings', exact: true })
    .check();
  await page.getByRole('button', { name: 'Save preferences', exact: true }).click();
  const renderedFields = new Set();
  const recordRendered = async () => {
    for (const key of await page
      .locator('[data-field]')
      .evaluateAll((nodes) =>
        nodes.flatMap((n) => [
          n.dataset.field,
          ...(n.dataset.covers ? n.dataset.covers.split(' ').filter(Boolean) : []),
        ]),
      ))
      renderedFields.add(key);
  };
  for (const category of ['Dataset', 'Training', 'Optimizer', 'Method', 'Experimental']) {
    await page.getByRole('button', { name: new RegExp('^' + category + '.*sections') }).click();
    await page.waitForFunction(
      (category) => document.querySelector('.content-heading h2')?.textContent === category,
      category,
    );
    await recordRendered();
    if (category === 'Training') {
      const textCard = page.locator('.settings-group').filter({
        has: page.locator('.group-heading', { hasText: 'Text Encoder' }),
      });
      await textCard.waitFor();
      assert.equal(await textCard.locator('[data-field="train.text_cache_batch_size"]').count(), 0);
      assert.equal(await textCard.locator('[data-field="train.caption_variations"]').count(), 0);
      assert.equal(await textCard.locator('[data-field="train.caption_cache_path"]').count(), 0);
      assert.equal(await textCard.locator('[data-field="train.compile_text_encoder"]').count(), 0);
      await textCard.screenshot({ path: path.join(artifacts, 'text-encoder-live.png') });
      const teMode = textCard.locator('[data-field="train.cache_text_embeddings"] select');
      await teMode.selectOption('cached');
      await textCard.locator('[data-field="train.text_cache_batch_size"]').waitFor();
      await textCard.locator('[data-field="train.caption_variations"] input').fill('4');
      await textCard.locator('[data-field="train.caption_cache_path"]').waitFor();
      await textCard.locator('[data-field="train.caption_cache_path"] input').fill('custom/vars.sqlite');
      await page.waitForFunction(async () => {
        const { flat } = await window.bluflow.request('state');
        return (
          flat['train.caption_variations'] === 4 &&
          flat['train.caption_cache_path'] === 'custom/vars.sqlite'
        );
      });
      await textCard.screenshot({ path: path.join(artifacts, 'text-encoder-cached.png') });
      await recordRendered();
      await teMode.selectOption('live_gpu');
      await page.waitForFunction(
        () => !document.querySelector('[data-field="train.text_cache_batch_size"]'),
      );
      await teMode.selectOption('live_offload');
      await teMode.selectOption('cached');
      await textCard.locator('[data-field="train.caption_cache_path"]').waitFor();
      assert.equal(
        await textCard.locator('[data-field="train.caption_variations"] input').inputValue(),
        '4',
        'Switching Live -> Cached preserves caption variations per image',
      );
      assert.equal(
        await textCard.locator('[data-field="train.caption_cache_path"] input').inputValue(),
        'custom/vars.sqlite',
        'Switching Live -> Cached preserves caption cache database path',
      );
      await teMode.selectOption('live_gpu');
      await page.waitForFunction(
        () => !document.querySelector('[data-field="train.text_cache_batch_size"]'),
      );

      const memCard = page.locator('.settings-group').filter({
        has: page.locator('.group-heading', { hasText: 'Memory / Precision' }),
      });
      await memCard.waitFor();
      assert.equal(
        await memCard.locator('[data-field="train.activation_offload_budget_mb"]').count(),
        0,
      );
      assert.equal(await memCard.locator('[data-field="train.pack_token_budget"]').count(), 0);
      assert.equal(await memCard.locator('[data-field="train.compressed_adaln_dtype"]').count(), 0);
      await memCard.screenshot({ path: path.join(artifacts, 'memory-precision-default.png') });
      await memCard.locator('[data-field="train.activation_offload"] input').check();
      await memCard.locator('[data-field="train.activation_offload_budget_mb"]').waitFor();
      assert.equal(
        await memCard.locator('[data-field="train.activation_offload_prefetch"]').count(),
        0,
      );
      await memCard.locator('[data-field="train.activation_offload_pin_memory"] input').check();
      await memCard.locator('[data-field="train.activation_offload_prefetch"]').waitFor();
      await recordRendered();
      await memCard.locator('[data-field="train.activation_offload"] input').uncheck();
      await page.waitForFunction(
        () => !document.querySelector('[data-field="train.activation_offload_budget_mb"]'),
      );
      const attnSel = memCard.locator('[data-field="train.attention_backend"] select');
      const prevAttn = await attnSel.inputValue();
      await attnSel.selectOption({ label: 'flash_attn_2' });
      const packCheck = memCard.locator('[data-field="train.pack_resolutions"] input');
      const wasPacked = await packCheck.isChecked();
      if (!wasPacked) await packCheck.check();
      await memCard.locator('[data-field="train.pack_mode"] select').waitFor();
      await memCard
        .locator('[data-field="train.pack_mode"] select')
        .selectOption({ label: 'MOSS token budget (paper)' });
      await memCard.locator('[data-field="train.pack_token_budget"]').waitFor();
      await recordRendered();
      await memCard
        .locator('[data-field="train.pack_mode"] select')
        .selectOption({ label: 'Fixed samples (legacy)' });
      if (!wasPacked) await packCheck.uncheck();
      await attnSel.selectOption(prevAttn);

      const compileCard = page.locator('.settings-group').filter({
        has: page.locator('.group-heading', { hasText: 'torch.compile' }),
      });
      await compileCard.waitFor();
      assert.equal(await compileCard.locator('[data-field="train.compile_dynamic"]').count(), 0);
      assert.equal(await compileCard.locator('[data-field="train.compile_regional"]').count(), 0);
      await compileCard
        .locator('[data-field="train.compile"] select')
        .selectOption({ label: 'default' });
      await compileCard.locator('[data-field="train.compile_dynamic"]').waitFor();
      await compileCard.locator('[data-field="train.compile_regional"]').waitFor();
      await recordRendered();
      await compileCard
        .locator('[data-field="train.compile"] select')
        .selectOption({ label: 'off' });

      const familySel = page.locator('[data-field="train.model_family"] select');
      await familySel.selectOption({ label: 'Anima (Tier 1)' });
      await page.locator('[data-field="train.tokenizer_2_path"]').waitFor();
      assert.equal(await memCard.locator('[data-field="train.compressed_adaln_dtype"]').count(), 0);
      assert.equal(await textCard.locator('[data-field="train.compile_text_encoder"]').count(), 0);
      await recordRendered();
      await familySel.selectOption({ label: 'Mage-Flow (Tier 3)' });
      await memCard.locator('[data-field="train.compressed_adaln_dtype"]').waitFor();
      await textCard.locator('[data-field="train.compile_text_encoder"]').waitFor();
      await textCard.locator('[data-field="train.text_encoder_embedding_only"]').waitFor();
      await recordRendered();
      await familySel.selectOption({ label: 'MOSS-Image (Tier 1)' });
      await page.waitForFunction(
        () =>
          !document.querySelector('[data-field="train.compressed_adaln_dtype"]') &&
          !document.querySelector('[data-field="train.tokenizer_2_path"]'),
      );
    }
    if (category === 'Optimizer') {
      const schedSel = page.locator('[data-field="schedule.kind"] select');
      await schedSel.selectOption({ label: 'rex' });
      await page.locator('[data-field="schedule.d"]').waitFor();
      await recordRendered();
      await schedSel.selectOption({ label: 'rerex' });
      await page.locator('[data-field="schedule.global_d"]').waitFor();
      await recordRendered();
      await schedSel.selectOption({ label: 'constant' });
      await page.waitForFunction(() => !document.querySelector('[data-field="schedule.global_d"]'));

      // MND / Riemannion section auto-hides cleanly when AdamW + random init are active.
      assert.equal(await page.locator('.group-heading', { hasText: /^MND \/ Riemannion$/ }).count(), 0);
      const optSel = page.locator('[data-field="optimizer.kind"] select');
      const prevOpt = await optSel.inputValue();
      await optSel.selectOption({ label: 'MND (PyTorch)' });
      await page.locator('[data-field="optimizer.mnd_beta2"]').waitFor();
      assert.equal(await page.locator('[data-field="optimizer.mnd_angular_ball_clip"]').count(), 0);
      await page.locator('[data-field="optimizer.mnd_angular_ball"] input').check();
      await page.locator('[data-field="optimizer.mnd_angular_ball_clip"]').waitFor();
      await recordRendered();
      await page.locator('[data-field="optimizer.mnd_angular_ball"] input').uncheck();
      await optSel.selectOption(prevOpt);
      await page.waitForFunction(() => !document.querySelector('[data-field="optimizer.mnd_beta2"]'));

      // Gradient Alignment (T³ / Nexus) auto-hides eta/steps/targets when Off.
      const gradAlignSel = page.locator('[data-field="train.grad_align"] select');
      assert.equal(await page.locator('[data-field="train.grad_align_eta"]').count(), 0);
      assert.equal(await page.locator('[data-field="train.grad_align_steps"]').count(), 0);
      await gradAlignSel.selectOption({ label: 'T³ (Training-Time Testing)' });
      await page.locator('[data-field="train.grad_align_eta"]').waitFor();
      await page.locator('[data-field="train.grad_align_targets"]').waitFor();
      assert.equal(await page.locator('[data-field="train.grad_align_steps"]').count(), 0);
      await gradAlignSel.selectOption({ label: 'Nexus (Common Minima)' });
      await page.locator('[data-field="train.grad_align_steps"]').waitFor();
      await recordRendered();
      await gradAlignSel.selectOption({ label: 'Off' });
      await page.waitForFunction(() => !document.querySelector('[data-field="train.grad_align_eta"]'));
    }
    if (category === 'Method') {
      assert.equal(
        await page.locator('.group-heading', { hasText: /^Full Finetuning$/ }).count(),
        0,
        'Full Finetuning separate card is merged into Training Mode / Adapter',
      );
      const adapterCard = page.locator('.settings-group').filter({
        has: page.locator('.group-heading', { hasText: 'Training Mode / Adapter' }),
      });
      await adapterCard.screenshot({ path: path.join(artifacts, 'adapter-lora.png') });
      const initSel = adapterCard.locator('[data-field="adapter.init"] select');
      await initSel.selectOption({ label: 'Riemannion LOI (gradient top-2r)' });
      await page.getByRole('button', { name: /^Optimizer.*sections/ }).click();
      await page.locator('[data-field="optimizer.riemann_loi_batches"]').waitFor();
      await recordRendered();
      await page.getByRole('button', { name: /^Method.*sections/ }).click();
      await adapterCard.locator('[data-field="adapter.init"] select').selectOption({ label: 'Random (PEFT default)' });
      await page.getByRole('button', { name: /^Training.*sections/ }).click();
      await page.locator('[data-field="train.model_family"] select').selectOption({ label: 'Anima (Tier 1)' });
      await page.getByRole('button', { name: /^Method.*sections/ }).click();
      await adapterCard.locator('[data-field="adapter.anima_train_llm_adapter"]').waitFor();
      await recordRendered();
      await page.getByRole('button', { name: /^Training.*sections/ }).click();
      await page.locator('[data-field="train.model_family"] select').selectOption({ label: 'MOSS-Image (Tier 1)' });
      await page.getByRole('button', { name: /^Method.*sections/ }).click();
      await page.waitForFunction(
        () => !document.querySelector('[data-field="adapter.anima_train_llm_adapter"]'),
      );
      const kindSel = adapterCard.locator('[data-field="adapter.kind"] select');
      await kindSel.selectOption({ label: 'none (full finetune)' });
      await adapterCard.locator('[data-field="component_lr.adaln"]').waitFor();
      assert.equal(await adapterCard.locator('[data-field="adapter.rank"]').count(), 0);
      await adapterCard.screenshot({ path: path.join(artifacts, 'adapter-full-ft.png') });
      await recordRendered();
      await kindSel.selectOption({ label: 'LoKr (PEFT)' });
      await adapterCard.locator('[data-field="adapter.lokr_init"]').waitFor();
      assert.equal(await adapterCard.locator('[data-field="component_lr.adaln"]').count(), 0);
      await recordRendered();
      await kindSel.selectOption({ label: 'LyCORIS' });
      await adapterCard.locator('[data-field="adapter.lycoris_algo"]').waitFor();
      const algoSel = adapterCard.locator('[data-field="adapter.lycoris_algo"] select');
      await algoSel.selectOption({ label: 'LoCon (LyCORIS)' });
      await adapterCard.locator('[data-field="adapter.lycoris_bypass"]').waitFor();
      await recordRendered();
      await algoSel.selectOption({ label: 'DoRA (LyCORIS)' });
      await adapterCard.locator('[data-field="adapter.lycoris_wd_on_output"]').waitFor();
      await recordRendered();
      await kindSel.selectOption({ label: 'LoRA (PEFT)' });
      await adapterCard.locator('[data-field="adapter.loraplus_lr_ratio"]').waitFor();

      const shiftSel = page.locator('[data-field="flow.res_shift"] select');
      await shiftSel.selectOption('cabal');
      await page.locator('[data-field="flow.cabal_shift_offset"]').waitFor();
      await recordRendered();
      await shiftSel.selectOption('none');
      const samplerSel = page.locator('[data-field="flow.timestep_sample_method"] select');
      await samplerSel.selectOption({ label: 'moss' });
      await page.locator('[data-field="flow.moss_steps"]').waitFor();
      await recordRendered();
      await samplerSel.selectOption({ label: 'logit_normal' });
      await page.locator('[data-field="flow.logit_mean"]').waitFor();

      const quantCard = page.locator('.settings-group').filter({
        has: page.locator('.group-heading', { hasText: 'Quantization' }),
      });
      await quantCard.waitFor();
      assert.equal(await quantCard.locator('[data-field="quant.weights_dtype"]').count(), 0);
      assert.equal(await quantCard.locator('[data-field="quant.skip_policy"]').count(), 0);
      assert.equal(
        await quantCard.locator('[data-field="quant.text_encoder_weights_dtype"]').count(),
        0,
      );
      assert.equal(
        await quantCard.getByRole('button', { name: 'Calibrate INT8 kernels', exact: true }).count(),
        0,
      );
      await quantCard.screenshot({ path: path.join(artifacts, 'quant-default.png') });
      const presetSel = quantCard.locator('[data-field="quant.preset"] select');
      await presetSel.selectOption({ label: 'Balanced — Hadamard / INT8' });
      await quantCard.locator('[data-field="quant.matmul_tuning"]').waitFor();
      await quantCard.getByRole('button', { name: 'Calibrate INT8 kernels', exact: true }).waitFor();
      assert.equal(await quantCard.locator('[data-field="quant.backend"]').count(), 0);
      assert.equal(await quantCard.locator('[data-field="quant.mode"]').count(), 0);
      assert.equal(await quantCard.locator('[data-field="quant.weights_dtype"]').count(), 0);
      await quantCard.screenshot({ path: path.join(artifacts, 'quant-balanced.png') });
      await presetSel.selectOption({ label: 'Custom' });
      await quantCard.locator('[data-field="quant.mode"] select').waitFor();
      await quantCard.locator('[data-field="quant.mode"] select').selectOption({ label: 'frozen' });
      await quantCard.locator('[data-field="quant.use_quantized_matmul"] select').waitFor();
      await quantCard
        .locator('[data-field="quant.use_quantized_matmul"] select')
        .selectOption({ label: 'on' });
      await quantCard.locator('[data-field="quant.use_hadamard"]').waitFor();
      await quantCard.locator('[data-field="quant.quantize_text_encoder"] input').check();
      await quantCard.locator('[data-field="quant.text_encoder_weights_dtype"]').waitFor();
      await recordRendered();
      await quantCard.locator('[data-field="quant.mode"] select').selectOption({ label: 'training' });
      await quantCard.locator('[data-field="quant.use_stochastic_rounding"]').waitFor();
      await recordRendered();
      await quantCard.locator('[data-field="quant.mode"] select').selectOption({ label: 'none' });
      await quantCard.locator('[data-field="quant.quantize_text_encoder"] input').uncheck();
      await page.waitForFunction(
        () => !document.querySelector('[data-field="quant.text_encoder_weights_dtype"]'),
      );

      await openFixture('curriculum-phases.toml');
      await page.locator('[data-field="flow.phase_mapping"]').waitFor();
      await recordRendered();
      await openFixture('electron-smoke-edited.toml');
      await page.waitForFunction(() => !document.querySelector('[data-field="flow.phase_mapping"]'));
    }
  }
  assert.deepEqual(renderedFields, new Set(fields), 'Every Python field has a rendered editor');
  await openFixture('block-lr.toml');
  const blockLR = page.getByRole('checkbox', { name: 'MOSS block learning rates', exact: true });
  const minimumLR = page.getByLabel('Minimum LR (×)', { exact: true });
  const ranges = page.locator('[data-field="block_lr.ranges"]');
  const addRange = ranges.getByRole('button', { name: 'Add range', exact: true });
  const plot = ranges.getByRole('slider', { name: 'Inspect block LR by depth' });
  const seeBlockLR = (block, multiplier) =>
    ranges
      .locator(`canvas[aria-valuetext="Block ${block} · ${multiplier}×"][data-rendered="true"]`)
      .waitFor();
  assert.equal(await minimumLR.inputValue(), '0.1');
  assert.ok(await minimumLR.isDisabled());
  await seeBlockLR(0, 1);
  await blockLR.check();
  await addRange.click();
  const firstScale = ranges.getByLabel('Range 1 Scale LR by depth', { exact: true });
  assert.equal(await firstScale.isChecked(), false);
  await ranges.getByLabel('Range 1 Last block').fill('3');
  await ranges.getByLabel('Range 1 LR target (×)').fill('0.4');
  await firstScale.check();
  await addRange.click();
  const secondStart = ranges.getByLabel('Range 2 First block');
  assert.equal(await secondStart.inputValue(), '4');
  await ranges.getByLabel('Range 2 Last block').fill('6');
  await ranges.getByLabel('Range 2 LR target (×)').fill('0.8');
  await ranges.getByLabel('Range 2 Scale LR by depth').check();
  await seeBlockLR(0, 0.1);
  for (const [block, multiplier] of [
    [1, 0.2],
    [2, 0.3],
    [3, 0.4],
    [4, 0.4],
    [5, 0.6],
    [6, 0.8],
  ]) {
    await plot.press('ArrowRight');
    await seeBlockLR(block, multiplier);
  }
  const plotBounds = await plot.boundingBox();
  await plot.hover({ position: { x: plotBounds.width - 6, y: 70 } });
  await seeBlockLR(41, 1);
  await secondStart.fill('3');
  await ranges.getByText('block_lr ranges must not overlap', { exact: true }).waitFor();
  assert.equal(await plot.count(), 0);
  await secondStart.fill('4');
  await minimumLR.fill('0.2');
  await seeBlockLR(0, 0.2);
  await plot.scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(artifacts, 'block-lr-preview.png') });
  await blockLR.uncheck();
  await seeBlockLR(0, 1);
  await blockLR.check();
  await seeBlockLR(0, 0.2);
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await page.waitForFunction(async () => (await window.bluflow.request('state')).validation.valid);
  assert.match(
    fs.readFileSync(path.join(configs, 'block-lr.toml'), 'utf8'),
    /scale_by_depth = true/,
  );
  await minimumLR.fill('0.25');
  await seeBlockLR(0, 0.25);
  await page.getByRole('button', { name: 'Reload', exact: true }).click();
  await seeBlockLR(0, 0.2);
  assert.equal(await firstScale.isChecked(), true);
  await openFixture('electron-smoke-edited.toml');
  // Uneven sections must fill the available width, including when one is collapsed.
  await page.getByRole('button', { name: /^Method.*sections/ }).click();
  await page.getByRole('button', { name: 'Expand all', exact: true }).click();
  await page.setViewportSize({ width: 3840, height: 1500 });
  await page.waitForFunction(() => {
    const cards = [...document.querySelectorAll('.settings-group')];
    return (
      cards.length === 6 &&
      new Set(cards.map((card) => Math.round(card.getBoundingClientRect().x))).size === 6
    );
  });
  await page.getByRole('button', { name: 'Concept Slider', exact: true }).click();
  const packed = async () => {
    await page.waitForFunction(() => {
      const grid = document.querySelector('.settings-groups');
      const cards = [...grid.children].map((card) => card.getBoundingClientRect());
      const overlaps = cards.some((a, i) =>
        cards
          .slice(i + 1)
          .some(
            (b) =>
              Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 &&
              Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1,
          ),
      );
      return (
        !overlaps &&
        Math.abs(
          Math.max(...cards.map((card) => card.right)) - grid.getBoundingClientRect().right,
        ) < 2
      );
    });
  };
  await packed();
  await page.screenshot({ path: path.join(artifacts, 'settings-wide.png') });
  const openPreferences = () =>
    page.getByRole('button', { name: 'Preferences', exact: true }).first().click();
  const columnLimit = page.getByRole('combobox', { name: 'Maximum settings columns', exact: true });
  const expectColumns = (count) =>
    page.waitForFunction((n) => {
      const cards = [...document.querySelectorAll('.settings-group')];
      return new Set(cards.map((card) => Math.round(card.getBoundingClientRect().x))).size === n;
    }, count);
  await openPreferences();
  assert.equal(await columnLimit.inputValue(), '0');
  for (const count of [3, 2]) {
    await columnLimit.selectOption(String(count));
    await page.getByRole('button', { name: 'Save preferences', exact: true }).click();
    await expectColumns(count);
    await packed();
    assert.equal(
      JSON.parse(fs.readFileSync(path.join(profile, 'gui.json'))).electron_max_columns,
      count,
    );
    await openPreferences();
    assert.equal(await columnLimit.inputValue(), String(count));
  }
  await columnLimit.selectOption('1');
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  await expectColumns(2);
  await page.getByRole('button', { name: /^Dataset.*sections/ }).click();
  await expectColumns(2);
  await page.setViewportSize({ width: 960, height: 700 });
  await expectColumns(1);
  await packed();
  await page.setViewportSize({ width: 3840, height: 1500 });
  await expectColumns(2);
  await openPreferences();
  await columnLimit.selectOption('0');
  await page.getByRole('button', { name: 'Save preferences', exact: true }).click();
  await page.getByRole('button', { name: /^Method.*sections/ }).click();
  await expectColumns(6);
  const rankInput = page.locator('[data-field="adapter.rank"] input');
  await rankInput.focus();
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.waitForFunction(() => {
    const columns = new Set(
      [...document.querySelectorAll('.settings-group')].map((card) =>
        Math.round(card.getBoundingClientRect().x),
      ),
    ).size;
    return columns >= 2 && columns < 6;
  });
  await packed();
  assert.ok(
    await rankInput.evaluate((input) => input === document.activeElement),
    'Resizing preserves editor focus',
  );
  const columns = await page
    .locator('.settings-group')
    .evaluateAll(
      (cards) => new Set(cards.map((card) => Math.round(card.getBoundingClientRect().x))).size,
    );
  assert.ok(columns >= 2 && columns < 6, 'Sections reflow into fewer columns in a narrower panel');
  await page.screenshot({ path: path.join(artifacts, 'settings-reflow.png') });
  await page.getByRole('button', { name: /^Training.*sections/ }).click();
  await page.waitForFunction(
    async () =>
      JSON.stringify((await window.bluflow.request('state')).flat['dataset.resolutions']) ===
      '[512,768,1024]',
  );
  await page.getByRole('button', { name: /^Method.*sections/ }).click();
  const flowCard = page.locator('.settings-group').filter({
    has: page.locator('.group-heading', { hasText: 'Flow Matching' }),
  });
  await flowCard.locator('[data-field="flow.logit_mean"] input').fill('-0.2');
  await flowCard.locator('[data-field="flow.sigmoid_scale"] input').fill('1.5');
  await flowCard.locator('[data-field="flow.normal_low_snr"] input').check();
  assert.equal(await flowCard.locator('[data-field="flow.cabal_shift_offset"]').count(), 0);
  assert.equal(await flowCard.locator('[data-field="flow.moss_mu"]').count(), 0);
  await page.getByTestId('timestep-2d').waitFor();
  const resShiftSelect = flowCard.locator('[data-field="flow.res_shift"] select');
  await resShiftSelect.selectOption('cabal');
  await flowCard.locator('[data-field="flow.cabal_shift_offset"]').waitFor();
  await page.getByTestId('timestep-3d').waitFor();
  await page
    .getByLabel('Resolution shifts', { exact: true })
    .getByText('512px · shift 2.750', { exact: true })
    .waitFor();
  await page
    .getByLabel('Resolution shifts', { exact: true })
    .getByText('1024px · shift 6.000', { exact: true })
    .waitFor();
  await page.locator('.distribution').scrollIntoViewIfNeeded();
  const hoverPoint = await page.getByTestId('timestep-3d').evaluate((canvas) => {
    const rect = canvas.getBoundingClientRect(),
      ctx = canvas.getContext('2d');
    const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    const sx = canvas.width / rect.width,
      sy = canvas.height / rect.height;
    for (let y = Math.ceil(40 * sy); y < canvas.height - 65 * sy; y++) {
      for (let x = Math.ceil(75 * sx); x < canvas.width * 0.65; x++) {
        const i = (y * canvas.width + x) * 4;
        if (
          Math.abs(pixels[i] - 180) +
            Math.abs(pixels[i + 1] - 157) +
            Math.abs(pixels[i + 2] - 223) <
          10
        )
          return { x: rect.left + x / sx, y: rect.top + y / sy };
      }
    }
    return null;
  });
  assert.ok(hoverPoint, 'The 512px distribution curve is painted');
  await page.mouse.move(hoverPoint.x, hoverPoint.y);
  await page
    .getByRole('tooltip')
    .getByText(/512px · shift 2.750/)
    .waitFor();
  await page.screenshot({ path: path.join(artifacts, 'timesteps-cabal.png') });
  await page
    .locator('.distribution')
    .screenshot({ path: path.join(artifacts, 'timesteps-cabal-detail.png') });
  await page.mouse.move(0, 0);
  await page.setViewportSize({ width: 1080, height: 900 });
  await page.waitForFunction(() => {
    const canvas = document.querySelector('[data-testid="timestep-3d"]');
    return (
      canvas &&
      Math.abs(canvas.width - Math.round(canvas.getBoundingClientRect().width * devicePixelRatio)) <
        2
    );
  });
  await page.locator('.distribution').scrollIntoViewIfNeeded();
  await page
    .locator('.distribution')
    .screenshot({ path: path.join(artifacts, 'timesteps-compact.png') });
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.locator('[data-field="flow.cabal_shift_offset"] input').fill('-10');
  await page
    .locator('.distribution')
    .getByText(/Cabal shift must be positive/)
    .waitFor();
  assert.equal(
    await page.getByTestId('timestep-3d').count(),
    0,
    'Invalid settings clear the old curves',
  );
  await flowCard.locator('[data-field="flow.cabal_shift_offset"] input').fill('0.25');
  await page
    .getByLabel('Resolution shifts', { exact: true })
    .getByText('1024px · shift 6.250', { exact: true })
    .waitFor();
  await flowCard.screenshot({ path: path.join(artifacts, 'flow-matching-cabal.png') });
  await resShiftSelect.selectOption('flux');
  await page.waitForFunction(async () => {
    const state = await window.bluflow.request('state');
    return (
      state.flat['flow.flux_shift'] &&
      !state.flat['flow.cabal_shift'] &&
      state.flat['flow.shift'] === null
    );
  });
  await page.waitForFunction(
    () =>
      !document.querySelector('[data-field="flow.shift"]') &&
      !document.querySelector('[data-field="flow.cabal_shift_offset"]'),
  );
  assert.equal(await flowCard.locator('[data-field="flow.shift"]').count(), 0);
  assert.equal(await flowCard.locator('[data-field="flow.cabal_shift_offset"]').count(), 0);
  await page
    .getByLabel('Resolution shifts', { exact: true })
    .getByText('1024px · shift 3.158', { exact: true })
    .waitFor();
  await page.locator('.distribution').scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(artifacts, 'timesteps-flux.png') });
  await page.getByRole('button', { name: /^Training.*sections/ }).click();
  const tierTable = page.locator('[data-field="resolution_schedule.stages"]');
  await tierTable.getByRole('button', { name: 'Remove row 3', exact: true }).click();
  await tierTable.getByRole('button', { name: 'Remove row 1', exact: true }).click();
  await page.waitForFunction(
    async () =>
      (await window.bluflow.request('state')).validation.resolutionDistributions.length === 1,
  );
  await page.getByRole('button', { name: /^Method.*sections/ }).click();
  await page.waitForFunction(
    () => document.querySelectorAll('[aria-label="Resolution shifts"] > span').length === 1,
  );
  assert.equal(
    await page.getByLabel('Resolution shifts', { exact: true }).locator('span').count(),
    1,
  );
  await resShiftSelect.selectOption('none');
  await flowCard.locator('[data-field="flow.shift"]').waitFor();
  await page.getByTestId('timestep-2d').waitFor();
  await flowCard
    .locator('[data-field="flow.timestep_sample_method"] select')
    .selectOption({ label: 'uniform' });
  await page.waitForFunction(
    async () => (await window.bluflow.request('state')).flat['flow.sigmoid_scale'] === 1,
  );
  await page.waitForFunction(
    () =>
      !document.querySelector('[data-field="flow.logit_mean"]') &&
      !document.querySelector('[data-field="flow.sigmoid_scale"]'),
  );
  assert.equal(await flowCard.locator('[data-field="flow.logit_mean"]').count(), 0);
  assert.equal(await flowCard.locator('[data-field="flow.sigmoid_scale"]').count(), 0);
  assert.ok(await flowCard.locator('[data-field="flow.normal_low_snr"] input').isEnabled());
  await flowCard
    .locator('[data-field="flow.timestep_sample_method"] select')
    .selectOption({ label: 'moss' });
  await flowCard.locator('[data-field="flow.moss_mu"]').waitFor();
  assert.equal(await flowCard.locator('[data-field="flow.shift"]').count(), 0);
  assert.equal(await flowCard.locator('[data-field="flow.logit_mean"]').count(), 0);
  assert.deepEqual(await resShiftSelect.locator('option').allTextContents(), [
    'None',
    'SNR shift (√(N/4096))',
  ]);
  assert.ok(await flowCard.locator('[data-field="flow.normal_low_snr"] input').isEnabled());
  await flowCard.screenshot({ path: path.join(artifacts, 'flow-matching-moss.png') });
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  const savedMossPath = path.join(configs, 'electron-smoke-edited.toml');
  const saveDeadline = Date.now() + 5000;
  let savedMossText = '';
  while (Date.now() < saveDeadline) {
    savedMossText = fs.readFileSync(savedMossPath, 'utf8');
    if (/normal_low_snr = true/.test(savedMossText)) break;
    await delay(50);
  }
  assert.match(savedMossText, /normal_low_snr = true/);
  await page.getByText('Utilities', { exact: true }).click();
  await page.getByRole('button', { name: 'Resize LoRA rank (SVD)', exact: true }).click();
  await page.getByRole('dialog', { name: 'Resize LoRA rank', exact: true }).waitFor();
  assert.equal(
    await page.getByLabel('Frobenius norm retention', { exact: true }).inputValue(),
    '0.99',
  );
  await page.screenshot({ path: path.join(artifacts, 'rank-resize.png') });
  await page
    .getByLabel('Utility source', { exact: true })
    .fill(path.join(profile, 'utility-adapter.safetensors'));
  await page
    .getByLabel('Utility destination', { exact: true })
    .fill(path.join(profile, 'resized.safetensors'));
  await page.getByRole('button', { name: 'Write output', exact: true }).click();
  await page
    .locator('.tool-result')
    .getByText('Output written', { exact: true })
    .waitFor({ timeout: 30000 });
  assert.ok(fs.existsSync(path.join(profile, 'resized.safetensors')));
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  for (const [name, target] of [
    ['Edit LoRA alpha / strength', 'alpha.safetensors'],
    ['Convert MOSS Q/K/V', 'fused.safetensors'],
    ['Recover training TOML', 'recovered.toml'],
  ]) {
    await page.getByText('Utilities', { exact: true }).click();
    await page.getByRole('button', { name, exact: true }).click();
    await page
      .getByLabel('Utility source', { exact: true })
      .fill(path.join(profile, 'utility-adapter.safetensors'));
    await page.getByLabel('Utility destination', { exact: true }).fill(path.join(profile, target));
    // Typing in a dialog must preserve focus across controlled-input updates.
    if (name === 'Edit LoRA alpha / strength') {
      await page.getByRole('button', { name: 'Inspect module groups', exact: true }).click();
      await page
        .getByText('3 modules · 0 DoRA tensors', { exact: true })
        .waitFor({ timeout: 30000 });
    }
    await page
      .getByRole('button', {
        name: name === 'Recover training TOML' ? 'Recover TOML' : 'Write output',
        exact: true,
      })
      .click();
    await page
      .locator('.tool-result')
      .getByText('Output written', { exact: true })
      .waitFor({ timeout: 30000 });
    assert.ok(fs.existsSync(path.join(profile, target)));
    await page.getByRole('button', { name: 'Close', exact: true }).click();
  }
  await page.getByText('Panels', { exact: true }).click();
  await page
    .locator('.panel-menu-row')
    .filter({ has: page.getByRole('button', { name: 'Live Metrics', exact: true }) })
    .getByRole('button', { name: 'Live Metrics', exact: true })
    .click();
  await page.getByTestId('metrics').waitFor({ state: 'visible' });
  const metrics = {
    records: Array.from({ length: 80 }, (_, i) => ({
      step: i + 1,
      total: 80,
      loss: 0.15 - 0.001 * i,
      ema: 0.16 - 0.001 * i,
      mse: 0.14 - 0.001 * i,
      hf: 0.01,
      lr: 0.0001,
      sit: 1.8,
      peak: [8.1],
    })),
    latest: { step: 80, total: 80, loss: 0.071, lr: 0.0001, sit: 1.8, peak: [8.1] },
    reports: ['mode  MOSS LoRA', 'dataset  80 cached samples'],
    startedAt: null,
    elapsed: 144000,
  };
  await app.evaluate(({ BrowserWindow }, metrics) => {
    BrowserWindow.getAllWindows()[0].webContents.send('bluflow:event', {
      event: 'metrics_reset',
      metrics,
    });
  }, metrics);
  await page.getByTestId('elapsed').getByText('00:02:24', { exact: true }).waitFor();
  const summary = page.getByRole('region', { name: 'Run summary' });
  await summary.waitFor({ state: 'visible' });
  assert.match(await summary.innerText(), /mode  MOSS LoRA/);
  assert.match(await summary.innerText(), /dataset  80 cached samples/);
  const memoryChart = page.getByRole('img', {
    name: 'Peak allocated VRAM · GiB chart',
    exact: true,
  });
  const box = await memoryChart.boundingBox();
  assert.ok(box, 'Memory chart is visible');
  // A constant memory line sits at the vertical midpoint of the plot area.
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height / 2 - 7.5);
  await page
    .getByRole('tooltip')
    .getByText(/rank 0 · step/)
    .waitFor();
  await page.mouse.wheel(0, -240);
  await page.waitForFunction(
    () =>
      document.querySelector('canvas[aria-label="Peak allocated VRAM · GiB chart"]')?.dataset
        .zoomed === 'true',
  );
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.65, box.y + box.height / 2 - 7.5, { steps: 5 });
  await page.mouse.up();
  await page
    .getByRole('button', { name: 'Reset Peak allocated VRAM · GiB view', exact: true })
    .click();
  await page.waitForFunction(
    () =>
      document.querySelector('canvas[aria-label="Peak allocated VRAM · GiB chart"]')?.dataset
        .zoomed === 'false',
  );
  await page.screenshot({ path: path.join(artifacts, 'metrics.png') });
  const snapshotSummary = await app.evaluate(
    async ({ app }, { metrics, target }) => {
      const inspected = new Promise((resolve, reject) => {
        app.once('browser-window-created', (_event, window) => {
          window.webContents.once('did-finish-load', () => {
            window.webContents
              .executeJavaScript(
                `new Promise(resolve => {
              const inspect = () => {
                const summary = document.querySelector('.snapshot-metrics .metrics-summary');
                if (!summary) return requestAnimationFrame(inspect);
                resolve({text: summary.textContent, bottom: summary.getBoundingClientRect().bottom, height: innerHeight});
              };
              inspect();
            })`,
              )
              .then(resolve, reject);
          });
        });
      });
      await app.__bluflowCaptureMetrics({ metrics, path: target });
      return await inspected;
    },
    { metrics, target: path.join(profile, 'metrics-final.png') },
  );
  assert.match(snapshotSummary.text, /mode  MOSS LoRA/);
  assert.match(snapshotSummary.text, /dataset  80 cached samples/);
  assert.ok(
    snapshotSummary.bottom <= snapshotSummary.height,
    'Run summary fits inside the exported metrics image',
  );
  assert.ok(
    fs.statSync(path.join(profile, 'metrics-final.png')).size > 5000,
    'Offscreen final metrics PNG',
  );
  fs.copyFileSync(
    path.join(profile, 'metrics-final.png'),
    path.join(artifacts, 'metrics-final.png'),
  );
  await page.getByText('Panels', { exact: true }).click();
  await page
    .locator('.panel-menu-row')
    .filter({ has: page.getByRole('button', { name: 'Console', exact: true }) })
    .getByRole('button', { name: 'Console', exact: true })
    .click();
  await page.getByRole('log', { name: 'Process console' }).waitFor({ state: 'visible' });
  await page.getByRole('checkbox', { name: 'Follow output', exact: true }).uncheck();
  await page.getByLabel('Console history position', { exact: true }).waitFor();
  assert.match(
    await page.getByRole('log', { name: 'Process console' }).innerText(),
    /Saved final metrics screenshot/,
  );
  await page.getByRole('button', { name: 'Clear console', exact: true }).click();
  await page.waitForFunction(
    async () => (await window.bluflow.request('console.read')).total === 0,
  );
  await page
    .getByRole('log', { name: 'Process console' })
    .getByText('Process output appears here.', { exact: true })
    .waitFor();
  await page.setViewportSize({ width: 1080, height: 760 });
  await page.screenshot({ path: path.join(artifacts, 'compact.png') });
  await page.getByText('Panels', { exact: true }).click();
  await page.getByTitle('Float Run Queue', { exact: true }).click();
  await page.waitForFunction(
    async () => ((await window.bluflow.preferences()).layout?.floatingGroups?.length || 0) > 0,
  );
  await page.getByRole('button', { name: 'Reset workspace layout', exact: true }).click();
  await page.waitForFunction(
    async () => !(await window.bluflow.preferences()).layout?.floatingGroups?.length,
  );
  // Simple Mode Anima / MOSS-Image selector, dynamic badges/placeholders, and overflow:clip check.
  await page.setViewportSize({ width: 1600, height: 960 });
  await page.locator('.mode-switch').getByRole('button', { name: 'Simple', exact: true }).click();
  await page.getByTestId('simple-settings').waitFor();
  const modelTypeGroup = page.getByRole('group', { name: 'Model type', exact: true });
  await modelTypeGroup.getByRole('button', { name: 'Anima', exact: true }).click();
  await page.getByTestId('simple-anima-badges').waitFor();
  const animaText = await page.getByTestId('simple-settings').innerText();
  assert.match(animaText, /ANIMA LoRA/);
  assert.match(animaText, /Live frozen Qwen3-0\.6B/);
  assert.match(animaText, /Sigmoid 1\.2 · shift 1\.0/);
  assert.match(animaText, /bucket step 16/);
  await page
    .getByRole('group', { name: 'Model source', exact: true })
    .getByRole('button', { name: /Single Files/ })
    .click();
  assert.match(
    await page.getByLabel('Transformer safetensors', { exact: true }).getAttribute('placeholder'),
    /anima-base-v1\.0\.safetensors/,
  );
  assert.match(
    await page.getByLabel('Text Encoder path', { exact: true }).getAttribute('placeholder'),
    /qwen_3_06b_base\.safetensors/,
  );
  assert.match(
    await page.getByLabel('VAE safetensors', { exact: true }).getAttribute('placeholder'),
    /qwen_image_vae\.safetensors/,
  );
  assert.deepEqual(
    await page.getByLabel('Caption mode', { exact: true }).locator('option').allTextContents(),
    ['Tags (.txt)', 'Natural Language (_nl.txt)', 'Mixed (tags + NL)'],
  );
  await page.getByTestId('simple-settings').screenshot({
    path: path.join(artifacts, 'simple-anima.png'),
  });
  const outerScrolls = await page.evaluate(() => ({
    html: document.documentElement.scrollTop,
    body: document.body.scrollTop,
    app: document.querySelector('.app')?.scrollTop ?? 0,
  }));
  assert.deepEqual(outerScrolls, { html: 0, body: 0, app: 0 });
  await modelTypeGroup.getByRole('button', { name: 'MOSS-Image', exact: true }).click();
  await page.waitForFunction(() => !document.querySelector('[data-testid="simple-anima-badges"]'));
  await page.locator('.mode-switch').getByRole('button', { name: 'Expert', exact: true }).click();
  assert.deepEqual(errors, [], 'Renderer errors');
  const closingCapture = path.join(profile, 'metrics-on-close.png');
  await app.evaluate(
    ({ app }, { metrics, target }) => {
      void app.__bluflowCaptureMetrics({ metrics, path: target });
    },
    { metrics, target: closingCapture },
  );
  await app.close();
  app = undefined;
  fs.copyFileSync(closingCapture, path.join(artifacts, 'metrics-on-close.png'));
  assert.ok(
    fs.statSync(closingCapture).size > 5000,
    'Closing waits for pending final metrics export',
  );
  console.log(
    `Electron smoke passed: all ${fields.length} editors, fractional repeats and image targets, sampling controls and resolution previews, config save, immutable queue, subsets, search, preferences, settings column limits, four utility outputs, graph hover/zoom/pan/reset, console history/clear, offscreen PNG, compact layout and floating-panel persistence.`,
  );
})()
  .catch(async (error) => {
    if (app) {
      const pages = await app.windows();
      if (pages[0])
        await pages[0].screenshot({ path: path.join(artifacts, 'failure.png') }).catch(() => {});
    }
    console.error(error);
    process.exitCode = 1;
  })
  .finally(async () => {
    if (app) await app.close();
  });
