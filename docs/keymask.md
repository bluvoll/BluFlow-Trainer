# Keymask attention supervision for MOSS

Keymasks associate a phrase with a region during training. The goal is to help a new trigger bind to an attribute earlier. The frozen probe below measures localization. Whether guidance reduces the number of updates needed for a LoRA remains an open experiment.

[Break-A-Scene](https://arxiv.org/abs/2305.16311) combined a masked diffusion objective with cross-attention supervision for extracting concepts. [TokenCompose](https://arxiv.org/abs/2312.03626) used token and segmentation supervision to improve compositional generation. This experiment adapts the localization idea to MOSS joint attention with a sparse score and a margin, keeping the normal flow loss intact.

## Prepare an example

Place these files together in the dataset or subset directory. There is no keymask folder setting.

```text
coolart.jpg
coolart.txt
coolart.keymask.red hair.png
coolart.keymask.braid.png
```

- Paint white where the phrase applies, black elsewhere. Grays give partial coverage. Use the full original image frame, with the same aspect ratio. Alpha is composited over black. Multiple phrases may overlap.
- The loader applies the image resize and crop, then averages coverage in each 16 × 16 latent cell. A cached crop takes precedence when recorded. Latents-only datasets need the original size in cache metadata. Keep the PNGs beside the latents and captions. You can add them after caching.
- Image scans and latent caching reserve `.keymask.*.png` even with guidance off. Regular [painted flow masks](masked-training.md) retain their separate folder and settings. A keymask never removes a flow target. Random texture canvas samples skip keymasks because their crops differ from the full image bucket.
- Omit any unannotated phrase or image. No region is inferred. A constant mask after cropping has no spatial contrast and is skipped with a warning. Duplicate normalized keys and incompatible aspect ratios are errors.
- Matching uses the **actual final caption** after selection, shuffle, dropout and cached caption variation. If the tag drops but the prose says “her red hair is braided,” the mask still applies. Empty conditioning, a longer word like `red hairband`, a split phrase like `red, hair` and a truncated `red ha…` give no match. Matching ignores case and repeated whitespace, preserves punctuation and checks word boundaries. Underscores and spaces are distinct.
- A fast MOSS tokenizer maps complete matches to token positions in the rendered prompt. The template itself cannot trigger a mask. All tokens of repeated complete occurrences are pooled for one phrase. No caption or dropout probabilities change.

## Enable guidance

In either interface, switch to **Expert Mode** and open **Experimental Keymask Attention Loss**. Simple Mode flags presets that enable keymasks. Existing presets default to `off`. For a MOSS image run without concept sliders, the equivalent TOML is

```toml
[keymask]
mode = "positive"    # off, positive, competitive
scale = 0.01
margin = 0.4
blocks = []          # default joint blocks 21, 28, 31
fade_end = 0.60
```

- **Positive** raises the phrase's score inside the mask until it clears the margin. Only covered cells receive a direct gradient from this term. Other phrases remain free to attend there. Shared parameters can still change attention elsewhere.
- **Competitive** compares the inside with the outside and also pushes that phrase's outside scores down while the margin is unmet. The full prompt and flow objective remain intact. This works with a single trigger as the entire caption. It does not make other pixels unconditional.
- **Scale** is the peak multiplier. Zero disables guidance. With the default schedule it starts at half strength, reaches full strength at 10% of optimizer updates, holds through 35%, then fades linearly to zero at 60%. Adjusting `fade_end` in (0, 1] scales all three boundaries proportionally. The schedule uses the resumed optimizer step.
- **Margin** is in spatial standard deviations. The defaults are starting values. **Blocks** takes unique zero-based joint block indices from 0 through 41. Choose blocks with trainable projections or trainable layers upstream so the term can reach the adapter.

### What gets optimized

On selected blocks the trainer computes scaled dot products of the rotated image queries with just the matching text keys. It averages over heads and the phrase tokens. The ordinary attention backend still performs the full forward. The extra computation requires no full attention matrix or second denoiser pass.

For one phrase and block, let `s` be the resulting spatial logit map, `m` the fractional coverage and `avg(s, m)` the coverage-weighted mean. The auxiliary term uses

```text
inside = avg(s, m)
reference = stop_gradient(mean(s))          # positive
reference = avg(s, 1 - m)                   # competitive
spread = max(stop_gradient(std(s)), 1e-4)
gap = (inside - reference) / spread
penalty = max(0, margin - gap)
```

The hinge is applied per phrase and block before averaging within an image. Unmatched examples contribute zero and remain in the batch denominator. Ordinary batches and sample-weighted packs use equal image weights. Token-weighted packs use each image's supervised token mass, including any ordinary painted mask weights. The trainer adds the scheduled mean penalty to the existing loss. No matching target or a finished fade bypasses auxiliary attention scoring. Changing keymasks or active settings affects resume identity.

### Reading a run

The startup line reports how many entries have usable masks. The log and the loss panel show the weighted `keymask` term, current `km_weight`, matched and skipped mask counts (`km_matched`, `km_skipped`) and mean achieved gap (`km_margin`). Counts refer to supplied, usable masks during active guidance. Images without masks add no skipped count. A successful match can have zero loss when the margin is already satisfied. The mean gap can also exceed the margin while individual blocks still need guidance.

### Paired LoRA test

Use the [control preset](../configs/moss-image-keymask-control-experimental.toml) and [positive preset](../configs/moss-image-keymask-positive-experimental.toml). Set the same local model components, latent dataset and output location in both. Only the run name and mode differ. Keep the same sidecars in both runs. The templates use shuffled tags with dropout, five cached caption variations, rank 16, seed 2026 and a checkpoint each epoch.

Pick a held-out set before training. Compare checkpoints at equal updates and equal elapsed time with identical prompts, sampler settings and seeds. Include the trigger alone, the trigger in a busy prompt, a changed context and a prompt omitting it. Track the earliest checkpoint that reliably produces the intended feature, how often it appears without the trigger, and whether other features sharing that region survive. Compare the ordinary loss separately from the added penalty. If you test competitive guidance, copy the positive preset and change only the mode and run name.

## Frozen New AAA profile

The local MOSS SFT probe used an RTX 4070, frozen INT8 storage with BF16 computation, eager SDPA, the configured Qwen text encoder and VSF3 VAE. The probe sampled 20 distinct solo examples at a nominal 512 resolution in aspect buckets, using seed 2026. Four examples each covered hats, glasses, animal ears, eye colors (red and blue) and hair colors (red, blue, black and white). Each image used the single tag and its full tag caption, with the same per-image noise at five sigma levels. This gave 200 frozen forwards over all 42 joint blocks and 24 heads. No weights were updated.

References are approximate. They use coarse hand-marked regions for accessories and one eye example, eye segmentations for the remaining eye examples, and head/hair segmentations restricted by reviewed boxes for hair. Small masks and neighboring face features can inflate or obscure the signal. These examples served for block selection, with no independent holdout.

For each map, **lift** is the mean spatial z-score inside the reference. Higher scores indicate stronger relative localization. The probe compares the training proxy with actual softmax probabilities over all image and text keys, computed in chunks. Both maps are averaged over heads and target tokens before spatial standardization. Pearson measures how closely the two normalized maps agree across cells. The ranking averages the two lifts per group, then takes the group mean minus 0.25 times the across-group standard deviation plus 0.1 times Pearson. This heuristic favors blocks that work across groups.

| Block | Ranking score | Sparse lift | Softmax lift | Pearson | Strongest sparse head |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 28 | 1.795 | 1.683 | 2.534 | 0.483 | 10 |
| 31 | 1.767 | 1.464 | 2.738 | 0.454 | 7 |
| 21 | 1.766 | 1.729 | 2.417 | 0.423 | 0 |
| 30 | 1.704 | 1.485 | 2.508 | 0.523 | 6 |

The selected blocks average all heads. The three-block mean across conditions was

| Condition | Sparse lift | Softmax lift |
| --- | ---: | ---: |
| Hats | 1.487 | 2.179 |
| Glasses | 1.943 | 2.151 |
| Animal ears | 0.974 | 0.811 |
| Eye colors | 2.552 | 6.543 |
| Hair colors | 1.172 | 1.130 |
| Single tag | 1.274 | 1.768 |
| Full tag caption | 1.977 | 3.358 |
| Sigma 0.15 | 1.299 | 2.127 |
| Sigma 0.35 | 1.668 | 2.923 |
| Sigma 0.55 | 1.848 | 3.221 |
| Sigma 0.75 | 1.955 | 3.178 |
| Sigma 0.95 | 1.358 | 1.366 |

**Most familiar tags already clear the default margin.** At 0.4, only 31/300 single-tag and 8/300 full-caption image × noise × block measurements were below threshold. A novel trigger may behave differently. The moderate map correlations also show that the sparse score is an imperfect proxy for softmax attention. No training speedup or improvement in image quality can be inferred from this probe.

### Frozen forward cost

One full-caption red hair example at sigma 0.55, batch size one, used two warmup rounds followed by nine timed rounds with alternating order. Predictions were bitwise identical in all modes. Median forward times including sparse target preparation were 340.8 ms off, 340.6 ms positive and 343.6 ms competitive. Peak allocated CUDA memory was about 5,720 MiB in each case. Small differences are within the scope of a single input and machine. Backward, compilation, optimizer work and training memory were outside this check.

[Aggregate results and per-head measurements](keymask-profile.json) contain no source images or captions. Each lift pair lists sparse then softmax. Arrays use zero-based block order unless explicitly ranked.

### Repeat the diagnostic

Set `CUDA_VISIBLE_DEVICES` to the intended GPU before launching. Run each stage in its own process with a local MOSS preset. The first stage reads flat image and tag pairs, checks available enrichment JSON, and writes crops, a manifest, latents and text states only in the specified output directory.

```powershell
python -m trainer.tools.profile_keymask prepare my-moss.toml --dataset "path/to/New AAA" --output .artifacts/my-probe
python -m trainer.tools.profile_keymask profile my-moss.toml --output .artifacts/my-probe
```

For each numbered crop, supply an aligned grayscale reference in that directory, for example `0.reference.png` for `0.png`. These are diagnostic references on prepared crops. Training keymasks instead use the original image frame and phrase filenames.

```powershell
python -m trainer.tools.profile_keymask report my-moss.toml --output .artifacts/my-probe
python -m trainer.tools.profile_keymask benchmark my-moss.toml --output .artifacts/my-probe
```

The report writes `results.json` and contact sheets per group. Columns show the crop, reference, single-tag sparse map, full-caption sparse map, full-caption softmax map and each selected block's full-caption sparse map. Blue indicates low scores and yellow high scores on a shared ±3 standard deviation scale. The benchmark writes `benchmark.json`. The output directory also contains local captions, images and tensors. Keep it private.
