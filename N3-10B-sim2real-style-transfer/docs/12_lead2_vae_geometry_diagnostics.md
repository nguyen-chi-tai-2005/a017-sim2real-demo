# Lead 2: diagnose VAE reconstruction and Hybrid image geometry

These outputs are archived in `outputs/archives/lead2_hybrid_geometry_diagnostics.zip`.
See the [archive index](../outputs/archives/README.md) to restore experiment paths.
Versioned [diagnostic results](../outputs/metrics/lead2_week2/geometry/SUMMARY.md)
are available without extracting the local image archive.

Output root: `outputs/lead2_hybrid_geometry_diagnostics/`. Source: the exact
same 32 FDA JPEGs and frozen 24-train/8-val GT used in the preceding Hybrid
pilot. No new test inference, test scoring, model, training, prompt, seed or
strength sweep is involved.

## Fixed comparison

1. Raw Sim and FDA beta 0.01 references.
2. FDA resize-only control: Lanczos down to 1240x368 and back to 1242x375,
   without any neural model.
3. FDA VAE round-trip (no UNet/ControlNet/denoising), using both posterior
   mode and CPU-generator seeded sample, under resize and pad geometry.
4. Existing Hybrid resize off/smoothstep, strength 0.20, seed 42, 20 configured
   steps (4 denoising steps), scale 0.85.
5. New Hybrid pad off/smoothstep with the same settings.

The VAE is the same SD1.5 `vae` subfolder and FP16 variant as the pipeline.
`VaeImageProcessor` implements the same normalization, default resize and
rounding. Latent scaling/unscaling is retained. Posterior mode is a deterministic
control; sample matches the pipeline's initial CPU-generator convention.

Padding replicates right/bottom edge pixels to the next multiple of 8
(1248x376). It never rescales source pixels or shifts the origin. The Canny map
is computed at original resolution and padded identically. Explicit pipeline
height/width are supplied, and unexpected output dimensions fail. Final output
is cropped without interpolation. The old resize mode remains the default so
previous runs are reproducible; the new CLI flag is `--geometry-mode pad`.

Changing geometry also changes the latent grid and sampled-noise layout; the
same seed does not imply identical per-pixel noise across shapes. This is a
comparison of full geometry policies, not a perfectly noise-matched isolation
of interpolation. VAE controls help distinguish reconstruction damage from the
additional changes observed after denoising; AP differences are not additive
causal decompositions.

## Commands

From the project directory; use fresh destinations when repeating:

```powershell
$src = 'outputs/lead2_hybrid_fda_s020'
$run = 'outputs/lead2_hybrid_geometry_diagnostics'
$raw = 'data/raw/TV3_delivery/data/processed/demo40'
.\.venv\Scripts\python.exe -m src.style_transfer.vae_diagnostics `
    --input-dir "$src/input_fda_trainval" --coco-gt "$src/trainval_gt.json" `
    --output-dir "$run/vae" --seed 42
.\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet `
    --sim-dir "$src/input_fda_trainval" --raw-sim-dir "$raw/images" `
    --coco-gt "$src/trainval_gt.json" --out-dir "$run/inference_pad" `
    --save-unprotected-dir "$run/cache_pad" --geometry-mode pad `
    --strength 0.20 --low-vram --seed 42
.\.venv\Scripts\python.exe -m src.style_transfer.protection_ablation `
    --sim-dir "$raw/images" --coco-gt "$src/trainval_gt.json" `
    --run-metadata "$run/inference_pad/run_metadata.json" --out-dir "$run/ablation_pad"
```

The generic evaluator accepts `--candidate NAME=DIR`, `--splits val train` and
`--select-from` for explicit selection eligibility. All geometry/VAE controls
are measured but excluded from deployment selection. Eligible candidates are
FDA and the four Hybrid variants. Raw remains the fallback unless val improves.
The full evaluated/eligible lists and checkpoint hash are in `metrics/protocol.json`.

## Completed results (09 December 2026)

All 32 images completed for each of five geometry/VAE controls and for the
padded Hybrid. All images were scored with the same YOLOv8m checkpoint,
thresholds and package environment as the raw/FDA/legacy-Hybrid references.

| Method | Train mAP50:95 | Train AP_small | Val mAP50:95 |
| --- | ---: | ---: | ---: |
| Raw Sim | 15.64 | 7.24 | 51.97 |
| FDA | 15.75 | 8.14 | 51.58 |
| Geometry resize only | 15.40 | 8.07 | 51.64 |
| VAE resize, mode | 16.22 | 6.48 | 51.03 |
| VAE resize, sample | 16.24 | 6.50 | 51.03 |
| VAE pad, mode | 15.68 | 8.86 | 52.35 |
| VAE pad, sample | 15.61 | 8.88 | 52.39 |
| Hybrid resize, off | 13.18 | 4.83 | 47.72 |
| Hybrid resize, protected | 12.74 | 4.18 | 47.74 |
| Hybrid pad, off | 14.86 | 6.87 | 48.79 |
| Hybrid pad, protected | 14.85 | 6.70 | 48.58 |

Findings bounded to this sample:

- Padding improves unprotected Hybrid val mAP by 1.07 points, train mAP by
  1.68 points and train AP_small by 2.04 points compared with legacy resize.
  Geometry handling is worth retaining as an explicit option, but this does
  not eliminate the gap to FDA or raw Sim.
- Resize alone does not explain the full failure: val mAP is 51.64 vs 51.58
  FDA. VAE reconstruction is not uniformly harmful to detector AP: padded
  reconstruction scores 52.35/52.39 on val. It is therefore unjustified to
  attribute the Hybrid failure solely to VAE compression.
- The padded Hybrid remains below the padded VAE sample control by 3.60 val
  points. Adding the configured denoising/ControlNet procedure is associated
  with further AP loss in this comparison, not evidence that every diffusion
  model is too weak. Geometry changes latent/noise layout, so these comparisons
  do not isolate one universal causal mechanism.
- Protection does not help the padded Hybrid here (val 48.58 vs 48.79 off;
  train recall 37.44 vs 40.53 off). Correct mask math does not imply AP gain.

FDA is the highest-val eligible style-transfer candidate (51.58) but remains
below raw Sim (51.97), so the deployment fallback remains raw. VAE-only controls
were excluded from selection before evaluation: their small val improvement is
an exploratory diagnostic result, not an independently validated new method.
**No test inference or test scoring was performed.** Keep this SD1.5 Hybrid as
an evaluated negative result for MVP rather than silently replacing its backbone
or tuning to test. Any later model/conditioning experiment needs a new protocol.

`vae_pixel_audit.json` records source/output hashes, MAE and PSNR; VAE pad has
slightly worse pixel PSNR than VAE resize despite better val AP. Pixel fidelity
and detector performance are different measurements. `run_summary.json` records
all pad/crop sizes and protected-pixel contracts. All 160 control PNG hashes and
96 padded-ablation PNG hashes were verified. `comparisons/` contains 32 six-column
galleries (FDA, resize-only, VAE resize, VAE pad, Hybrid resize, Hybrid pad).
Complete metrics and eligibility are in `metrics/SUMMARY.md` and
`metrics/protocol.json`; paired differences are in `paired_findings.json`.

## Verification and interpretation

41 repository tests passed, including exact pad/crop pixel recovery, no origin
shift, identical conditioning-map padding, border replication, mismatched-size
failure and exclusion of a diagnostic candidate from validation selection.
Ruff passed for the modified/new Python files.

This remains an exploratory small sample with car/truck GT only and one small
GT instance in val. The source FDA is the existing reference-pairing baseline,
not a new condition-matched dataset. Neither reconstruction quality nor passing
geometry tests guarantees detector improvement. Read full train/val results in
`metrics/SUMMARY.md`; retain negative results. Methodological/software references
for the broader work are recorded in `10_lead2_protection_pilot.md`.
