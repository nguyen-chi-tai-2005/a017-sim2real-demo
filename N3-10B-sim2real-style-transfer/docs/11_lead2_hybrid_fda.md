# Lead 2: Hybrid FDA to ControlNet, train/validation pilot

This experiment's outputs are archived in `outputs/archives/lead2_hybrid_fda_s020.zip`.
See the [archive index](../outputs/archives/README.md) before opening/reusing its paths.
Versioned [train/val evidence](../outputs/metrics/lead2_week2/hybrid_fda/SUMMARY.md)
is available without the local archive.

Run root: `outputs/lead2_hybrid_fda_s020/`.

This experiment feeds actual FDA-stylized images to SD1.5 + ControlNet Canny,
then compares no protection with smoothstep protection from original raw Sim.
Weights are pretrained; there is no LoRA or other training.

## Source and fixed protocol

- FDA: the existing team `outputs/fda_tv3_demo40_b001/`, beta 0.01, generated
  using the daytime BDD100K reference set documented in
  `data/splits/bdd100k_fda_ref40_manifest.json`.
- This is the existing reference-pairing baseline, **not** a new condition-matched
  FDA run. A future condition-matched data package is a separate experiment.
- All 40 original FDA output hashes and raw Sim input hashes were verified
  against its source manifest before preparing inputs.
- Only 24 train + 8 val images are selected from the frozen TV3 scene split.
  Test images are excluded from this pilot GT and from GPU input.
- Strength 0.20, configured 20 steps (4 actual img2img steps), seed 42,
  ControlNet scale 0.85, default fixed prompt, CPU offload on RTX 4050 Laptop.
- Canny is extracted from FDA input, as in the existing Hybrid runner. The
  original raw Sim is separately supplied for protection.
- Each fresh lossless diffusion image is shared by all CPU protection variants.
  The legacy Gaussian variant is exported for completeness, but the fixed
  candidate comparison is raw / FDA / Hybrid off / Hybrid smoothstep.

The stage protocol is saved before inference in `protocol.json`. Advance Hybrid
to test only if validation mAP strictly exceeds both FDA and raw Sim. Do not use
the test split to find a favorable strength or protection configuration.

## Run again

Use fresh output/cache/ablation and metrics destinations. Prepared source inputs
are `input_fda_trainval/` and `trainval_gt.json`; original datasets stay unchanged.

```powershell
$run = 'outputs/lead2_hybrid_fda_s020'
$raw = 'data/raw/TV3_delivery/data/processed/demo40'
.\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet `
    --sim-dir "$run/input_fda_trainval" --raw-sim-dir "$raw/images" `
    --coco-gt "$run/trainval_gt.json" --out-dir "$run/inference" `
    --save-unprotected-dir "$run/cache" --strength 0.20 --low-vram --seed 42
.\.venv\Scripts\python.exe -m src.style_transfer.protection_ablation `
    --sim-dir "$raw/images" --coco-gt "$run/trainval_gt.json" `
    --run-metadata "$run/inference/run_metadata.json" --out-dir "$run/ablation"
.\.venv\Scripts\python.exe -m src.evaluation.lead2_ablation `
    --run-root $run --sim-dir $raw --coco-gt "$run/trainval_gt.json" `
    --candidate "fda=$run/input_fda_trainval" `
    --candidate "hybrid_off=$run/ablation/off" `
    --candidate "hybrid_smoothstep=$run/ablation/smoothstep" `
    --splits val train --device cuda:0
```

YOLOv8m uses the same verified checkpoint as the previous ablation. All four
candidates are inferred in the same environment, conf 0.25, NMS IoU 0.60,
imgsz 640. Retention/recall use conf 0.40 and IoU 0.50/0.75. GT normalization
remains Van->car, minimum side 4 px, IDs 0..9, retaining empty-GT images.

The evaluation driver supports custom candidate directories and split subsets,
with deterministic candidate-order tie-breaking. It writes val selection before
any later requested split metrics. Raw remains the fallback without a strict
val improvement. This path is covered by the synthetic end-to-end driver test.

## Completed results (09 December 2026)

All 32 train/val images completed. Results use the same current detector run for
raw/FDA/Hybrid, not a mix of old and new baseline scores.

| Method | Train mAP50:95 | Train AP_small | Val mAP50:95 | Val recall |
| --- | ---: | ---: | ---: | ---: |
| Raw Sim | 15.64 | 7.24 | 51.97 | 91.43 |
| FDA beta 0.01 | 15.75 | 8.14 | 51.58 | 91.43 |
| Hybrid 0.20, off | 13.18 | 4.83 | 47.72 | 91.43 |
| Hybrid 0.20, smoothstep | 12.74 | 4.18 | 47.74 | 91.43 |

Validation selects FDA among stylized candidates, but it does not strictly beat
raw Sim, so the recorded deployment fallback is raw. Hybrid fails the advance
rule against both FDA and raw. **No test inference or test scoring was done.**
Do not generalize this failure to all Hybrid methods or all models: only this
fixed pretrained SD1.5/Canny, beta 0.01, strength 0.20 setup and this small source
package were tested. The result does not support deploying this configuration
or claiming that protection improves Hybrid on unseen scenes.

Artifacts:

Inference averaged 3.769 s/image (120.594 s total, excluding model load), peak
allocated VRAM was 2814 MiB, and smoothstep blending averaged 9.0 ms/image on
CPU. These are single-run timings. All 32 input FDA/raw-source hashes, all 96
variant PNG hashes and the 32 smoothstep pixel contracts were checked.

- `metrics/SUMMARY.md`: complete train/val results.
- `metrics/protocol.json`, `metrics/selection.json`: fixed rules, checkpoint
  hash, library versions and validation-only selection.
- `comparisons/`: raw / FDA / Hybrid off / Hybrid protected, same image per row.
- `run_summary.json`: runtime, pixel audits and explicit no-test decision.
- `ablation/`: lossless variant images, manifests, hashes and box statistics.

## Interpretation limits

This is an exploratory small scene-split pilot, with car/truck GT only. Val has
one small GT object and one scene, so it cannot establish general small-object
performance. Source FDA images are previously encoded JPEG; comparisons share
those exact decoded inputs. The raw-Sim protection is GT-assisted, not an
unlabeled inference capability. A train improvement alone does not justify
advancing to test or claiming domain adaptation success.

See `10_lead2_protection_pilot.md` for the mask's mathematical contract,
verification and methodological/software references. The current experiment
changes the diffusion input; it does not prove the pretrained weights learned
BDD100K.
