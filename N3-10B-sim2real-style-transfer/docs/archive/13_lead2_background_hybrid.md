# Lead 2: preserve FDA objects, use diffusion only for background

Output root: `outputs/lead2_background_hybrid/`.
Versioned [metric evidence](../outputs/metrics/lead2_week2/background/SUMMARY.md)
is available independently of the generated local images.

Final results remain unpacked. The earlier FDA and geometry source runs used by
the reproduction commands are now ZIP archives; restore them following the
[archive index](../outputs/archives/README.md) before rerunning composition.

## Method and fixed scope

This is a CPU-only composition experiment using existing images, not new
diffusion inference or training. The reference is the exact FDA beta 0.01 image;
the background is the cached padded SD1.5 + ControlNet output at strength 0.20,
seed 42. Only the existing 24 train + 8 val images are processed.

For FDA image F, generated Hybrid H and mask M:

`J = round(H + M * (F - H))`.

M=1 throughout every rasterized normalized GT bbox (all sizes/classes), M=0
outside all bboxes plus transition bands, and outward smoothstep interpolation
is used in between. Radius is `min(5, min(clipped width,height)/4)` pixels;
overlaps use maximum. Thus the object core is exactly FDA and the outside
background exactly Hybrid before any image encoding. Export is lossless PNG.

The small-object protection implementation is reused with a new opt-in
`protect_all` scope and reference weight 1. The previous defaults and previous
experiments are unchanged. The explicit `blend_background_only` wrapper is
available to prevent accidental use of the old 65% raw-Sim blending policy.
The legacy audit key `raw_weight_target` refers to reference weight; in this
experiment the protocol and source hashes identify that reference as FDA.

This changes both protection scope and reference/weight relative to the earlier
small-raw-Sim blending method. The observed method difference cannot identify
which component alone caused a score change.

## Reproduce

Run from the project directory, using fresh output directories when repeating:

```powershell
$src = 'outputs/lead2_hybrid_fda_s020'
$pad = 'outputs/lead2_hybrid_geometry_diagnostics'
$run = 'outputs/lead2_background_hybrid'
.\.venv\Scripts\python.exe -m src.style_transfer.background_hybrid `
    --fda-dir "$src/input_fda_trainval" --hybrid-dir "$pad/ablation_pad/off" `
    --coco-gt "$src/trainval_gt.json" --out-dir $run
.\.venv\Scripts\python.exe -m src.evaluation.lead2_ablation `
    --run-root $run --sim-dir data/raw/TV3_delivery/data/processed/demo40 `
    --coco-gt "$src/trainval_gt.json" --splits val train --device cuda:0 `
    --candidate "fda=$src/input_fda_trainval" `
    --candidate "hybrid_pad_off=$pad/ablation_pad/off" `
    --candidate "hybrid_small_raw=$pad/ablation_pad/smoothstep" `
    --candidate "hybrid_background=$run/images"
```

Source/generated IDs must match GT exactly once. Image dimensions must agree.
GT uses the existing Van->car, minimum 4 px side, canonical 0..9 policy and
retains the empty-GT val image. All evaluated candidates use the same verified
YOLOv8m checkpoint, package environment, conf=0.25, NMS IoU=0.60, imgsz=640;
recall/retention use conf=0.40 and IoU=0.50/0.75.

## Completed results (09 December 2026)

All 32 images and 262 normalized GT bboxes completed. Every bbox core matched
FDA exactly; outside mask support pixels matched generated Hybrid exactly.
All 32 output hashes passed. Mean mask support was 11.27% of image area (this
includes transition bands, not just objects). Mean CPU composition was 17.8
ms/image in this single run; image export and gallery rendering are excluded.

| Method | Train mAP50:95 | Train AP_small | Train recall | Val mAP50:95 | Val recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Sim | 15.64 | 7.24 | 41.85 | 51.97 | 91.43 |
| FDA | 15.75 | 8.14 | 42.29 | 51.58 | 91.43 |
| Padded Hybrid, off | 14.86 | 6.87 | 40.53 | 48.79 | 91.43 |
| Padded Hybrid, small raw protection | 14.85 | 6.70 | 37.44 | 48.58 | 91.43 |
| FDA objects + Hybrid background | 15.90 | 8.72 | 41.41 | 51.53 | 91.43 |

The new composition recovers 2.74 val mAP points vs unprotected padded Hybrid
and is 0.05 points below FDA and 0.44 below raw Sim. It raises train AP_small
vs FDA by 0.58, but train recall is 0.88 points lower; improvement is not uniform.
Val has one small GT box and only eight images/one scene, so a 0.05-point
difference is not evidence of a statistically established superiority/inferiority.

The fixed acceptance rule in `protocol.json` requires val mAP >= FDA and recall
>= FDA, plus visual review. Recall passes but mAP does not, so the run does not
pass that numerical gate. `acceptance.json` records this without changing the
threshold after seeing results. The evaluator keeps raw as fallback and FDA as
the highest-val stylized candidate. **No test inference or scoring was done.**

## Interpretation and artifacts

This is GT-assisted background stylization, not conversion of object appearance
by diffusion and not an unlabeled deployment method. Boxes also preserve some
background; their masks are not instance segmentation. Unlabeled objects and
surrounding context can still change predictions despite exact core pixels.
The inherited FDA colors and remaining seams require visual review; detector
AP does not establish increased realism. The experiment is close to FDA on
val, but does not establish a better overall Sim2Real pipeline.

- `metrics/SUMMARY.md`: train/val comparisons; individual JSON files keep counts.
- `acceptance.json`: acceptance checks and no-test decision.
- `run_summary.json`: all source/output hashes, bbox/mask audits and timings.
- `images/`: 32 PNGs and `output_manifest.json`.
- `comparisons/`: FDA / unprotected Hybrid / new background-only composition.

The synthetic mask test includes small and large boxes, exact preservation,
unchanged outside pixels, annotation order/duplicate invariance and empty GT.
See `10_lead2_protection_pilot.md` for mathematical and methodological/software
references and `12_lead2_vae_geometry_diagnostics.md` for the padded source run.
