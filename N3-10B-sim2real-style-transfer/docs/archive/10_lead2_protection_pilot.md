# Lead 2: protection mask and paired CPU ablation

Old pilot/demo40 outputs are archived as ZIPs. See the
[archive index](../outputs/archives/README.md) to restore the paths mentioned below.
The [demo40 metric summary](../outputs/metrics/lead2_week2/demo40/SUMMARY.md) is
versioned separately and can be reviewed without extracting image archives.

Scope: Luong A, pretrained SD1.5 + ControlNet, no training. This is GT-assisted
blending on labeled Sim images, not an unlabeled deployment method.

## Mathematical contract

For decoded uint8 RGB arrays R (raw Sim) and S (generated), compute in float32:

`J = round(S + p * (R - S))`, with `0 <= p <= 1`.

This is the unique minimizer of `(1-p)*(J-S)^2 + p*(J-R)^2` per channel before
quantization. `J-R = (1-p)*(S-R)`. The formulas were checked with SymPy 1.14.0.
They bound pixel differences, not semantic distortion or detector error.

The smoothstep mask holds `p=0.65` inside rasterized eligible boxes. It tapers
outward using `1-3*t^2+2*t^3`, with radius `min(5, min(clipped_width,
clipped_height)/4)` pixels. Overlaps use maximum, never addition. Selection uses
source bbox area <=1024 px2 for all classes, or <=4096 px2 for canonical
pedestrian/rider/motorcycle/bicycle/light/sign. Medium cars are not covered.
The outward band can preserve background as well as the object; inspect it.
The radii and weight are engineering choices, not proven optimal parameters.

GT normalization is unchanged: Van->car, minimum side 4 px, categories 0..9.
Missing/ambiguous GT matches fail; explicit empty-GT images remain valid.
Input shapes must agree. Invalid coordinates and out-of-range alpha fail.

## Reproduce a fresh paired pilot

From the project directory in PowerShell (use a new output directory per run):

```powershell
foreach ($strength in '0.30','0.40') {
    .\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet `
        --sim-dir data/raw/TV3_delivery/data/processed/integration2/images `
        --coco-gt data/raw/TV3_delivery/data/processed/integration2/vkitti2_integration2_bdd10.json `
        --out-dir "outputs/protect_pilot/inference_s$strength" `
        --save-unprotected-dir "outputs/protect_pilot/cache_s$strength" `
        --strength $strength --low-vram --seed 42
    if ($LASTEXITCODE -ne 0) { throw 'Inference failed' }
    .\.venv\Scripts\python.exe -m src.style_transfer.protection_ablation `
        --sim-dir data/raw/TV3_delivery/data/processed/integration2/images `
        --coco-gt data/raw/TV3_delivery/data/processed/integration2/vkitti2_integration2_bdd10.json `
        --run-metadata "outputs/protect_pilot/inference_s$strength/run_metadata.json" `
        --out-dir "outputs/protect_pilot/ablation_s$strength"
    if ($LASTEXITCODE -ne 0) { throw 'CPU ablation failed' }
}
```

Each inference is reused for off/Gaussian/smoothstep variants. Variants are PNG,
and `output_manifest.json` preserves original image IDs and source names so
Lead 1's pre-labeler can resolve the PNG paths. Source inference metadata,
raw/generated/output SHA256 and per-image blending statistics are retained.
The Gaussian option reproduces the legacy mask, using the same round-to-nearest
output quantization as smoothstep; legacy code truncated output to uint8.

## Completed fresh GPU pilot (09 December 2026)

Model downloads subsequently completed. Both strengths ran successfully on both
integration images on RTX 4050 Laptop; all off/Gaussian/smoothstep outputs were
derived from the same fresh lossless PNG for each strength. See
`outputs/lead2_protection_pilot/pilot_summary.json` and `ablation_s0.30/`,
`ablation_s0.40/` for source hashes, variants and comparison galleries.

| Strength | Mean inference time | Peak PyTorch allocated VRAM | Smoothstep CPU blending |
| --- | --- | --- | --- |
| 0.30 | 5.270 s/image | 2814 MiB | 19.5 ms/image |
| 0.40 | 6.951 s/image | 2814 MiB | 18.6 ms/image |

Inference time excludes model download/load, cache encoding and variant export.
These are two-image pilot timings including warm-up effects, not a throughput
benchmark. Each image again has 29 protected boxes. Minimum mean raw weight
within eligible bboxes is 0.650 vs 0.529 for Gaussian; zero pixel changes occur
outside mask support, and max rounding error is 0.5 for all four fresh outputs.
The mask affects about 1.38% and 1.45% of the two images. This does not establish
an AP improvement. No detector evaluation has been run on these new outputs.

An additional direct CLI run with `--protect-small --strength 0.40 --max-images 1`
also completed and logged all 29 protected boxes (24 ms blending). Its decoded
JPEG exactly matched the CPU-ablation output after applying the same JPEG
encoding (`direct_runner_check.json`: max channel difference 0).

The pipeline output was observed at 1240x368 before restoring 1242x375, matching
the runner's existing Lanczos restoration. Matching final dimensions does not
prove all generated structures align with GT; retain visual/metric review.

## Full demo40 run and evaluation

The full run is stored separately at `outputs/lead2_demo40/`: 40 images at each
strength 0.30 and 0.40, with off/Gaussian/smoothstep PNG variants. Frozen GT is
normalized to 451 boxes (Van->car, minimum side 4 px), retaining the empty-GT
image. Each variant has `output_manifest.json` mapping PNGs to source image IDs.

Reproduce generation with the commands above, substituting `demo40` for
`integration2` in source image/GT paths, and `outputs/lead2_demo40` for the output
root. Once all variants exist, run:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.lead2_ablation `
    --run-root outputs/lead2_demo40 --device cuda:0
```

Evaluation uses the same verified YOLOv8m checkpoint SHA256 as Lead 1, conf=0.25,
NMS IoU=0.60 and imgsz=640 for raw Sim and all six stylized candidates. Raw
predictions are rerun in the current library environment rather than mixing
previous scores with new predictions. The recorded package versions matter:
preprocessing changes can alter scores even with identical checkpoint bytes.

The selection rule is fixed in `metrics/protocol.json`: maximize validation
mAP50:95; ties prefer off, then Gaussian, then smoothstep, and lower strength.
Keep raw Sim as the deployment fallback unless validation strictly improves.
The selection is written before any test metrics are computed. All test
candidates are reported for transparency; they do not change that selection.
This is exploratory: prior baseline test scores have already been seen, val
has only one small GT box, and the dataset contains only car/truck GT.

Read `outputs/lead2_demo40/metrics/SUMMARY.md` for results, `selection.json` for
the decision, and the individual JSON/Markdown files for each split. Every
pre-label sidecar is checked for checkpoint/threshold consistency and complete
processing of all 40 images.

### Completed demo40 results (09 December 2026)

80/80 inference images and 240/240 paired variant PNGs completed. Each strength
protects 242 small boxes across 23 images; 17 images have no eligible boxes and
are left unchanged by protection. Both 40-image pixel audits passed. All output
hashes/manifests were checked (`output_integrity.json`). Peak allocated VRAM was
2814 MiB. Mean inference was 5.506 s/image at 0.30 and 5.242 s/image at 0.40;
these single-run timings include warm-up and system-load variation, so they do
not show that higher strength is faster. Smoothstep averaged about 10.5 ms/image
on CPU. Inference totals were 220.238 s and 209.673 s, excluding model loading.

All-40 descriptive results (not used for selection):

| Method | mAP50:95 | AP_small | Recall at conf .40 / IoU .50 |
| --- | ---: | ---: | ---: |
| Raw Sim | 20.59 | 6.13 | 38.80 |
| 0.30 off | 17.61 | 4.98 | 35.70 |
| 0.30 Gaussian | 17.63 | 4.78 | 35.48 |
| 0.30 smoothstep | 17.87 | 5.49 | 35.70 |
| 0.40 off | 16.99 | 4.06 | 35.25 |
| 0.40 Gaussian | 17.17 | 4.53 | 35.03 |
| 0.40 smoothstep | 17.43 | 4.98 | 35.25 |

Validation selected **0.30 off** among stylized candidates (45.30 mAP; Gaussian
ties and loses the predefined simplicity tie-break). Smoothstep at 0.30 scores
45.28; raw Sim scores 51.97. Therefore the recorded deployment fallback is **raw
Sim**, not a claim of successful improvement. Val has just 1 small GT box and
all configurations score 0 AP_small there, limiting selection for small objects.

On test, the val-selected 0.30 off scores 38.96 vs 50.45 raw. Smoothstep at 0.30
scores 39.05, but AP_small is 5.04 vs 5.06 off and recall 25.40 vs 26.98 off.
Thus aggregate improvements do not imply consistent improvement on new scenes.
At 0.40 smoothstep also lowers test recall vs off (24.34 vs 25.93).

Conclusion within this exploratory sample: the new mask works as designed and
partially reduces diffusion damage on aggregate, but does not establish a
better final pre-label pipeline. Do not tune further on test. Retain this
negative result for MVP; investigate the style-generation step on train/val
(e.g. the separately planned Hybrid FDA branch) before claiming domain benefits.
Detailed paired effects are in `metrics/protection_effect_vs_off.json`.

## Verification

`python -m pytest -q tests/test_instance_protect.py` checks tiny boxes, support,
overlap order/duplicates, clipping, alpha endpoints, quantization bounds,
empty/missing/ambiguous GT, shape mismatches and a lossless end-to-end CPU run.
The symbolic check artifact is `outputs/lead2_protection_pilot/symbolic_checks.json`.
Full repository verification after installing the already-required SciPy dependency:
36 tests passed; Ruff passed for all four changed/new Python files.
After adding the demo40 evaluation driver, 37 tests passed; Ruff passed for all
six changed/new Python files. The additional test verifies manifest completeness,
validation selection before test scoring, and distinct reports for both strengths.

Assistance: scientific-brainstorming for comparing candidate masks,
scientific-critical-thinking for separating pixel guarantees from AP claims,
and sympy for the algebraic verification. No optimality claim beyond the stated
quadratic objective is made.

Methodology/software reference (metadata verified against arXiv, 09 December 2026):
Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.*
[arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065), current record v2.
