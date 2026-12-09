# Lead 2: Week 2 handoff for Lead 1

## Reviewable deliverables

Code, tests and compact experiment evidence are versioned. Large generated
images, datasets, adapters, optimizer checkpoints and local ZIPs are not in Git,
following the team workflow. Current local images/adapters are not yet uploaded
to a shared delivery location; do not treat this commit as confirmation that
Lead 1 has received or accepted the binary artifacts.

Canonical review bundle: [`outputs/metrics/lead2_week2`](../outputs/metrics/lead2_week2/README.md).

| Stage | Evidence | Status |
| --- | --- | --- |
| MVP demo40, strengths 0.30/0.40, seed 42 | `demo40/` | 80 inference outputs, 240 paired variants; fixed-detector scores on all splits |
| FDA-to-ControlNet, strength 0.20 | `hybrid_fda/` | 24 train + 8 val; no new test evaluation |
| VAE/geometry diagnostic | `geometry/` | Same 32 images; pad/crop tested; no new test |
| FDA objects + diffusion background | `background/` | 32 images, 262 protected boxes, strict core/outside pixel checks |
| Actual BDD100K UNet LoRA | `lora/` | 128 real train + 32 held-out real validation, 64 optimizer updates, resume verified |

## Findings and boundaries

- Background-only Hybrid recovers val mAP to 51.53, close to FDA 51.58 and raw
  Sim 51.97. It preserves object pixels from FDA and does not prove full-object
  photorealistic translation. It misses the predefined FDA mAP gate by 0.05 pp.
- LoRA training lowers held-out denoising MSE from 0.22610 to 0.22297, with
  unchanged frozen-base parameter digest and changed adapter digest. It does
  not improve paired output metrics: Sim val mAP 49.04 vs pretrained 49.82;
  corrected KID x1000 71.27 vs 70.41 (lower is better).
- Corrected KID uses 32 unique files per set, fixing Windows case-insensitive
  extension-glob duplication. Real validation is also used for checkpoint
  selection; these KID results are exploratory, not final independent tests.
- BDD training comes from a pinned research mirror, not the team Drive. Source
  split is train for both optimization and internal holdout. Filename-prefix
  grouping and brightness filtering are proxies, not verified session/weather.
- Current Sim GT is car/truck only. Val contains 8 images/one scene and one
  small GT box. Do not report these experiments as validation of all 10 classes.

## Code and reproduction

- `src/style_transfer/instance_protect.py`: bounded smoothstep/legacy masks;
  opt-in all-box FDA preservation for background-only composition.
- `diffusion_controlnet.py`: strict GT lookup, explicit pad/crop, lossless cache
  manifests, provenance and offline safetensors LoRA loading.
- `protection_ablation.py`, `background_hybrid.py`, `vae_diagnostics.py`:
  reproducible composition/diagnostic CLIs.
- `src/data/prepare_bdd_lora.py`: bounded SHA-verified train-mirror subset.
- `src/style_transfer/lora_finetune.py`: cached frozen components, AMP LoRA,
  optimizer/RNG resume, adapter export and frozen-weight audit.
- `src/evaluation/lead2_ablation.py`, `realism_kid.py`: use Lead 1's existing
  evaluator and integrity checks; custom candidates, validation-only selection,
  and unique-path Clean-FID KID.

Commands and limitations are in docs 10-14. New composition PNG filenames are
linked to original COCO IDs via `output_manifest.json`; pre-labeling must use
that manifest rather than assume the source JPG extension is unchanged. Agree
this adapter contract with Lead 1/TV4 before tools that require literal original
filenames consume these outputs.

## Local binary artifacts and pending acceptance

- MVP images: `outputs/archives/lead2_demo40.zip` (restore using the archive index).
- Current background images: `outputs/lead2_background_hybrid/images/`.
- Adapter: `outputs/lead2_lora_pilot/best_adapter/pytorch_lora_weights.safetensors`.
- Resume: `outputs/lead2_lora_pilot/checkpoints/step_000064/`.

Still pending: share the agreed image/adapter bundle outside Git, Lead 1's
independent rerun/review, true condition-matched FDA inputs from TV4, expanded
multi-class Sim evaluation, and a final selected-config test decision. LoRA is
an extra pilot, not a replacement for the MVP handoff. No positive performance
claim or main-branch merge is implied by this feature-branch commit.

Validation before handoff: 47 pytest tests and Ruff for changed Python files.
Model/image hashes and archived ZIP CRCs were checked during their respective
runs; cleanup/archive operations did not launch more training or tests.
