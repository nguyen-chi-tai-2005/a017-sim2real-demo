# Lead 2 Week 2: compact experiment evidence

This directory contains text/JSON evidence for review without local image ZIPs
or model checkpoints. See [handoff status](../../../docs/15_lead2_week2_handoff.md)
for remaining delivery/acceptance work. No final model improvement is claimed.

| Folder | Summary | Detailed evidence |
| --- | --- | --- |
| `demo40` | [ControlNet 0.30/0.40](demo40/SUMMARY.md) | all split results in `summary.json`; includes original test evaluation |
| `hybrid_fda` | [First Hybrid](hybrid_fda/SUMMARY.md) | fixed FDA beta 0.01 + strength 0.20, train/val only |
| `geometry` | [VAE/pad diagnostics](geometry/SUMMARY.md) | diagnostic eligibility recorded separately from method selection |
| `background` | [FDA objects + diffusion background](background/SUMMARY.md) | acceptance checks in `acceptance.json`, train/val only |
| `lora` | [Actual fine-tuning comparison](lora/SUMMARY.md) | training audit, adapter identity and corrected KID |

Each `summary.json` preserves the team's evaluator reports (before/after/deltas,
per-class coverage, GT counts, sidecar/integrity metadata). `protocol.json` and
`selection.json` retain fixed settings and validation-only choices. Original
image folders in those metadata are historical local paths, not files in Git.

LoRA evidence includes 128 BDD train + 32 group-held-out internal validation
images, 64 optimizer updates, verified resume and unchanged frozen base digest.
`data_index.json` is a provenance copy with pinned mirror revision and image
checksums; its filenames are relative to the stated data root. It is not a
replacement input for the trainer's dataset manifest. No source images are here.

Important results: background-only Hybrid val mAP 51.53 vs FDA 51.58/raw 51.97;
LoRA val mAP 49.04 vs paired pretrained 49.82. Corrected KID x1000 is 71.27 vs
70.41 pretrained (lower is better), using 32 unique images per set. Denoising
loss reduction is not proof of better Sim2Real output. Small samples and reused
validation preclude final/general superiority claims.
