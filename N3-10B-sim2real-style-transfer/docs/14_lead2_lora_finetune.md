# Lead 2: actual BDD100K LoRA fine-tuning pilot

Versioned [paired metric evidence](../outputs/metrics/lead2_week2/lora/SUMMARY.md)
and training/KID JSON are in `outputs/metrics/lead2_week2/lora/`. Source images,
adapters and optimizer state remain local, outside Git.

Run: `outputs/lead2_lora_pilot/`. This run performs backpropagation and AdamW
updates to SD1.5 UNet LoRA weights. It is not the earlier inference/blending-only
work. Text encoder, VAE, pretrained UNet weights and ControlNet remain frozen.

## Data and split provenance

The known Drive folder was a val folder, not an accessible train listing.
The pilot therefore downloaded a bounded subset from the public research mirror
[karthik789338/BDD100K-Images](https://huggingface.co/datasets/karthik789338/BDD100K-Images),
revision `8f6ba5d675567ca3a98c50947bdd83524c4749f8`, under `images/100k/train/train_001`.
Each image was verified against the mirror's LFS SHA256, then recorded locally
in `data/raw/bdd100k_lora_pilot/manifest.json`. It is a mirror, not the original
hosting server. Consult the original BDD100K terms; source images stay outside Git.

- 128 train images, 112 conservative filename-prefix groups.
- 32 internal validation images, 28 groups; no group/SHA overlap with train.
- Both originate from the dataset's **train** split. No official val/test image
  is used to update weights. Known earlier real-evaluation hashes/groups are excluded.
- The first filename component defines a conservative group proxy, not a
  verified geographic/session identifier. Do not claim complete independence.
- Selection is SHA-seeded order within the first bounded shard, filtered by
  mean RGB 75..220. Brightness is a heuristic, not verified daytime/weather.
  The data are not representative of all BDD100K conditions.
- Caption is fixed: `dashcam photograph of a road driving scene, natural camera
  colors, realistic texture, BDD100K style`.

The inspected training contact sheet is `training_contact_sheet.png` in the run
root. It includes real urban/highway, overcast and windshield/dashboard imagery;
this is not a strictly condition-matched clear-day subset.

## Training implementation

Native PyTorch loop following the UNet attention-LoRA approach described in
[Diffusers' official LoRA guide](https://huggingface.co/docs/diffusers/training/lora).
There is no Lightning dependency or remote training service in this pilot.

- Base: `runwayml/stable-diffusion-v1-5`, cached revision
  `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
- UNet attention targets: `to_q`, `to_k`, `to_v`, `to_out.0`; rank/alpha 4.
- 797,184 trainable parameters; pretrained base parameters are not optimized.
- Full scene fit at 512x288, preserving the source 1280x720 aspect ratio.
- Frozen VAE posterior-mode latent cache and fixed text embedding; no VAE/text
  gradients. This deliberate cache choice is recorded in cache identity.
- Batch 1, accumulation 2, AdamW LR 1e-4 constant, gradient clipping 1.0.
- FP16 autocast, FP32 LoRA weights/MSE, gradient checkpointing and AMP scaling.
- Uniform diffusion timesteps and epsilon MSE (v-prediction supported if a future
  base requires it). This is a style adaptation objective without paired Sim/Real.

The complete diffusion denoising MSE is `mean((predicted_noise - target_noise)^2)`.
Only adapter parameters are given to the optimizer. Cache and resume identities
include dataset bytes, model revision, resolution, seed, rank and accumulation.
Checkpoints save adapter, optimizer, AMP scaler, step/data cursor and CPU/CUDA
RNG states. Loading the local training state uses `weights_only=True`.

## Completed optimizer run

An 8-step bounded run first verified gradients/memory, then resumed from
`checkpoints/step_000008` to 64 optimizer updates (128 image exposures, one epoch).
The resumed fixed-noise validation loss at step 8 exactly matched the saved
0.22464138484792784 before continuing. No AMP optimizer steps were skipped.

| Measurement | Result |
| --- | --- |
| Base fixed-noise validation denoising MSE | 0.2261018251 |
| Step 8 | 0.2246413848 |
| Step 64 (best trained checkpoint) | 0.2229714676 |
| Peak PyTorch allocated training VRAM | 1818.4 MiB |
| Adapter file size | 3,226,184 bytes |
| Frozen base SHA256 before/after | Identical |
| LoRA parameter digest before/after | Changed in both training segments |

`training_summary.json`, `segments/step_000008_summary.json` and
`train_log.jsonl` retain the evidence. Selection uses fixed-noise denoising loss
on the 32 held-out BDD images, not Sim mAP or image aesthetics. A lower MSE alone
does not establish increased realism, label preservation or domain adaptation.

The exported inference adapter is:

`outputs/lead2_lora_pilot/best_adapter/pytorch_lora_weights.safetensors`

This is a small one-epoch pilot, not a final optimized style model. In particular,
the objective has no semantic/cycle loss, and ControlNet is used only at inference.

## Reproduce / resume

From the project directory; use fresh output paths for a new experiment:

```powershell
.\.venv\Scripts\python.exe -m src.data.prepare_bdd_lora `
    --out-dir data/raw/bdd100k_lora_pilot --train-count 128 --val-count 32 `
    --revision 8f6ba5d675567ca3a98c50947bdd83524c4749f8
.\.venv\Scripts\python.exe -m src.style_transfer.lora_finetune `
    --manifest data/raw/bdd100k_lora_pilot/manifest.json `
    --output-dir outputs/lead2_lora_pilot --max-steps 8 --checkpoint-every 4
.\.venv\Scripts\python.exe -m src.style_transfer.lora_finetune `
    --manifest data/raw/bdd100k_lora_pilot/manifest.json `
    --output-dir outputs/lead2_lora_pilot --max-steps 64 --checkpoint-every 16 `
    --resume outputs/lead2_lora_pilot/checkpoints/step_000008
```

Without `--revision`, preparation resolves the mirror's current revision; exact
replay uses the saved revision and checksums. For further training, specify a
larger target step and resume from step 64. Do not silently change dataset,
resolution, rank, accumulation or seed while resuming.

## Paired inference and realism assessment

`comparison/` contains a new paired evaluation on 24 Sim train + 8 Sim val images.
Both pretrained and LoRA models receive the same raw Sim, fixed training-caption
prompt, seed 42, Canny ControlNet scale 0.85, strength 0.20, 20 configured steps,
and pad/crop geometry. There is no FDA input or bbox copying/blending, so the
comparison measures the adapter's contribution. It must not be directly mixed
with earlier runs using a different prompt/input configuration.

Lossless PNG caches now carry `output_manifest.json` for the team's pre-labeler.
The same verified YOLOv8m checkpoint/settings are used for raw/pretrained/LoRA.
No Sim test image is inferred or scored.

Realism is assessed exploratorily with Clean-FID Inception KID against the 32
group-held-out BDD references. Use identical seeded subset draws and resizing
for both methods; save embeddings for audit. These real references were used
for denoising-checkpoint selection, so this is not an independent final test.
Small sample size, correlated Sim frames, camera geometry/aspect ratio and
compression all limit interpretation. KID does not measure bbox validity or
prove that cars look realistic; visual review remains separate.

Implementation reference: [Clean-FID](https://github.com/GaParmar/clean-fid).
No generated image or model is uploaded/published by these scripts.

## Completed paired-output assessment

The adapter was successfully reloaded offline with an explicit
`weight_name=pytorch_lora_weights.safetensors`; its file SHA256 is
`00066f8e7d3e6cc1d6697524b525491b46c398c9937cfbe1b7e1aebdc4114361`.
The loader accepts a local safetensors file, a directory with the standard
filename, or a directory containing one unambiguous safetensors file, and
records filename/hash in inference metadata.

All 32 paired pretrained/LoRA PNGs completed and were checked for shape, IDs,
source hashes and adapter identity. There is no bbox copying; this is a
full-image learned-adapter comparison.

| Method | Sim train mAP50:95 | Train AP_small | Sim val mAP50:95 | Val recall |
| --- | ---: | ---: | ---: | ---: |
| Raw Sim | 15.64 | 7.24 | 51.97 | 91.43 |
| Pretrained, same new prompt | 14.08 | 7.44 | 49.82 | 88.57 |
| LoRA step 64 | 13.04 | 6.90 | 49.04 | 91.43 |

Clean-FID Inception KID vs the same 32 internal BDD validation references
(100 identical seeded subset draws, subset size 16; lower is better):

| Method | KID | KID x1000 |
| --- | ---: | ---: |
| Raw Sim | 0.0770040 | 77.00 |
| Pretrained | 0.0704059 | 70.41 |
| LoRA step 64 | 0.0712663 | 71.27 |

Audit correction: Clean-FID 0.1.35's folder extension glob duplicated image paths
on Windows, initially counting 64 files instead of 32. The corrected wrapper
supplies an explicit case-insensitively deduplicated path list to
`get_files_features`, checks feature counts, and recomputes scores with 32 unique
images per set. The superseded invalid run was removed during workspace cleanup;
only corrected scores are retained. A regression test covers
uppercase/mixed-case extensions and metadata-file exclusion.

Observed pilot conclusion: LoRA optimization/resume work and held-out denoising
MSE decreases, but this one-epoch adapter does not improve KID or mAP over the
paired pretrained baseline. Val recall increases, illustrating that metrics
need not improve together. Both generated methods have lower KID than raw Sim
here; this does not prove an independent real-world detection benefit or that
the LoRA contribution helps. No significance claim is made. Retain the adapter
for reproducibility, not as the selected production model. No test inference,
test scoring or downstream detector training was performed.

Artifacts:

- `training_summary.json`, `train_log.jsonl`, `validation_log.jsonl`: optimization.
- `best_adapter/`: safetensors adapter and `adapter_metadata.json`.
- `comparison/metrics/SUMMARY.md`: fixed-detector train/val comparisons.
- `comparison/realism/kid_summary.json`: reference provenance and KID.
- `comparison/comparisons/`: raw / paired pretrained / LoRA triptychs.
- `comparison/output_integrity.json`: exported PNG hashes and adapter identity.
- `comparison/inference_metadata/pretrained.json` and `lora.json`: preserved
  inference metadata; redundant JPEG export directories were removed.

## Workspace cleanup

Temporary remote-listing/debug files, duplicate-glob KID outputs, the regenerable
latent cache, checkpoints at steps 4/8/16/32/48 and duplicate JPEG inference exports
were sent to Recycle Bin. `cleanup_manifest.json` records the exact paths and
metadata copies. The step-8 summary and logs remain as evidence of the resume test;
historical checkpoint paths in those records describe the original run.

Keep `best_adapter/` for inference and `checkpoints/step_000064/` for resuming.
The source dataset remains in `data/raw/bdd100k_lora_pilot/`. Cache is regenerated
from those verified source files when resuming. To continue the existing run:

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.lora_finetune `
    --manifest data/raw/bdd100k_lora_pilot/manifest.json `
    --output-dir outputs/lead2_lora_pilot --max-steps 128 --checkpoint-every 16 `
    --resume outputs/lead2_lora_pilot/checkpoints/step_000064
```

This is a documented command only; cleanup did not launch further training.

## Verification

Tests reject source-val/test training, duplicate hashes, overlapping groups and
tampered dataset bytes; a parameter-digest test detects changes separately in
frozen and trainable weights. Actual GPU training checks finite loss, real
adapter updates, unchanged frozen weights and resume identity. See the broader
methodological/software references in `10_lead2_protection_pilot.md`.

Final repository verification: 47 tests passed and Ruff passed for the changed
LoRA/data/metric/loader code. Inference adapter loading was exercised on all 32
Sim train/val images. No artifacts were committed or published.
