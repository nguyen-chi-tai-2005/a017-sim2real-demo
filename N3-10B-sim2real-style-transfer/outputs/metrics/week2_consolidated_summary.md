# Week 2 Consolidated Metrics & Integrity Audit (Lead 1)

- **Generated (UTC):** `2026-12-09T19:50:43.479181+00:00`
- **Locked Pre-labeler SHA-256:** `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`
- **Lead 2 Bundle SHA-256 Verified:** `True`

## 1. Luồng 1 — Demo40 Cross-Method Leaderboard (`all`, n=40, 451 GT)

| Method | Owner | mAP@[50:95] | ΔmAP | mAP@50 | AP_small | AP_medium | AP_large | Retention@0.5 | Recall@0.5 | Label Pres. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Sim (VKITTI2 demo40) | Baseline | 20.58 | +0.00 | 33.58 | 5.89 | 25.41 | 38.47 | 89.74% | 38.80% | — |
| FDA (beta=0.005, BDD100K ref40) | TV4 | 20.33 | -0.25 | 33.50 | 6.31 | 25.20 | 38.34 | 90.53% | 38.14% | 45.23% |
| FDA (beta=0.01, BDD100K ref40) | TV4 | 20.86 | +0.28 | 34.78 | 5.67 | 26.40 | 38.14 | 89.12% | 38.14% | 44.57% |
| FDA (beta=0.03, BDD100K ref40) | TV4 | 17.76 | -2.82 | 31.50 | 5.16 | 21.54 | 38.55 | 92.43% | 37.92% | 43.90% |
| SD1.5 + ControlNet Canny (s=0.40, off) | Lead 2 | 17.12 | -3.46 | 28.41 | 4.30 | 20.79 | 38.08 | 90.75% | 34.81% | 39.47% |
| SD1.5 ControlNet (s=0.30, protect-small smoothstep) | Lead 2 (W2) | 17.87 | -2.72 | 30.36 | 5.49 | 21.02 | 39.06 | 90.45% | 35.70% | — |
| SD1.5 ControlNet (s=0.40, protect-small smoothstep) | Lead 2 (W2) | 17.43 | -3.16 | 29.36 | 4.98 | 20.89 | 37.81 | 90.34% | 35.25% | — |

## 2. TV3 Week 2 10-Class Dataset Audit

- **Sim Week 2 Merged:** `329` images, `3576` GT boxes, **`10/10` classes** (`sources`: {'carla': 40, 'shift': 80, 'urbansyn': 29, 'vkitti2': 180}).
- **Real BDD100K Val:** `150` images, `3524` GT boxes, **`10/10` classes**.
- **Condition Pairs:** `329` pairs across `115` unique real references.
- **Local Image Readiness:** {'sim_week2_images': 0, 'bdd100k_real_val_images': 0, 'bdd100k_style_ref_images': 0}
- *Caveat:* sim_week2_merged train split covers 2/10 classes (val covers 10/10); extra sources (SHIFT/CARLA/UrbanSyn) are held in val per TV3 Week 2 protocol.

## 3. Luồng 2 Downstream Pilot (`YOLOv8n` 25ep: Sim Raw vs FDA β=0.01 + Consistency Gate)

- **Held-out Target (`Scene20 test`, n=8):** `mAP@[50:95]` 38.03% -> **38.04%** (**+0.01** pp), `mAP@50` 46.53% -> **46.52%** (**-0.01** pp).
- **Real BDD100K `ref40` Transfer (n=40 real frames):** CVAT-ready boxes 281 (7.03/img) -> **280 (7.0/img)**.
