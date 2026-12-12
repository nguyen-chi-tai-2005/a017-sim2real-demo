### Pre-label Evaluation Summary (W2 Balanced Test (52 imgs, 6 cls) · Klein Harmonized (dashcam))

- **Evaluation protocol:** `luong1_fixed_detector`
- **Dataset scope:** 52 images, 1222 GT boxes (6/10 active BDD100K classes; 0-GT classes marked `N/A`: rider, train, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 7.07 | 6.42 | **-0.65** |
| **mAP@50 (%)** | 10.29 | 9.59 | **-0.70** |
| **AP_small (<32² px, n=883)** | 0.74 | 0.68 | **-0.06** |
| **AP_medium (32²–96² px, n=243)** | 29.23 | 27.35 | **-1.88** |
| **AP_large (>=96² px, n=96)** | 60.66 | 59.56 | **-1.10** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.12 (318/365) | 83.11 (310/373) | **-4.01** |
| **Retained GT Recall @IoU>=0.5 (%)** | 26.02 (318/1222) | 25.37 (310/1222) | **-0.65** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 4 | 9 -> 11 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 1155 | 344 -> 339 | 27.49 | 26.41 | 15.62 | 14.63 | -0.99 |
| 3 | `truck` | 39 | 43 -> 58 | 34.28 | 31.10 | 26.78 | 23.90 | -2.88 |
| 4 | `bus` | 13 | 8 -> 7 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 5 | `train` | 0 | 0 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 8 | 0 -> 3 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 7 | `bicycle` | 3 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 8 | `traffic light` | 0 | 5 -> 6 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 7 -> 5 | N/A | N/A | N/A | N/A | N/A |
