### Pre-label Evaluation Summary (W2 Balanced Test (52 imgs, 6 cls) · Hybrid FDA->ControlNet+Protect)

- **Evaluation protocol:** `luong1_fixed_detector`
- **Dataset scope:** 52 images, 1222 GT boxes (6/10 active BDD100K classes; 0-GT classes marked `N/A`: rider, train, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 7.07 | 4.72 | **-2.35** |
| **mAP@50 (%)** | 10.29 | 7.60 | **-2.69** |
| **AP_small (<32² px, n=883)** | 0.74 | 0.66 | **-0.08** |
| **AP_medium (32²–96² px, n=243)** | 29.23 | 16.69 | **-12.54** |
| **AP_large (>=96² px, n=96)** | 60.66 | 47.69 | **-12.97** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.12 (318/365) | 85.33 (256/300) | **-1.79** |
| **Retained GT Recall @IoU>=0.5 (%)** | 26.02 (318/1222) | 20.95 (256/1222) | **-5.07** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 4 | 9 -> 2 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 1155 | 344 -> 290 | 27.49 | 22.35 | 15.62 | 11.60 | -4.02 |
| 3 | `truck` | 39 | 43 -> 44 | 34.28 | 23.25 | 26.78 | 16.71 | -10.07 |
| 4 | `bus` | 13 | 8 -> 5 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 5 | `train` | 0 | 0 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 8 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 7 | `bicycle` | 3 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 8 | `traffic light` | 0 | 5 -> 5 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 7 -> 2 | N/A | N/A | N/A | N/A | N/A |
