### Pre-label Evaluation Summary (W2 Balanced Test (52 imgs, 6 cls) · Klein Harmonized ★ (vivid))

- **Evaluation protocol:** `luong1_fixed_detector`
- **Dataset scope:** 52 images, 1222 GT boxes (6/10 active BDD100K classes; 0-GT classes marked `N/A`: rider, train, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 7.07 | 6.77 | **-0.30** |
| **mAP@50 (%)** | 10.29 | 9.71 | **-0.58** |
| **AP_small (<32² px, n=883)** | 0.74 | 0.70 | **-0.04** |
| **AP_medium (32²–96² px, n=243)** | 29.23 | 28.65 | **-0.58** |
| **AP_large (>=96² px, n=96)** | 60.66 | 61.17 | **+0.51** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.12 (318/365) | 83.25 (318/382) | **-3.87** |
| **Retained GT Recall @IoU>=0.5 (%)** | 26.02 (318/1222) | 26.02 (318/1222) | **+0.00** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 4 | 9 -> 11 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 1155 | 344 -> 345 | 27.49 | 27.33 | 15.62 | 15.14 | -0.48 |
| 3 | `truck` | 39 | 43 -> 54 | 34.28 | 30.96 | 26.78 | 25.45 | -1.33 |
| 4 | `bus` | 13 | 8 -> 10 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 5 | `train` | 0 | 0 -> 2 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 8 | 0 -> 2 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 7 | `bicycle` | 3 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 8 | `traffic light` | 0 | 5 -> 6 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 7 -> 5 | N/A | N/A | N/A | N/A | N/A |
