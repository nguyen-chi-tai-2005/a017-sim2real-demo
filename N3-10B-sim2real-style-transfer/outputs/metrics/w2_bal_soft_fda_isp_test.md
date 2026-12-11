### Pre-label Evaluation Summary (W2 Balanced Test (52 imgs, 6 cls) · soft_fda_isp)

- **Evaluation protocol:** `luong1_fixed_detector`
- **Dataset scope:** 52 images, 1222 GT boxes (6/10 active BDD100K classes; 0-GT classes marked `N/A`: rider, train, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 7.07 | 6.70 | **-0.37** |
| **mAP@50 (%)** | 10.29 | 9.94 | **-0.35** |
| **AP_small (<32² px, n=883)** | 0.74 | 0.64 | **-0.10** |
| **AP_medium (32²–96² px, n=243)** | 29.23 | 27.80 | **-1.43** |
| **AP_large (>=96² px, n=96)** | 60.66 | 58.47 | **-2.19** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.12 (318/365) | 87.39 (305/349) | **+0.27** |
| **Retained GT Recall @IoU>=0.5 (%)** | 26.02 (318/1222) | 24.96 (305/1222) | **-1.06** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 4 | 9 -> 10 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 1155 | 344 -> 337 | 27.49 | 27.35 | 15.62 | 15.08 | -0.54 |
| 3 | `truck` | 39 | 43 -> 46 | 34.28 | 32.26 | 26.78 | 25.12 | -1.66 |
| 4 | `bus` | 13 | 8 -> 3 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 8 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 7 | `bicycle` | 3 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 8 | `traffic light` | 0 | 5 -> 7 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 7 -> 8 | N/A | N/A | N/A | N/A | N/A |
