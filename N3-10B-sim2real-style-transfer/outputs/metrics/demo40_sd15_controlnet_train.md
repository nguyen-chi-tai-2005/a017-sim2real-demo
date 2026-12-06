### Pre-label Evaluation Summary (Demo-40 (train) · SD1.5 + ControlNet Canny (s=0.40))

- **Dataset scope:** 24 images, 227 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 15.64 | 12.27 | **-3.37** |
| **mAP@50 (%)** | 30.52 | 23.40 | **-7.12** |
| **AP_small (<32² px, n=108)** | 7.28 | 4.09 | **-3.19** |
| **AP_medium (32²–96² px, n=89)** | 22.56 | 17.87 | **-4.69** |
| **AP_large (>=96² px, n=30)** | 30.11 | 29.16 | **-0.95** |
| **Retention / Precision @IoU>=0.5 (%)** | 90.48 (95/105) | 90.91 (80/88) | **+0.43** |
| **Retained GT Recall @IoU>=0.5 (%)** | 41.85 (95/227) | 35.24 (80/227) | **-6.61** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 219 | 114 -> 94 | 44.91 | 38.22 | 25.03 | 21.53 | -3.50 |
| 3 | `truck` | 8 | 9 -> 6 | 16.12 | 8.58 | 6.24 | 3.00 | -3.24 |
| 4 | `bus` | 0 | 2 -> 4 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 25 -> 26 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 8 | N/A | N/A | N/A | N/A | N/A |
