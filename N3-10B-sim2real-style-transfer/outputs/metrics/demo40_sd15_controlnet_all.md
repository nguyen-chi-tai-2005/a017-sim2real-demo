### Pre-label Evaluation Summary (Demo-40 (all) · SD1.5 + ControlNet Canny (s=0.40))

- **Dataset scope:** 40 images, 451 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 20.58 | 17.12 | **-3.46** |
| **mAP@50 (%)** | 33.58 | 28.41 | **-5.17** |
| **AP_small (<32² px, n=242)** | 5.89 | 4.30 | **-1.59** |
| **AP_medium (32²–96² px, n=153)** | 25.41 | 20.79 | **-4.62** |
| **AP_large (>=96² px, n=56)** | 38.47 | 38.08 | **-0.39** |
| **Retention / Precision @IoU>=0.5 (%)** | 89.74 (175/195) | 90.75 (157/173) | **+1.01** |
| **Retained GT Recall @IoU>=0.5 (%)** | 38.80 (175/451) | 34.81 (157/451) | **-3.99** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 2 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 441 | 205 -> 178 | 40.87 | 36.02 | 22.98 | 20.03 | -2.95 |
| 3 | `truck` | 10 | 15 -> 13 | 26.28 | 20.79 | 18.19 | 14.20 | -3.99 |
| 4 | `bus` | 0 | 3 -> 4 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 26 -> 26 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 8 | N/A | N/A | N/A | N/A | N/A |
