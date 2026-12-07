### Pre-label Evaluation Summary (Demo-40 (train) · FDA beta=0.01 (Drive Ref-40))

- **Dataset scope:** 24 images, 227 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 15.64 | 15.68 | **+0.04** |
| **mAP@50 (%)** | 30.52 | 30.92 | **+0.40** |
| **AP_small (<32² px, n=108)** | 7.28 | 8.14 | **+0.86** |
| **AP_medium (32²–96² px, n=89)** | 22.56 | 22.09 | **-0.47** |
| **AP_large (>=96² px, n=30)** | 30.11 | 29.72 | **-0.39** |
| **Retention / Precision @IoU>=0.5 (%)** | 90.48 (95/105) | 90.57 (96/106) | **+0.09** |
| **Retained GT Recall @IoU>=0.5 (%)** | 41.85 (95/227) | 42.29 (96/227) | **+0.44** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 219 | 114 -> 113 | 44.91 | 45.72 | 25.03 | 25.59 | +0.56 |
| 3 | `truck` | 8 | 9 -> 9 | 16.12 | 16.12 | 6.24 | 5.77 | -0.47 |
| 4 | `bus` | 0 | 2 -> 2 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 25 -> 28 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 3 | N/A | N/A | N/A | N/A | N/A |
