### Pre-label Evaluation Summary (Demo-40 (train) · FDA beta=0.03 (Drive Ref-40))

- **Dataset scope:** 24 images, 227 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 15.64 | 13.15 | **-2.49** |
| **mAP@50 (%)** | 30.52 | 27.10 | **-3.42** |
| **AP_small (<32² px, n=108)** | 7.28 | 7.68 | **+0.40** |
| **AP_medium (32²–96² px, n=89)** | 22.56 | 18.22 | **-4.34** |
| **AP_large (>=96² px, n=30)** | 30.11 | 30.19 | **+0.08** |
| **Retention / Precision @IoU>=0.5 (%)** | 90.48 (95/105) | 92.23 (95/103) | **+1.75** |
| **Retained GT Recall @IoU>=0.5 (%)** | 41.85 (95/227) | 41.85 (95/227) | **+0.00** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 219 | 114 -> 117 | 44.91 | 45.62 | 25.03 | 24.79 | -0.24 |
| 3 | `truck` | 8 | 9 -> 7 | 16.12 | 8.58 | 6.24 | 1.50 | -4.74 |
| 4 | `bus` | 0 | 2 -> 2 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 25 -> 23 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 3 | N/A | N/A | N/A | N/A | N/A |
