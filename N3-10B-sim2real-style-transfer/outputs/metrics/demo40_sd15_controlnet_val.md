### Pre-label Evaluation Summary (Demo-40 (val) · SD1.5 + ControlNet Canny (s=0.40))

- **Dataset scope:** 8 images, 35 GT boxes (1/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 51.68 | 44.07 | **-7.61** |
| **mAP@50 (%)** | 89.34 | 78.29 | **-11.05** |
| **AP_small (<32² px, n=1)** | 0.00 | 0.00 | **+0.00** |
| **AP_medium (32²–96² px, n=22)** | 60.73 | 45.09 | **-15.64** |
| **AP_large (>=96² px, n=12)** | 49.34 | 51.45 | **+2.11** |
| **Retention / Precision @IoU>=0.5 (%)** | 94.12 (32/34) | 90.62 (29/32) | **-3.50** |
| **Retained GT Recall @IoU>=0.5 (%)** | 91.43 (32/35) | 82.86 (29/35) | **-8.57** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 35 | 35 -> 34 | 89.34 | 78.29 | 51.68 | 44.07 | -7.61 |
| 3 | `truck` | 0 | 1 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 4 | `bus` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 1 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
