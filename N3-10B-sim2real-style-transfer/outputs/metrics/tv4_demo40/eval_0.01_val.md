### Pre-label Evaluation Summary (Demo-40 (val) · FDA beta=0.01 (Drive Ref-40))

- **Dataset scope:** 8 images, 35 GT boxes (1/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 51.68 | 51.20 | **-0.48** |
| **mAP@50 (%)** | 89.34 | 89.24 | **-0.10** |
| **AP_small (<32² px, n=1)** | 0.00 | 0.00 | **+0.00** |
| **AP_medium (32²–96² px, n=22)** | 60.73 | 59.32 | **-1.41** |
| **AP_large (>=96² px, n=12)** | 49.34 | 50.28 | **+0.94** |
| **Retention / Precision @IoU>=0.5 (%)** | 94.12 (32/34) | 94.12 (32/34) | **+0.00** |
| **Retained GT Recall @IoU>=0.5 (%)** | 91.43 (32/35) | 91.43 (32/35) | **+0.00** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 35 | 35 -> 34 | 89.34 | 89.24 | 51.68 | 51.20 | -0.48 |
| 3 | `truck` | 0 | 1 -> 3 | N/A | N/A | N/A | N/A | N/A |
| 4 | `bus` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 1 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
