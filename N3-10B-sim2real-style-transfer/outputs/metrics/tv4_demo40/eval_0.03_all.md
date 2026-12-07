### Pre-label Evaluation Summary (Demo-40 (all) · FDA beta=0.03 (Drive Ref-40))

- **Dataset scope:** 40 images, 451 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 20.58 | 17.76 | **-2.82** |
| **mAP@50 (%)** | 33.58 | 31.50 | **-2.08** |
| **AP_small (<32² px, n=242)** | 5.89 | 5.16 | **-0.73** |
| **AP_medium (32²–96² px, n=153)** | 25.41 | 21.54 | **-3.87** |
| **AP_large (>=96² px, n=56)** | 38.47 | 38.55 | **+0.08** |
| **Retention / Precision @IoU>=0.5 (%)** | 89.74 (175/195) | 92.43 (171/185) | **+2.69** |
| **Retained GT Recall @IoU>=0.5 (%)** | 38.80 (175/451) | 37.92 (171/451) | **-0.88** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 441 | 205 -> 199 | 40.87 | 40.95 | 22.98 | 22.27 | -0.71 |
| 3 | `truck` | 10 | 15 -> 13 | 26.28 | 22.05 | 18.19 | 13.26 | -4.93 |
| 4 | `bus` | 0 | 3 -> 3 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 26 -> 24 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 3 | N/A | N/A | N/A | N/A | N/A |
