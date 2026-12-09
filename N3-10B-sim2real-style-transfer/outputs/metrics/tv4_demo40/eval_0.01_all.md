### Pre-label Evaluation Summary (Demo-40 (all) · FDA beta=0.01 (Drive Ref-40))

- **Dataset scope:** 40 images, 451 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 20.58 | 20.86 | **+0.28** |
| **mAP@50 (%)** | 33.58 | 34.78 | **+1.20** |
| **AP_small (<32² px, n=242)** | 5.89 | 5.67 | **-0.22** |
| **AP_medium (32²–96² px, n=153)** | 25.41 | 26.40 | **+0.99** |
| **AP_large (>=96² px, n=56)** | 38.47 | 38.14 | **-0.33** |
| **Retention / Precision @IoU>=0.5 (%)** | 89.74 (175/195) | 89.12 (172/193) | **-0.62** |
| **Retained GT Recall @IoU>=0.5 (%)** | 38.80 (175/451) | 38.14 (172/451) | **-0.66** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 441 | 205 -> 201 | 40.87 | 40.68 | 22.98 | 22.95 | -0.03 |
| 3 | `truck` | 10 | 15 -> 17 | 26.28 | 28.89 | 18.19 | 18.76 | +0.57 |
| 4 | `bus` | 0 | 3 -> 4 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 26 -> 29 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 3 | N/A | N/A | N/A | N/A | N/A |
