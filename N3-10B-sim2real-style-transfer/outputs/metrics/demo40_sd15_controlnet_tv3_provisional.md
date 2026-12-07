### Pre-label Evaluation Summary (Demo-40 (TV3 Provisional: Van->truck, unfiltered <4px))

- **Dataset scope:** 40 images, 468 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 21.51 | 17.45 | **-4.06** |
| **mAP@50 (%)** | 38.13 | 33.36 | **-4.77** |
| **AP_small (<32² px, n=259)** | 5.71 | 3.30 | **-2.41** |
| **AP_medium (32²–96² px, n=153)** | 35.46 | 29.28 | **-6.18** |
| **AP_large (>=96² px, n=56)** | 39.24 | 38.57 | **-0.67** |
| **Retention / Precision @IoU>=0.5 (%)** | 93.33 (182/195) | 95.38 (165/173) | **+2.05** |
| **Retained GT Recall @IoU>=0.5 (%)** | 38.89 (182/468) | 35.26 (165/468) | **-3.63** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 2 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 424 | 205 -> 178 | 41.61 | 37.02 | 23.54 | 20.70 | -2.84 |
| 3 | `truck` | 44 | 15 -> 13 | 34.65 | 29.70 | 19.49 | 14.21 | -5.28 |
| 4 | `bus` | 0 | 3 -> 4 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 26 -> 26 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 4 -> 8 | N/A | N/A | N/A | N/A | N/A |
