### Pre-label Evaluation Summary (Integration-2 · Realistic Vision V5.1 + ControlNet Canny (s=0.40))

- **Dataset scope:** 2 images, 79 GT boxes (1/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 11.55 | 8.14 | **-3.41** |
| **mAP@50 (%)** | 21.94 | 17.13 | **-4.81** |
| **AP_small (<32² px, n=58)** | 2.39 | 0.30 | **-2.09** |
| **AP_medium (32²–96² px, n=16)** | 23.93 | 19.13 | **-4.80** |
| **AP_large (>=96² px, n=5)** | 70.73 | 64.26 | **-6.47** |
| **Retention / Precision @IoU>=0.5 (%)** | 84.21 (16/19) | 92.86 (13/14) | **+8.65** |
| **Retained GT Recall @IoU>=0.5 (%)** | 20.25 (16/79) | 16.46 (13/79) | **-3.79** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 79 | 22 -> 18 | 21.94 | 17.13 | 11.55 | 8.14 | -3.41 |
| 3 | `truck` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 4 | `bus` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 0 -> 3 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
