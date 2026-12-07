### Pre-label Evaluation Summary (Demo-40 (test) · SD1.5 + ControlNet Canny (s=0.40))

- **Dataset scope:** 8 images, 189 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 50.41 | 38.62 | **-11.79** |
| **mAP@50 (%)** | 63.53 | 50.44 | **-13.09** |
| **AP_small (<32² px, n=133)** | 5.59 | 5.08 | **-0.51** |
| **AP_medium (32²–96² px, n=42)** | 60.04 | 36.73 | **-23.31** |
| **AP_large (>=96² px, n=14)** | 68.08 | 68.25 | **+0.17** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.27 (48/55) | 92.31 (48/52) | **+5.04** |
| **Retained GT Recall @IoU>=0.5 (%)** | 25.40 (48/189) | 25.40 (48/189) | **+0.00** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 187 | 56 -> 50 | 27.07 | 25.62 | 15.76 | 14.47 | -1.29 |
| 3 | `truck` | 2 | 5 -> 6 | 100.00 | 75.25 | 85.05 | 62.77 | -22.28 |
| 4 | `bus` | 0 | 1 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
