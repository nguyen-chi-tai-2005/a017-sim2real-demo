### Pre-label Evaluation Summary (Demo-40 (test) · FDA beta=0.01 (Drive Ref-40))

- **Dataset scope:** 8 images, 189 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 50.41 | 50.04 | **-0.37** |
| **mAP@50 (%)** | 63.53 | 62.53 | **-1.00** |
| **AP_small (<32² px, n=133)** | 5.59 | 4.58 | **-1.01** |
| **AP_medium (32²–96² px, n=42)** | 60.04 | 60.23 | **+0.19** |
| **AP_large (>=96² px, n=14)** | 68.08 | 68.24 | **+0.16** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.27 (48/55) | 86.27 (44/51) | **-1.00** |
| **Retained GT Recall @IoU>=0.5 (%)** | 25.40 (48/189) | 23.28 (44/189) | **-2.12** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 187 | 56 -> 54 | 27.07 | 25.07 | 15.76 | 15.04 | -0.72 |
| 3 | `truck` | 2 | 5 -> 5 | 100.00 | 100.00 | 85.05 | 85.05 | +0.00 |
| 4 | `bus` | 0 | 1 -> 2 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 0 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
