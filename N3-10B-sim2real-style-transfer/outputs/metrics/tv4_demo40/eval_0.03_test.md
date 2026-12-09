### Pre-label Evaluation Summary (Demo-40 (test) · FDA beta=0.03 (Drive Ref-40))

- **Dataset scope:** 8 images, 189 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 50.41 | 39.81 | **-10.60** |
| **mAP@50 (%)** | 63.53 | 50.44 | **-13.09** |
| **AP_small (<32² px, n=133)** | 5.59 | 4.10 | **-1.49** |
| **AP_medium (32²–96² px, n=42)** | 60.04 | 33.24 | **-26.80** |
| **AP_large (>=96² px, n=14)** | 68.08 | 67.74 | **-0.34** |
| **Retention / Precision @IoU>=0.5 (%)** | 87.27 (48/55) | 91.67 (44/48) | **+4.40** |
| **Retained GT Recall @IoU>=0.5 (%)** | 25.40 (48/189) | 23.28 (44/189) | **-2.12** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 2 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 187 | 56 -> 49 | 27.07 | 25.62 | 15.76 | 14.37 | -1.39 |
| 3 | `truck` | 2 | 5 -> 4 | 100.00 | 75.25 | 85.05 | 65.25 | -19.80 |
| 4 | `bus` | 0 | 1 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 0 -> 1 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
