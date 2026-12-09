### Pre-label Evaluation Summary (Luồng 2 Pilot (YOLOv8n 25ep): Sim Raw vs FDA β=0.01 + Consistency Gate -> Held-out Scene20)

- **Evaluation protocol:** `luong2_real_target`
- **Dataset scope:** 8 images, 189 GT boxes (2/10 active BDD100K classes; 0-GT classes marked `N/A`: pedestrian, rider, bus, train, motorcycle, bicycle, traffic light, traffic sign)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim-Trained on Real BDD100K) | After (Stylized-Trained on Real BDD100K) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 38.03 | 38.04 | **+0.01** |
| **mAP@50 (%)** | 46.53 | 46.52 | **-0.01** |
| **AP_small (<32² px, n=133)** | 1.88 | 1.88 | **+0.00** |
| **AP_medium (32²–96² px, n=42)** | 35.18 | 35.16 | **-0.02** |
| **AP_large (>=96² px, n=14)** | 66.72 | 66.72 | **+0.00** |
| **Retention / Precision @IoU>=0.5 (%)** | 84.21 (32/38) | 84.21 (32/38) | **+0.00** |
| **Retained GT Recall @IoU>=0.5 (%)** | 16.93 (32/189) | 16.93 (32/189) | **+0.00** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 1 | `rider` | 0 | 3 -> 3 | N/A | N/A | N/A | N/A | N/A |
| 2 | `car` | 187 | 43 -> 43 | 17.82 | 17.80 | 10.81 | 10.83 | +0.02 |
| 3 | `truck` | 2 | 6 -> 6 | 75.25 | 75.25 | 65.25 | 65.25 | +0.00 |
| 4 | `bus` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 5 | `train` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 6 | `motorcycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 7 | `bicycle` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 8 | `traffic light` | 0 | 0 -> 0 | N/A | N/A | N/A | N/A | N/A |
| 9 | `traffic sign` | 0 | 5 -> 5 | N/A | N/A | N/A | N/A | N/A |
