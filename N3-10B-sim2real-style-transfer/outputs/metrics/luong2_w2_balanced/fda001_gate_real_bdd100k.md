### Pre-label Evaluation Summary (Luong 2 Balanced (156 train -> 150 Real BDD100K Val): Sim Raw vs FDA+Gate)

- **Evaluation protocol:** `luong2_real_target`
- **Dataset scope:** 150 images, 3524 GT boxes (10/10 active BDD100K classes; 0-GT classes marked `N/A`: none)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim-Trained on Real BDD100K) | After (Stylized-Trained on Real BDD100K) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 4.83 | 5.29 | **+0.46** |
| **mAP@50 (%)** | 8.01 | 8.76 | **+0.75** |
| **AP_small (<32² px, n=1986)** | 0.57 | 0.53 | **-0.04** |
| **AP_medium (32²–96² px, n=1148)** | 4.38 | 4.58 | **+0.20** |
| **AP_large (>=96² px, n=390)** | 11.84 | 13.05 | **+1.21** |
| **Retention / Precision @IoU>=0.5 (%)** | 25.64 (950/3705) | 37.66 (865/2297) | **+12.02** |
| **Retained GT Recall @IoU>=0.5 (%)** | 26.96 (950/3524) | 24.55 (865/3524) | **-2.41** |
| **Clean-FID vs Real BDD100K (lower is better)** | 168.63 | 175.22 | **+6.59** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 480 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 1 | `rider` | 76 | 335 -> 900 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 2 | `car` | 1533 | 5272 -> 3171 | 47.64 | 47.16 | 23.78 | 24.96 | +1.18 |
| 3 | `truck` | 91 | 57 -> 41 | 14.27 | 16.73 | 9.40 | 10.31 | +0.91 |
| 4 | `bus` | 56 | 13 -> 15 | 16.57 | 20.73 | 14.13 | 16.13 | +2.00 |
| 5 | `train` | 15 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 6 | `motorcycle` | 46 | 5 -> 2 | 0.59 | 0.00 | 0.18 | 0.00 | -0.18 |
| 7 | `bicycle` | 107 | 2 -> 2 | 0.99 | 1.98 | 0.79 | 0.89 | +0.10 |
| 8 | `traffic light` | 474 | 0 -> 3 | 0.00 | 0.99 | 0.00 | 0.59 | +0.59 |
| 9 | `traffic sign` | 646 | 0 -> 10 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
