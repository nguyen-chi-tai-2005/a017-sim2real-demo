### Pre-label Evaluation Summary (Luong 2 Balanced (156 train -> 150 Real BDD100K Val): Sim Raw vs Soft-FDA ISP+Gate)

- **Evaluation protocol:** `luong2_real_target`
- **Dataset scope:** 150 images, 3524 GT boxes (10/10 active BDD100K classes; 0-GT classes marked `N/A`: none)
- **Retention operating point:** `conf >= 0.40`, greedy 1-to-1 class-matched Box IoU

| Metric | Before (Sim-Trained on Real BDD100K) | After (Stylized-Trained on Real BDD100K) | Delta (After - Before) |
| :--- | ---: | ---: | ---: |
| **mAP@[50:95] (%) [Primary]** | 4.83 | 5.03 | **+0.20** |
| **mAP@50 (%)** | 8.01 | 8.63 | **+0.62** |
| **AP_small (<32² px, n=1986)** | 0.57 | 0.52 | **-0.05** |
| **AP_medium (32²–96² px, n=1148)** | 4.38 | 4.45 | **+0.07** |
| **AP_large (>=96² px, n=390)** | 11.84 | 12.46 | **+0.62** |
| **Retention / Precision @IoU>=0.5 (%)** | 25.64 (950/3705) | 40.92 (854/2087) | **+15.28** |
| **Retained GT Recall @IoU>=0.5 (%)** | 26.96 (950/3524) | 24.23 (854/3524) | **-2.73** |
| **Clean-FID vs Real BDD100K (lower is better)** | 168.63 | 175.22 | **+6.59** |

#### Per-Class Breakdown (10 BDD100K Classes)

| ID | Class | GT Count | Preds (Before -> After) | AP@50 Before | AP@50 After | AP@[50:95] Before | AP@[50:95] After | Delta AP@[50:95] |
|---:|:---|---:|:---:|---:|---:|---:|---:|---:|
| 0 | `pedestrian` | 480 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 1 | `rider` | 76 | 335 -> 128 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 2 | `car` | 1533 | 5272 -> 2902 | 47.64 | 47.62 | 23.78 | 24.44 | +0.66 |
| 3 | `truck` | 91 | 57 -> 36 | 14.27 | 15.59 | 9.40 | 9.50 | +0.10 |
| 4 | `bus` | 56 | 13 -> 12 | 16.57 | 18.89 | 14.13 | 14.97 | +0.84 |
| 5 | `train` | 15 | 0 -> 0 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 6 | `motorcycle` | 46 | 5 -> 5 | 0.59 | 0.99 | 0.18 | 0.40 | +0.22 |
| 7 | `bicycle` | 107 | 2 -> 5 | 0.99 | 2.57 | 0.79 | 0.68 | -0.11 |
| 8 | `traffic light` | 474 | 0 -> 3 | 0.00 | 0.66 | 0.00 | 0.28 | +0.28 |
| 9 | `traffic sign` | 646 | 0 -> 3 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
