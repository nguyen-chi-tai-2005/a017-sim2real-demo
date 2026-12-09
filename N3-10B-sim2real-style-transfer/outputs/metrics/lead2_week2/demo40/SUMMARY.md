# Lead 2 demo40: paired protection ablation

Validation selection: `s0.30_off`. Deployment choice: `raw` (raw is retained unless val improves).

Same YOLOv8m SHA256, conf=0.25, NMS IoU=0.60, imgsz=640. Retention/recall at conf=0.40 and IoU=0.50.

Exploratory demo40 only; car/truck GT. Val has only one small GT box. Original test baseline was already reported, so this is not a pristine holdout study.

## val

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 51.97 | 0.0 | 0.0 | 61.43 | 91.43 |
| s0.30_off | 45.3 | -6.67 | 0.0 | 47.41 | 85.71 |
| s0.30_gaussian | 45.3 | -6.67 | 0.0 | 47.33 | 85.71 |
| s0.30_smoothstep | 45.28 | -6.69 | 0.0 | 47.28 | 85.71 |
| s0.40_off | 43.91 | -8.06 | 0.0 | 45.05 | 82.86 |
| s0.40_gaussian | 43.87 | -8.1 | 0.0 | 44.98 | 82.86 |
| s0.40_smoothstep | 43.87 | -8.1 | 0.0 | 44.98 | 82.86 |

## train

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 15.64 | 0.0 | 7.24 | 22.3 | 41.85 |
| s0.30_off | 12.85 | -2.79 | 5.4 | 17.95 | 35.24 |
| s0.30_gaussian | 13.01 | -2.63 | 5.77 | 18.28 | 36.12 |
| s0.30_smoothstep | 13.24 | -2.4 | 6.79 | 18.12 | 36.56 |
| s0.40_off | 12.07 | -3.57 | 3.93 | 17.79 | 35.68 |
| s0.40_gaussian | 12.56 | -3.08 | 5.18 | 17.71 | 37.0 |
| s0.40_smoothstep | 12.8 | -2.84 | 5.81 | 18.04 | 37.0 |

## all

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 20.59 | 0.0 | 6.13 | 25.27 | 38.8 |
| s0.30_off | 17.61 | -2.98 | 4.98 | 20.89 | 35.7 |
| s0.30_gaussian | 17.63 | -2.96 | 4.78 | 21.11 | 35.48 |
| s0.30_smoothstep | 17.87 | -2.72 | 5.49 | 21.02 | 35.7 |
| s0.40_off | 16.99 | -3.6 | 4.06 | 20.67 | 35.25 |
| s0.40_gaussian | 17.17 | -3.42 | 4.53 | 20.71 | 35.03 |
| s0.40_smoothstep | 17.43 | -3.16 | 4.98 | 20.89 | 35.25 |

## test

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 50.45 | 0.0 | 5.84 | 60.05 | 25.4 |
| s0.30_off | 38.96 | -11.49 | 5.06 | 31.5 | 26.98 |
| s0.30_gaussian | 38.91 | -11.54 | 4.9 | 31.36 | 25.4 |
| s0.30_smoothstep | 39.05 | -11.4 | 5.04 | 31.3 | 25.4 |
| s0.40_off | 38.54 | -11.91 | 4.99 | 30.81 | 25.93 |
| s0.40_gaussian | 38.34 | -12.11 | 4.45 | 30.74 | 23.81 |
| s0.40_smoothstep | 38.67 | -11.78 | 5.17 | 30.99 | 24.34 |
