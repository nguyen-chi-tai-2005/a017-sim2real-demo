# Lead 2: paired style-transfer ablation (32 images)

Validation selection: `fda`. Deployment choice: `raw` (raw is retained unless val improves).

Same YOLOv8m SHA256, conf=0.25, NMS IoU=0.60, imgsz=640. Retention/recall at conf=0.40 and IoU=0.50.

Exploratory demo40 only; car/truck GT. Val has only one small GT box. Original test baseline was already reported, so this is not a pristine holdout study.

## val

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 51.97 | 0.0 | 0.0 | 61.43 | 91.43 |
| fda | 51.58 | -0.39 | 0.0 | 60.06 | 91.43 |
| hybrid_off | 47.72 | -4.25 | 0.0 | 49.05 | 91.43 |
| hybrid_smoothstep | 47.74 | -4.23 | 0.0 | 49.12 | 91.43 |

## train

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 15.64 | 0.0 | 7.24 | 22.3 | 41.85 |
| fda | 15.75 | 0.11 | 8.14 | 22.23 | 42.29 |
| hybrid_off | 13.18 | -2.46 | 4.83 | 18.34 | 36.56 |
| hybrid_smoothstep | 12.74 | -2.9 | 4.18 | 18.24 | 36.56 |
