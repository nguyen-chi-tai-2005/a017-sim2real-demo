# Lead 2: paired style-transfer ablation (32 images)

Validation selection: `fda`. Deployment choice: `raw` (raw is retained unless val improves).

Same YOLOv8m SHA256, conf=0.25, NMS IoU=0.60, imgsz=640. Retention/recall at conf=0.40 and IoU=0.50.

Exploratory demo40 only; car/truck GT. Val has only one small GT box. Original test baseline was already reported, so this is not a pristine holdout study.

## val

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 51.97 | 0.0 | 0.0 | 61.43 | 91.43 |
| fda | 51.58 | -0.39 | 0.0 | 60.06 | 91.43 |
| hybrid_pad_off | 48.79 | -3.18 | 0.0 | 52.21 | 91.43 |
| hybrid_small_raw | 48.58 | -3.39 | 0.0 | 51.71 | 91.43 |
| hybrid_background | 51.53 | -0.44 | 0.0 | 59.1 | 91.43 |

## train

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 15.64 | 0.0 | 7.24 | 22.3 | 41.85 |
| fda | 15.75 | 0.11 | 8.14 | 22.23 | 42.29 |
| hybrid_pad_off | 14.86 | -0.78 | 6.87 | 21.52 | 40.53 |
| hybrid_small_raw | 14.85 | -0.79 | 6.7 | 21.77 | 37.44 |
| hybrid_background | 15.9 | 0.26 | 8.72 | 22.31 | 41.41 |
