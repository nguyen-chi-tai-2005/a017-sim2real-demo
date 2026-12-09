# Lead 2: paired style-transfer ablation (32 images)

Validation selection: `pretrained`. Deployment choice: `raw` (raw is retained unless val improves).

Same YOLOv8m SHA256, conf=0.25, NMS IoU=0.60, imgsz=640. Retention/recall at conf=0.40 and IoU=0.50.

Exploratory demo40 only; car/truck GT. Val has only one small GT box. Original test baseline was already reported, so this is not a pristine holdout study.

## val

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 51.97 | 0.0 | 0.0 | 61.43 | 91.43 |
| pretrained | 49.82 | -2.15 | 0.0 | 53.59 | 88.57 |
| lora | 49.04 | -2.93 | 0.0 | 51.89 | 91.43 |

## train

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 15.64 | 0.0 | 7.24 | 22.3 | 41.85 |
| pretrained | 14.08 | -1.56 | 7.44 | 19.77 | 40.09 |
| lora | 13.04 | -2.6 | 6.9 | 18.5 | 39.65 |
