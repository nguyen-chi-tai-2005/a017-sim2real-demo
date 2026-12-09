# Lead 2: paired style-transfer ablation (32 images)

Validation selection: `fda`. Deployment choice: `raw` (raw is retained unless val improves).

Same YOLOv8m SHA256, conf=0.25, NMS IoU=0.60, imgsz=640. Retention/recall at conf=0.40 and IoU=0.50.

Exploratory demo40 only; car/truck GT. Val has only one small GT box. Original test baseline was already reported, so this is not a pristine holdout study.

## val

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 51.97 | 0.0 | 0.0 | 61.43 | 91.43 |
| fda | 51.58 | -0.39 | 0.0 | 60.06 | 91.43 |
| geometry_resize_only | 51.64 | -0.33 | 0.0 | 59.36 | 91.43 |
| vae_resize_mode | 51.03 | -0.94 | 0.0 | 55.82 | 88.57 |
| vae_resize_sample | 51.03 | -0.94 | 0.0 | 55.82 | 88.57 |
| vae_pad_mode | 52.35 | 0.38 | 0.0 | 59.04 | 91.43 |
| vae_pad_sample | 52.39 | 0.42 | 0.0 | 59.13 | 91.43 |
| hybrid_resize_off | 47.72 | -4.25 | 0.0 | 49.05 | 91.43 |
| hybrid_resize_smoothstep | 47.74 | -4.23 | 0.0 | 49.12 | 91.43 |
| hybrid_pad_off | 48.79 | -3.18 | 0.0 | 52.21 | 91.43 |
| hybrid_pad_smoothstep | 48.58 | -3.39 | 0.0 | 51.71 | 91.43 |

## train

| Method | mAP50:95 | Delta vs raw (pp) | AP_small | AP_medium | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw | 15.64 | 0.0 | 7.24 | 22.3 | 41.85 |
| fda | 15.75 | 0.11 | 8.14 | 22.23 | 42.29 |
| geometry_resize_only | 15.4 | -0.24 | 8.07 | 21.77 | 42.73 |
| vae_resize_mode | 16.22 | 0.58 | 6.48 | 23.82 | 40.53 |
| vae_resize_sample | 16.24 | 0.6 | 6.5 | 23.85 | 40.53 |
| vae_pad_mode | 15.68 | 0.04 | 8.86 | 22.02 | 41.41 |
| vae_pad_sample | 15.61 | -0.03 | 8.88 | 21.98 | 41.41 |
| hybrid_resize_off | 13.18 | -2.46 | 4.83 | 18.34 | 36.56 |
| hybrid_resize_smoothstep | 12.74 | -2.9 | 4.18 | 18.24 | 36.56 |
| hybrid_pad_off | 14.86 | -0.78 | 6.87 | 21.52 | 40.53 |
| hybrid_pad_smoothstep | 14.85 | -0.79 | 6.7 | 21.77 | 37.44 |
