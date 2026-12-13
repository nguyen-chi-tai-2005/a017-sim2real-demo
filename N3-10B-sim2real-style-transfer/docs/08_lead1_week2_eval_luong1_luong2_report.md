# Lead 1 — Báo cáo Tổng hợp Đánh giá Tuần 2: Luồng 1, Luồng 2, Ablation & Kiểm định Toàn vẹn

**Ngày lập:** 10/12/2026 · **Phụ trách:** Nguyễn Chí Tài (**Lead 1** — Pre-label, Đánh giá & Quản trị `main`)  
**Nhánh làm việc:** `feat/lead1-eval-prelabel`  
**Nguồn số liệu hợp nhất:** [`outputs/metrics/week2_consolidated_summary.json`](../outputs/metrics/week2_consolidated_summary.json) & [`week2_consolidated_summary.md`](../outputs/metrics/week2_consolidated_summary.md)

---

## 1. Tóm tắt Sản phẩm Bàn giao Tuần 2 của Lead 1

1. **Module Kiểm định Toàn vẹn & Hợp nhất Số liệu Toàn Nhóm ([`src/evaluation/week2_consolidate.py`](../src/evaluation/week2_consolidate.py)):**
   - Tự động kiểm chứng mã băm `SHA-256` của checkpoint `yolov8m.pt` (`5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`) xuyên suốt cả 5 giai đoạn thực nghiệm Tuần 2 của **Lead 2** (`demo40`, `hybrid_fda`, `geometry`, `background`, `lora`): **5/5 khớp 100%, 0 cảnh báo toàn vẹn**.
   - Tự động kiểm toán gói dữ liệu 10/10 lớp Tuần 2 của **TV3** (`sim_week2_bdd10.json`, `bdd100k_real_val/annotations.json`, `week2_condition_pairs.json`, `week2_fda_329_report.json`).
   - Hợp nhất toàn bộ bảng điểm thành 1 nguồn sự thật duy nhất (`outputs/metrics/week2_consolidated_summary.{json,md}`) phục vụ đồng thời Báo cáo Cuối và Dashboard Streamlit của **TV5**.
2. **Hoàn thiện Kiểm định `Consistency Gate` cho nhánh FDA (`outputs/metrics/consistency_demo40_fda_{0.005,0.01,0.03}.json`):**
   - Đo trực tiếp *Label Preservation Rate* (`IoU >= 0.50`, cùng lớp) cho cả 3 mức $\beta$ của TV4 để đối chứng sòng phẳng với `SD1.5 + ControlNet` của Lead 2.
3. **Sửa lỗi đường dẫn Ultralytics 8.4.x trong [`src/evaluation/sim2real_downstream.py`](../src/evaluation/sim2real_downstream.py) & Chạy thực nghiệm Luồng 2 Pilot (`YOLOv8n`, 25 epochs, MPS GPU, seed 42):**
   - Khắc phục lỗi đường dẫn tương đối `runs/detect/...` khi gọi `model.train(project=...)` bằng `project_dir.resolve()` + `model.trainer.save_dir`.
   - Huấn luyện đối chứng song song `detector_sim_raw` vs `detector_sim_fda_gated` (`FDA β=0.01 + Consistency Gate`) và chấm trên cả tập kiểm thử ẩn `Scene20` (`demo40 test`) lẫn chuyển giao sang `40` ảnh thực `BDD100K` (`bdd100k_fda_ref40`).
4. **Đóng gói đủ 4 bộ Pre-label COCO 1.0 nạp 1-click vào CVAT cho TV5 (`outputs/prelabels/cvat_coco10/`):**
   - `cvat_demo40_before_raw_coco10.json` (`223` box), `cvat_demo40_fda_0.01_coco10.json`, `cvat_demo40_sd15_controlnet_coco10.json`, và `cvat_real_bdd100k_ref40_coco10.json` (`431` box trên `7` lớp thực, gồm `5` `rider`).
5. **Trình chạy 1 lệnh cho gói 329 ảnh 10 lớp + 150 ảnh `BDD100K Val` thật ([`src/evaluation/week2_full_runner.py`](../src/evaluation/week2_full_runner.py)):**
   - Tự động kiểm tra sẵn sàng thư mục ảnh từ Google Drive nhóm và chạy trọn chuỗi `Condition-Matched FDA -> Luồng 1 (329 ảnh, 10/10 lớp) -> Consistency Gate -> Luồng 2 (150 ảnh BDD100K Val thật) -> Hợp nhất`.

---

## 2. Kết quả Định lượng Luồng 1 — Bảng Xếp hạng Tổng hợp (`demo40`, 40 ảnh, 451 GT)

Toàn bộ các dòng dưới đây dùng chung checkpoint khóa **`yolov8m.pt`** (`SHA-256 = 5d4a90cd...e4fe5`), `conf=0.25`, `nms_iou=0.60`, `imgsz=640`, chuẩn hóa GT `Van -> car`, cạnh tối thiểu `4 px`, `Retention / Recall` tại `conf >= 0.40, IoU >= 0.50`:

| Phương pháp | Phụ trách | `mAP@[50:95]` | $\Delta\text{mAP}$ | `mAP@50` | `AP_small` (`n=242`) | `AP_medium` (`n=153`) | `AP_large` (`n=56`) | `Retention@0.5` | `Recall@0.5` | `Label Pres.` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw Sim (`VKITTI2 demo40`)** | Baseline | 20.58 | +0.00 | 33.58 | 5.89 | 25.41 | 38.47 | 89.74% | 38.80% | — |
| **FDA (`beta=0.005`, `ref40`)** | TV4 | 20.33 | -0.25 | 33.50 | **6.31** *(+0.42)* | 25.20 | 38.34 | 90.53% | 38.14% | **45.23%** (204/451) |
| **FDA (`beta=0.01`, `ref40`)** | TV4 | **20.86** | **+0.28** | **34.78** *(+1.20)* | 5.67 | **26.40** *(+0.99)* | 38.14 | 89.12% | 38.14% | 44.57% (201/451) |
| **FDA (`beta=0.03`, `ref40`)** | TV4 | 17.76 | -2.82 | 31.50 | 5.16 | 21.54 | 38.55 | **92.43%** | 37.92% | 43.90% (198/451) |
| **SD1.5 + ControlNet (`s=0.40, off`)** | Lead 2 | 17.12 | -3.46 | 28.41 | 4.30 | 20.79 | 38.08 | 90.75% | 34.81% | 39.47% (178/451) |
| **SD1.5 ControlNet (`s=0.40, smoothstep`)** | Lead 2 (W2) | 17.43 | -3.16 | 29.36 | 4.98 *(+0.68 vs off)* | 20.89 | 37.81 | 90.34% | 35.25% | — |
| **SD1.5 ControlNet (`s=0.30, smoothstep`)** | Lead 2 (W2) | 17.87 | -2.72 | 30.36 | 5.49 *(+1.19 vs off)* | 21.02 | **39.06** | 90.45% | 35.70% | — |

### 2.1. Tổng hợp Ablation Tuần 2 của Lead 2 trên `train/val` (32 ảnh, không chạm `test`)
Kiểm toán độc lập trên gói [`outputs/metrics/lead2_week2/`](../outputs/metrics/lead2_week2/README.md):

| Cấu hình (`train/val` paired, 32 ảnh) | `val mAP@[50:95]` (`n=8`) | $\Delta$ vs Raw (`val`) | `train mAP@[50:95]` (`n=24`) | `train AP_small` | `KID × 1000` ↓ (`32` vs `32`) | Nhận định Kỹ thuật (Lead 1) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Raw Sim` | 51.97 | 0.00 | 15.64 | 7.24 | 77.00 | Baseline gốc |
| `FDA (beta=0.01)` | **51.58** | -0.39 | 15.75 *(+0.11)* | 8.14 | — | Giữ cấu trúc mạnh, nhanh (`0.39s/ảnh`), giảm Clean-FID `-19.54` (`395.91 → 376.37`) |
| `Hybrid FDA → ControlNet (pad, off)` | 48.79 | -3.18 | 14.86 | 6.87 | — | Đưa vào Diffusion vẫn làm giảm chi tiết xe trung bình/nhỏ |
| **`Hybrid Background-Only (FDA obj + Diff bg)`** | **51.53** | **-0.44** | **15.90** *(+0.26)* | **8.72** *(+1.48)* | — | Phục hồi `+2.74 pp` trên `val` so với Hybrid không bảo vệ; chỉ kém FDA `-0.05 pp` (dùng GT mask, chưa áp trực tiếp cho ảnh không nhãn) |
| `ControlNet Pretrained` | 49.82 | -2.15 | 14.08 | 7.44 | **70.41** | Giảm KID `-6.60` so với Raw Sim |
| `ControlNet + BDD100K LoRA pilot` | 49.04 | -2.93 | 13.04 | 6.90 | 71.27 | Giảm denoising MSE (`0.2261 → 0.2230`), nhưng chưa vượt Pretrained trên mAP/KID |

**Kết luận Khoa học Luồng 1:**
1. **`FDA (beta=0.01)`** là phương pháp duy nhất đạt $\Delta\text{mAP}_{50:95} > 0$ (`+0.28%`), $\Delta\text{mAP}_{50} = +1.20\%$, đồng thời đạt *Label Preservation Rate* **`44.57%`–`45.23%`** (cao hơn `+5.10` đến `+5.76` điểm phần trăm so với `ControlNet s=0.40`).
2. **Bảo vệ vật thể nhỏ (`--protect-small smoothstep`)** của Lead 2 phục hồi rõ rệt `AP_small` trên `demo40` (`4.30% → 4.98%` ở `s=0.40` và `5.49%` ở `s=0.30`), còn **Background-Only Hybrid** phục hồi gần tuyệt đối `val mAP` (`51.53%` vs `51.58%` của FDA) và đẩy `train AP_small` lên **`8.72%`**.

---

## 3. Kiểm toán Gói Dữ liệu 10/10 Lớp Tuần 2 của TV3 (VĐ-1)

Từ [`src/evaluation/week2_consolidate.py`](../src/evaluation/week2_consolidate.py) trên gói bàn giao của TV3 ([`docs/05_tv3_week2_delivery.md`](05_tv3_week2_delivery.md)):
- **`sim_week2_merged` (`sim_week2_bdd10.json`):** **`329` ảnh**, **`3,576` GT boxes**, phủ đủ **`10/10` lớp `BDD100K`** từ 4 nguồn (`vkitti2: 180`, `shift: 80`, `carla: 40`, `urbansyn: 29`).
- **`bdd100k_real_val` (`annotations.json`):** **`150` ảnh thực**, **`3,524` GT boxes** sau chuẩn hóa, phủ đủ **`10/10` lớp `BDD100K`** (`car: 1533`, `traffic sign: 646`, `pedestrian: 480`, `traffic light: 474`, `bicycle: 107`, `truck: 91`, `rider: 76`, `bus: 56`, `motorcycle: 46`, `train: 15`).
- **Ghép cặp Điều kiện (`week2_condition_pairs.json`):** `329/329` cặp khớp `exact_weather_and_timeofday` với `115` ảnh thực tham chiếu độc nhất (`mean_luminance_abs_diff = 20.308`), **`0` rò rỉ dữ liệu** (`num_real_filtered_for_leakage = 0`) so với `bdd100k_real_val`.
- **Lưu ý phương pháp luận quan trọng (ghi rõ để tránh ngộ nhận):**
  - Trong `sim_week2_merged`, tập `train` (`108` ảnh `VKITTI2`) và `test` (`36` ảnh `VKITTI2`) vẫn chỉ có **`2/10` lớp** (`car`, `truck`); toàn bộ `10/10` lớp tập trung ở tập `val` (`185` ảnh gồm `VKITTI2 val + SHIFT + CARLA + UrbanSyn`) theo quy ước giữ nguồn mở rộng ngoài `train` của TV3.
  - Ảnh nhị phân (`329` Sim + `150` Real Val + `240` Style Ref) nằm trên Google Drive nhóm (`https://drive.google.com/drive/folders/1zd_v-n1IosEtcr-8tXcWm3Lv1bu4_WMV`), chưa đồng bộ về máy cục bộ tại thời điểm chạy báo cáo này do giới hạn quota API Drive.

---

## 4. Kết quả Thực nghiệm Luồng 2 Downstream Pilot (`YOLOv8n`, 25 epochs, MPS)

Huấn luyện song song 2 detector `YOLOv8n` cùng siêu tham số (`epochs=25`, `imgsz=640`, `batch=8`, `seed=42`, `device=mps`) trên `demo40 train` (`24` ảnh):
- **Detector A (`detector_sim_raw`):** Huấn luyện trên `Sim Raw` (`227` GT boxes).
- **Detector B (`detector_sim_fda_gated`):** Huấn luyện trên `FDA beta=0.01` sau khi lọc nhãn bằng `Consistency Gate` (`IoU >= 0.50`, cùng lớp).

### 4.1. Đánh giá trên Tập Ẩn `Scene20` (`demo40 test`, 8 ảnh, 189 GT)
| Chỉ số (`protocol = luong2_real_target`) | Detector A (`Sim Raw`) | Detector B (`FDA β=0.01 + Gate`) | Chênh lệch ($\Delta$) |
| :--- | ---: | ---: | ---: |
| **`mAP@[50:95]` (%)** | 38.03 | **38.04** | **+0.01** |
| **`mAP@50` (%)** | 46.53 | 46.52 | -0.01 |
| **`AP_small` (`n=133`)** | 1.88 | 1.88 | +0.00 |
| **`AP_large` (`n=14`)** | 66.72 | 66.72 | +0.00 |
| **`Retention @0.5` (%)** | 84.21 (32/38) | 84.21 (32/38) | +0.00 |

### 4.2. Kiểm định Chuyển giao Miền Thực trên `40` ảnh `BDD100K` (`bdd100k_fda_ref40`)
| Detector đánh giá trên `40` ảnh `BDD100K` thật | Tổng box (`conf>=0.25`) | Box sẵn sàng CVAT (`conf>=0.40`) | Trung bình box/ảnh | Số lớp phát hiện |
| :--- | ---: | ---: | ---: | ---: |
| `YOLOv8n` — Detector A (`Sim Raw` 24 imgs) | 394 | 281 | 7.03 | 8 (chủ yếu `car=169`, `truck=24`) |
| `YOLOv8n` — Detector B (`FDA β=0.01 + Gate` 24 imgs) | 392 | 280 | 7.00 | 8 (ổn định tương đương, `-0.03` box/ảnh) |
| *Trần tham chiếu:* `YOLOv8m` (`--infer-coco-rider`, COCO-80) | 559 | **431** | **10.78** | **7 lớp chuẩn** (gồm `73 pedestrian`, `5 rider`, `255 car`, `58 traffic light`) |

**Nhận xét Luồng 2 Pilot:** Ở quy mô pilot nhỏ (`24` ảnh `train`, chỉ có `car`/`truck`), `FDA β=0.01 + Consistency Gate` giữ nguyên hiệu năng downstream không làm suy giảm độ chính xác trên cả tập ẩn (`+0.01 pp`) lẫn miền thực `BDD100K`, chứng minh pipeline Luồng 2 hoạt động thông suốt đầu-cuối (end-to-end). Để thấy chênh lệch miền rõ rệt hơn trên đủ 10 lớp, bước tiếp theo là chạy đúng 1 lệnh trên bộ `329` ảnh Sim + `150` ảnh `BDD100K Val` có nhãn GT thật của TV3.

---

## 5. Lệnh Tái lập Chuẩn (Reproducibility)

```bash
cd N3-10B-sim2real-style-transfer

# 1. Hợp nhất & kiểm toán toàn vẹn số liệu toàn nhóm
python -m src.evaluation.week2_consolidate

# 2. Sau khi chép thư mục data/ ảnh từ Drive TV3 về máy, chạy trọn Luồng 1 (329 ảnh 10 lớp) + Luồng 2 (150 ảnh BDD100K Val)
python -m src.evaluation.week2_full_runner --device mps --epochs 25

# 3. Chạy kiểm thử tự động toàn repo
pytest -q
```
