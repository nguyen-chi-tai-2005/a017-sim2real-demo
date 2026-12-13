# Sim2Real Studio — Thu Hẹp Khoảng Cách Miền (Sim2Real Style Transfer) & Đánh Giá Chất Lượng Pre-label

**Đội 017 · AI Phượng Hoàng · Mã đề tài: `N3-10B` · AI20K Build Phase Cohort 5 (`A-017`)**

![Sim2Real Studio Thumbnail](N3-10B-sim2real-style-transfer/deliverables/thumbnail/thumbnail_final.jpg)

> **Mô tả ngắn dự án (Phoenix Portal):**  
> **Sim2Real Studio** là hệ thống chuyển đổi phong cách ảnh giao thông mô phỏng (`Virtual KITTI 2`, `SHIFT`) sang miền camera hành trình thực tế (`BDD100K` — chuẩn 10 lớp 2D Bounding Box), kết hợp cơ chế bảo vệ hình học vật thể (**Condition-Matched FDA**, **Soft-FDA + Dashcam ISP**, **FLUX.2 Klein Harmonized ★**) và cổng lọc nhất quán nhãn (**Consistency Gate**) để nâng chất lượng gán nhãn tự động (**Pre-labeling**) cho quy trình rà soát trên **CVAT**. Dự án kiểm chứng minh bạch trên hai luồng độc lập: **Luồng 1** (giữ cố định detector `YOLOv8m` khóa SHA-256 trên 52 ảnh Sim đa thời tiết) và **Luồng 2** (huấn luyện detector `YOLOv8n` trên Sim và chấm trực tiếp trên 150 ảnh `BDD100K` thật, tăng `+0.46 pp` mAP và `+15.28 pp` Precision/Retention).

---

## Liên kết Nhanh & Hồ sơ Bàn giao (BTC Build Phase Checklist)

| Hạng mục bắt buộc | Liên kết trực tiếp trong Repository `main` |
|---|---|
| **1. Source Code toàn dự án** | [`N3-10B-sim2real-style-transfer/`](N3-10B-sim2real-style-transfer/) (`src/`, `app/`, `configs/`, `tools/`, `tests/`) |
| **2. Live MVP / Web Demo (`Sim2Real Studio`)** | Điểm vào Cloud 0-GPU: [`N3-10B-sim2real-style-transfer/app/demo.py`](N3-10B-sim2real-style-transfer/app/demo.py) · [Hướng dẫn chạy & deploy](#4-hướng-dẫn-chạy-demo--tái-lập-nhanh) |
| **3. Video Demo (`≤ 3 phút`)** | [`sim2real_studio_promo_demo.mp4`](N3-10B-sim2real-style-transfer/docs/demo/sim2real_studio_promo_demo.mp4) |
| **4. Ảnh đại diện (Thumbnail Demo Day)** | [`thumbnail_final.jpg`](N3-10B-sim2real-style-transfer/deliverables/thumbnail/thumbnail_final.jpg) · [`thumbnail_final.png`](N3-10B-sim2real-style-transfer/deliverables/thumbnail/thumbnail_final.png) |
| **5. Sơ đồ kiến trúc hệ thống** | [Mục 2 bên dưới](#2-kiến-trúc-hệ-thống-end-to-end) & [Mục 3 Báo cáo cuối kỳ](N3-10B-sim2real-style-transfer/docs/19_final_report.md#3-kiến-trúc-end-to-end) |
| **6. Báo cáo cuối kỳ & Tài liệu đặc tả / thiết kế** | **[`docs/19_final_report.md`](N3-10B-sim2real-style-transfer/docs/19_final_report.md)** · [Danh mục đầy đủ 20 tài liệu thiết kế](#5-danh-mục-tài-liệu-đặc-tả-thiết-kế-kiểm-thử--nhật-ký-tuần) |
| **7. Tài liệu kiểm thử (`78/78` Pytest PASS)** | **[`docs/20_testing.md`](N3-10B-sim2real-style-transfer/docs/20_testing.md)** · [`tests/`](N3-10B-sim2real-style-transfer/tests/) |
| **8. Nhật ký tuần (`Tuần 01 → Tuần 05`)** | [Tuần 01](nhat-ky-tuan/tuan-01.md) · [Tuần 02](nhat-ky-tuan/tuan-02.md) · [Tuần 03](nhat-ky-tuan/tuan-03.md) · [Tuần 04](nhat-ky-tuan/tuan-04.md) · **[Tuần 05](nhat-ky-tuan/tuan-05.md)** |

---

## 1. Đội ngũ Thực hiện — AI Phượng Hoàng (`A-017`)

| Thành viên | GitHub | Vai trò trong Đề tài Sim2Real (`N3-10B`) & Giai đoạn Gán nhãn CVAT |
|---|---|---|
| **Nguyễn Chí Tài** | [`@nguyen-chi-tai-2005`](https://github.com/nguyen-chi-tai-2005) | **Nhóm trưởng · Lead 1:** Thiết kế giao thức đánh giá 2D BBox 10 lớp `BDD100K`, tái cân bằng dữ liệu `W2 Balanced Core`, khóa SHA-256 Pre-labeler, Consistency Gate, huấn luyện & chấm điểm Luồng 1 + Luồng 2, tích hợp `main`. |
| **Đặng Anh Tuyền** | [`@tuyenda2011`](https://github.com/tuyenda2011) | **Lead 2:** Phát triển nhánh Diffusion / ControlNet, chẩn đoán hình học VAE, kiến trúc **FLUX.2 Klein 4B NF4 Harmonized ★** (`SegFormer + Edge Gate + Laplacian Rollback` & `Seed Policy` 0-GT), giao diện Showcase, Video Demo & Thumbnail. |
| **Phạm Anh Tuấn** | [`@AnhTuan2003ml`](https://github.com/AnhTuan2003ml) | **TV3 (Data Engineering):** Chuẩn hóa đa nguồn `VKITTI2` (6 thời tiết) + `SHIFT` + `BDD100K` về COCO 10 lớp, kiểm soát chống rò rỉ `Scene/Video ID` và ghép `329` cặp điều kiện ánh sáng/thời tiết Sim–Real. |
| **Nguyễn Cao Ngọc Đức** | [`@ducnguyen-ai`](https://github.com/ducnguyen-ai) | **TV4 (FDA & CycleGAN):** Triển khai baseline `FDA`, đối chứng `Random FDA` vs `Condition-Matched FDA`, huấn luyện `CycleGAN` (20 epochs), đo kiểm `Clean-FID` và `Canny Edge Recall`. |
| **Phạm Thị Lương** | [`@luw369`](https://github.com/luw369) | **TV5 (QA, Visualization & CVAT):** Trực quan hóa lưới 3 cột `TP/FP/FN` (Luồng 1 & ảnh thật `BDD100K` Luồng 2), phân tích chuyên sâu 242 vật thể nhỏ (`< 32² px`), thiết lập Project CVAT `TrafficDet-sim2real` & bảng kiểm định `cvat_audit_sheet.csv`. |

---

## 2. Kiến trúc Hệ thống End-to-End

Ảnh mô phỏng (`VKITTI2`, `SHIFT`) có nhãn hộp 2D chính xác nhưng khác biệt lớn với camera hành trình thật (`BDD100K`) về phổ màu, độ phơi sáng và nhiễu cảm biến. Ngược lại, các mô hình sinh ảnh mạnh dễ làm biến dạng, xóa vật thể nhỏ hoặc vẽ thêm xe/biển báo ảo (*Realism–Faithfulness Trade-off*), khiến nhãn gốc bị lệch.

Kiến trúc của nhóm tách bạch quá trình chuyển phong cách bảo toàn cấu trúc (ô **① → ②**) và kiểm định độc lập trên hai luồng (**Luồng 1: ③A → ④A** và **Luồng 2: ③B → ④B**) trước khi xuất sang **Sim2Real Studio & CVAT** (ô **⑤**):

```mermaid
flowchart TD
    D["① Chuẩn bị dữ liệu chống rò rỉ (0 Leakage)<br/>Ảnh Sim (VKITTI2 + SHIFT) + COCO 10 lớp + Manifest train / val / test"]
    R["BDD100K Style Ref (240 ảnh)<br/>Ghép điều kiện ánh sáng / thời tiết"]
    S["② Chuyển phong cách bảo toàn hình học<br/>Sim gốc · Condition-Matched FDA · Soft-FDA ISP · Hybrid ControlNet · FLUX.2 Klein Harmonized ★"]
    E["BDD100K Real Val độc lập (150 ảnh thật)<br/>3,524 GT boxes phủ đủ 10/10 lớp"]
    F["Kiểm định chất lượng ảnh (Image QA)<br/>Clean-FID vs 150 ảnh BDD100K thật<br/>Canny Edge Recall & cờ biến dạng trong BBox"]
    P["③A Luồng 1 — Cố định Detector<br/>YOLOv8m khóa cứng SHA-256 (imgsz=1280) dự đoán Trước / Sau"]
    Q["④A Đánh giá trên GT Sim (Test-52)<br/>mAP@[50:95] · mAP@50 · Precision · Recall · Consistency Gate"]
    T["③B Luồng 2 — Downstream Sim2Real<br/>Lọc nhãn bằng Consistency Gate → Huấn luyện YOLOv8n (156 ảnh train)"]
    U["④B Đánh giá trực tiếp trên BDD100K Real Val<br/>mAP@[50:95] · AP_small · Precision/Retention · Recall"]
    V["⑤ Trình diễn & Rà soát Nhãn<br/>Streamlit Sim2Real Studio (0-GPU) · Xuất gói Pre-label COCO 1.0 lên CVAT"]

    D --> S
    R --> S
    S -->|"Cùng 52 ảnh test & image_id"| P
    P --> Q
    D -->|"GT Sim tương ứng"| Q
    S -->|"156 ảnh split train"| T
    D -->|"Nhãn train gốc"| T
    T --> U
    E -->|"Ảnh & GT thật"| U
    S --> F
    E -->|"Đối chiếu phân bố ảnh thật"| F
    Q --> V
    U --> V
    F --> V
```

### Điểm nhấn kỹ thuật của các nhánh chuyển phong cách
- **Condition-Matched FDA (`β=0.01`) & Soft-FDA + Dashcam ISP (`0` GPU):** Thay biên độ tần số thấp bằng ảnh `BDD100K` cùng điều kiện sáng trong khi giữ nguyên 100% pha Fourier; biến thể `Soft-FDA ISP` dùng cửa sổ Gaussian mượt kết hợp mô phỏng cảm biến dashcam giúp khử `-49.16` điểm nhiễu quầng màu `Clean-FID` mà không cần GPU.
- **FLUX.2 Klein 4B NF4 Harmonized ★ (Training-free):** Sinh ảnh chân thực trong 4 bước, sau đó dùng **`SegFormer-B0 + Edge Gate + 4-level Laplacian Pyramid`** chặn đồ vật ảo giác ngoài nền, khôi phục xe bị xóa trong cụm chồng lấn và giữ nguyên 100% pixel Klein ở vùng an toàn; đi kèm **`Seed Policy` không dùng GT** tự động chọn seed không làm mất box.
- **Consistency Gate (`src/evaluation/consistency_gate.py`):** Cổng kiểm định độ giữ nhãn ở `IoU ≥ 0.50`, loại bỏ các hộp GT bị mất cấu trúc sau dịch ảnh trước khi huấn luyện detector Luồng 2.

---

## 3. Kết quả Thực nghiệm Chính & Giới hạn Minh bạch

Toàn bộ số liệu dưới đây được trích xuất trực tiếp từ các tệp JSON đã lưu trong [`N3-10B-sim2real-style-transfer/outputs/metrics/`](N3-10B-sim2real-style-transfer/outputs/metrics/) và đồng bộ 100% với **[Báo cáo cuối kỳ (`docs/19_final_report.md`)](N3-10B-sim2real-style-transfer/docs/19_final_report.md)**.

### 3.1. Luồng 1 — Giữ cố định Detector trên `W2 Balanced TEST` (`52` ảnh, `1,222` GT, `6` lớp)

*Cấu hình khóa cứng:* `yolov8m.pt` (`SHA-256: 5d4a90cd...e4fe5`), `imgsz=1280`, `--infer-coco-rider`, điểm vận hành `conf ≥ 0.40`, `IoU ≥ 0.50`; `Clean-FID` đo với cùng `150` ảnh `BDD100K Real Val`.

| Phương pháp | mAP@[50:95] (%) ↑ | mAP@50 (%) ↑ | Precision (%) ↑ | Recall (%) ↑ | Gate giữ nhãn (%) ↑ | Clean-FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Sim gốc (`VKITTI2 + SHIFT`)** | 7.07 | 10.29 | 87.12 | 26.02 | 30.52 | 210.51 |
| **Condition-Matched FDA (`β=0.01`)** | **7.19** (`+0.12`) | **10.46** (`+0.17`) | 86.70 | 25.61 | 28.81 | 263.21 |
| **Soft-FDA + Dashcam ISP (`0` GPU)** | 6.70 | 9.94 | **87.39** | 24.96 | 28.89 | 214.05 |
| **Hybrid FDA → SD1.5 ControlNet + Protect** | 4.72 (`-2.35`) | 7.60 | 85.33 | 20.95 | 22.91 | 246.98 |
| **FLUX.2 Klein Harmonized · màu dashcam** | 6.42 | 9.59 | 83.11 | 25.37 | 28.48 | **204.50** (`-6.01`) |
| **FLUX.2 Klein Harmonized ★ · màu Klein** | 6.77 | 9.71 | 83.25 | **26.02** | **29.21** *(Top 1 stylized)* | 205.96 (`-4.55`) |

- *Ghi nhận bổ sung:* Trên bộ pilot phát triển cấu hình (`TEST 8`), `Klein Harmonized ★` đạt **`54.14%` mAP** so với `51.22%` của Sim gốc (`+2.92 pp`). Trên `36` ảnh test đối chứng riêng của TV4, ghép điều kiện cho FDA nâng `Canny Edge Recall` từ `94.15%` lên **`95.98%`** và giảm ảnh bị cảnh báo biến dạng biên trong box từ `6` xuống **`2` ảnh** (so với `23` ảnh cảnh báo của `CycleGAN 20 epochs`).

### 3.2. Luồng 2 — Huấn luyện Detector trên Sim & Chấm trên Ảnh Thật `BDD100K Real Val` (`150` ảnh, `3,524` GT, `10/10` lớp)

*Cấu hình đối chứng:* `YOLOv8n` (`25` epochs, `seed=42`) huấn luyện trên cùng `156` ảnh `W2 Balanced TRAIN` (`1,557` GT; `Consistency Gate` giữ `758/1,557` GT cho FDA và `742/1,557` GT cho Soft-FDA ISP).

| Dữ liệu huấn luyện (`YOLOv8n · 25 ep`) | mAP@[50:95] (%) ↑ | Thay đổi mAP | mAP@50 (%) ↑ | AP_small (%) ↑ | Precision / Retention (%) ↑ | Recall (%) ↑ | Nhãn rác FP (`conf≥0.4`) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Sim gốc (`156` ảnh)** | 4.83 | — | 8.01 | **0.57** | 25.64 (`950/3,705`) | **26.96** | 2,755 |
| **2. Condition-Matched FDA (`β=0.01`) + Gate** | **5.29** | **`+0.46 pp`** | **8.76** (`+0.75`) | 0.53 | 37.66 (`865/2,297`) | 24.55 | 1,432 (`-1,323`) |
| **3. Soft-FDA + Dashcam ISP + Gate** | 5.03 | `+0.20 pp` | 8.63 (`+0.62`) | 0.52 | **40.92** (`854/2,087`, **`+15.28 pp`**) | 24.23 | **1,233** (**`-1,522`**) |

### 3.3. Hạn chế Thực nghiệm & Ranh giới Diễn giải (Scientific Honesty)

1. **Đánh đổi Precision – Recall ở Luồng 2:** `FDA + Gate` và `Soft-FDA ISP + Gate` tăng `mAP` (`+0.46 pp`) và giảm mạnh nhãn rác `FP` (`-1,323` đến `-1,522` box), nhưng làm giảm `Recall` (`26.96% → 24.55% / 24.23%`) và giảm nhẹ `AP_small` (`0.57% → 0.53% / 0.52%`). Hiệu quả tiết kiệm công gán nhãn thực tế phụ thuộc tỷ lệ chi phí giữa *xóa/sửa box sai* và *vẽ bù box thiếu*.
2. **Ranh giới tập Validation miền thật & Độ lệch lớp:** Tập `BDD100K Real Val` (`150` ảnh, 10 lớp) đồng thời được dùng làm tập validation chọn checkpoint `best.pt` khi train `YOLOv8n`; cần thêm một tập test thật độc lập và chạy nhiều `seed` để xác nhận độ tổng quát. Ngoài ra, do tập Sim train chỉ có 6 lớp và lệch nhiều về `car`, 4 lớp (`pedestrian`, `rider`, `train`, `traffic sign`) có `AP = 0` ở cả ba cấu hình.
3. **Các hạng mục chưa có số liệu xác nhận:** Chưa có benchmark Luồng 2 cho `Klein Harmonized`, `Hybrid ControlNet` và `CycleGAN`; chưa có checkpoint `Klein Edit LoRA`; và bảng kiểm định `40` ảnh [`cvat_audit_sheet.csv`](N3-10B-sim2real-style-transfer/outputs/metrics/cvat_audit_sheet.csv) hiện chưa điền số đếm chấm tay thực tế của annotator trên CVAT.

---

## 4. Hướng dẫn Chạy Demo & Tái lập Nhanh

Ứng dụng **Sim2Real Studio** được thiết kế **100% Offline / 0-GPU Ready**: toàn bộ cặp ảnh đối chiếu (`W2 TEST-52`, `Klein TEST 8 / VAL 8`, `BDD100K Real`) và bảng JSON metrics đã được đóng gói sẵn trong repo để mở tức thời trên mọi máy hoặc trên Cloud.

### 4.1. Chạy Giao diện Web Demo (`Sim2Real Studio`) trên máy Local

```bash
# Cài bộ thư viện nhẹ (không cần PyTorch / CUDA, mất ~15 giây)
pip install -r requirements.txt

# Mở ứng dụng Sim2Real Studio (giao diện Showcase mặc định)
streamlit run N3-10B-sim2real-style-transfer/app/demo.py
```

- **Giao diện mặc định (`Showcase`):** Gồm 3 trang tinh gọn `Overview`, `Live Demo` (kéo thanh trượt Trước/Sau, bật/tắt hộp `TP/FP/FN` & `GT`) và `Results`.
- **Chế độ Phân tích Kỹ thuật Chuyên sâu (`Mentor Showcase`):** Bấm nút **"Mở màn hình kỹ thuật"** ở cuối mục `Results` (hoặc truy cập `?view=legacy`) để xem kính lúp soi vật thể nhỏ `2×–6×`, triptych cơ chế rollback 3 bước của `FLUX.2 Klein ★` và biểu đồ phân rã theo lớp.

### 4.2. Chạy Bộ Kiểm thử Tự động (`78` Test Cases)

```bash
cd N3-10B-sim2real-style-transfer
pytest -q
# Kết quả mong đợi: 78 passed
```

*(Nếu muốn chạy lại toàn bộ pipeline sinh ảnh `FDA`, `ControlNet`, `FLUX.2 Klein` hoặc train `YOLOv8n` trên GPU, cài đầy đủ `pip install -r N3-10B-sim2real-style-transfer/requirements.txt` và xem hướng dẫn chi tiết tại [`N3-10B-sim2real-style-transfer/README.md`](N3-10B-sim2real-style-transfer/README.md) và [`docs/09_demo_portable.md`](N3-10B-sim2real-style-transfer/docs/09_demo_portable.md)).*

---

## 5. Danh mục Tài liệu Đặc tả, Thiết kế, Kiểm thử & Nhật ký Tuần

### A. Báo cáo Tổng kết, Đặc tả Kiến trúc & Kiểm thử (`N3-10B-sim2real-style-transfer/docs/`)
- **Báo cáo cuối kỳ (Tổng hợp toàn dự án):** [`docs/19_final_report.md`](N3-10B-sim2real-style-transfer/docs/19_final_report.md)
- **Tài liệu kiểm thử & QA (`78/78` pytest):** [`docs/20_testing.md`](N3-10B-sim2real-style-transfer/docs/20_testing.md)
- **Nghiên cứu nền tảng & Kế hoạch thiết kế:**
  - [`docs/01_research_report.md`](N3-10B-sim2real-style-transfer/docs/01_research_report.md) — Tổng quan nghiên cứu Sim2Real & đề xuất cải tiến
  - [`docs/02_week1_team_plan.md`](N3-10B-sim2real-style-transfer/docs/02_week1_team_plan.md) — Kế hoạch kỹ thuật 3 tuần cho 5 thành viên
  - [`docs/03_git_workflow_5_members.md`](N3-10B-sim2real-style-transfer/docs/03_git_workflow_5_members.md) — Quy trình phân nhánh Git chống xung đột
  - [`docs/09_week2_mvp_and_completion_plan.md`](N3-10B-sim2real-style-transfer/docs/09_week2_mvp_and_completion_plan.md) — Đặc tả kiến trúc mở rộng Tuần 2 & Luồng 2
  - [`docs/09_demo_portable.md`](N3-10B-sim2real-style-transfer/docs/09_demo_portable.md) — Thiết kế đóng gói Portable Demo & khóa mã băm trọng số
- **Tài liệu thiết kế & Bàn giao theo từng phân hệ chuyên môn:**
  - *Phân hệ Dữ liệu (TV3):* [`docs/TV3_DATA_PIPELINE.md`](N3-10B-sim2real-style-transfer/docs/TV3_DATA_PIPELINE.md) · [`docs/TV3_week2_delivery.md`](N3-10B-sim2real-style-transfer/docs/TV3_week2_delivery.md) · [`configs/taxonomy_bdd100k.yaml`](N3-10B-sim2real-style-transfer/configs/taxonomy_bdd100k.yaml)
  - *Phân hệ Diffusion & FLUX.2 Klein Harmonized (Lead 2):* [`docs/04`](N3-10B-sim2real-style-transfer/docs/04_lead2_local_run.md) · [`docs/05`](N3-10B-sim2real-style-transfer/docs/05_lead2_week1_handoff_week2_plan.md) · [`docs/10`](N3-10B-sim2real-style-transfer/docs/10_lead2_protection_pilot.md) · [`docs/11`](N3-10B-sim2real-style-transfer/docs/11_lead2_hybrid_fda.md) · [`docs/12`](N3-10B-sim2real-style-transfer/docs/12_lead2_vae_geometry_diagnostics.md) · [`docs/13`](N3-10B-sim2real-style-transfer/docs/13_lead2_background_hybrid.md) · [`docs/14`](N3-10B-sim2real-style-transfer/docs/14_lead2_lora_finetune.md) · [`docs/15`](N3-10B-sim2real-style-transfer/docs/15_lead2_week2_handoff.md) · [`docs/18_lead2_klein_harmonized_handoff.md`](N3-10B-sim2real-style-transfer/docs/18_lead2_klein_harmonized_handoff.md)
  - *Phân hệ FDA & CycleGAN (TV4):* [`docs/07_tv4_fda_integration.md`](N3-10B-sim2real-style-transfer/docs/07_tv4_fda_integration.md) · [`docs/16_tv4_week2_handoff.md`](N3-10B-sim2real-style-transfer/docs/16_tv4_week2_handoff.md)
  - *Phân hệ Pre-labeling & Đánh giá Luồng 1 + Luồng 2 (Lead 1):* [`docs/06_lead1_week1_handoff_eval_report.md`](N3-10B-sim2real-style-transfer/docs/06_lead1_week1_handoff_eval_report.md) · [`docs/16_lead1_week2_eval_luong1_luong2_report.md`](N3-10B-sim2real-style-transfer/docs/16_lead1_week2_eval_luong1_luong2_report.md)
  - *Phân hệ QA `TP/FP/FN`, Vật thể Nhỏ & CVAT (TV5):* [`docs/08_tv5_qa_report.md`](N3-10B-sim2real-style-transfer/docs/08_tv5_qa_report.md) · [`docs/17_tv5_week2_qa_cvat_demo_report.md`](N3-10B-sim2real-style-transfer/docs/17_tv5_week2_qa_cvat_demo_report.md)

### B. Nhật ký Tuần & Hồ sơ Quản lý Dự án từ Tuần 01 đến Tuần 05
- **[Nhật ký Tuần 01 (`09–15/11/2026`)](nhat-ky-tuan/tuan-01.md):** Gán nhãn & kiểm tra chéo `200/200` ảnh CVAT (`100` SEG Task 196 + `100` BBox/Polygon/Polyline Task 56).
- **[Nhật ký Tuần 02 (`16–22/11/2026`)](nhat-ky-tuan/tuan-02.md):** Hoàn thành & review `300/300` ảnh (`10/10` job) cho hai bài toán `HumanPose` (Task 371) và `HumanFace` (Task 442).
- **[Nhật ký Tuần 03 (`23–29/11/2026`)](nhat-ky-tuan/tuan-03.md):** Gán nhãn `CUBOID3D` theo track ID (Task 620 — `200` frame) và rà soát nghiệm thu chất lượng.
- **[Nhật ký Tuần 04 (`30/11–06/12/2026` & bàn giao MVP `08–09/12`)](nhat-ky-tuan/tuan-04.md):** Nghiên cứu đề tài Sim2Real, lập kế hoạch 3 tuần và hợp nhất thành công MVP `demo40` của cả 5 thành viên.
- **[Nhật ký Tuần 05 (`07–13/12/2026`)](nhat-ky-tuan/tuan-05.md):** Mở rộng bộ dữ liệu cân bằng `W2 Balanced Core`, đột phá `FLUX.2 Klein Harmonized ★`, hoàn tất benchmark Luồng 1 & Luồng 2 trên ảnh thật `BDD100K`, kiểm thử `78/78` pytest và đóng gói hồ sơ nộp cuối kỳ.
- **Tài liệu quy trình gán nhãn giai đoạn 1:** [Problem backlog](problem-backlog.md) · [Sổ quyết định](so-quyet-dinh.md) · [Hướng dẫn áp dụng guideline](tai-lieu/huong-dan-ap-dung.md).

---

*Repository chính thức: https://github.com/AI20K-Build-Phase-Cohort-5/A-017*
