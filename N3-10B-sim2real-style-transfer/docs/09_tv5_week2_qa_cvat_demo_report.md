# TV5 — Báo cáo QA Tuần 2: Phân tích Lỗi Đa Phương pháp, Kiểm định CVAT & Demo Luồng 2

**Ngày lập:** 10/12/2026 · **Phụ trách:** TV5 *(Lead 1 — Nguyễn Chí Tài thực hiện thay toàn bộ phần việc Tuần 2)*  
**Nhánh làm việc:** `feat/tv5-qa-visualization`

---

## 1. Sản phẩm Bàn giao Tuần 2 của TV5

1. **Module Phân tích Lỗi Đa Phương pháp & Bảng Kiểm định CVAT ([`src/qa/cvat_audit_analytics.py`](../src/qa/cvat_audit_analytics.py)):**
   - Đối chiếu đồng thời `TP / FP / FN` và vật thể nhỏ (`< 32×32 px`, `n = 242`) cho cả 5 cấu hình: `Raw Sim`, `FDA β=0.005`, `FDA β=0.01`, `FDA β=0.03`, và `SD1.5 + ControlNet (s=0.40)`.
   - Xuất bảng kiểm định phân tầng 40 ảnh [`outputs/metrics/cvat_audit_sheet.csv`](../outputs/metrics/cvat_audit_sheet.csv) (`P1_high=13`, `P2_medium=5`, `P3_low=22`) kèm sẵn cột đếm tay trên CVAT (`human_keep_boxes`, `human_adjust_boxes`, `human_delete_boxes`, `human_add_boxes`) và hàm `compute_human_cvat_summary()` đối chiếu `Human CVAT Retention Rate` với `Auto Retention Rate`.
   - Xuất file tổng hợp JSON [`outputs/metrics/tv5_week2_qa_summary.json`](../outputs/metrics/tv5_week2_qa_summary.json) và 3 file CSV lỗi vật thể nhỏ riêng cho FDA (`small_object_errors_fda_{0.005,0.01,0.03}.csv`) — đóng trọn hạn chế #4 của Tuần 1.
2. **Bộ Ảnh Đối chiếu 3 Cột `TP/FP/FN` & Mẫu Trực quan Luồng 2 trên Ảnh Thật `BDD100K`:**
   - Xuất đủ `40` ảnh đối chiếu 3 cột `FDA β=0.01` (`outputs/qa_vis_fda_0.01/`), đồng thời lưu sẵn mẫu **ca cứu vật thể nhỏ tiêu biểu của FDA** (`docs/qa_samples_fda/compare_Scene02_clone_Camera_0_rgb_00218_rescue.jpg`) trực tiếp trong Git.
   - Xuất **`4` ảnh đối chiếu Luồng 2 trên ảnh thật `BDD100K`** (`docs/qa_samples_luong2/`) đặt song song 3 cột: `[1. Sim Raw YOLOv8n] | [2. Sim FDA+Gate YOLOv8n] | [3. YOLOv8m Ref 7-class]` phục vụ trình diễn offline.
3. **Nâng cấp Ứng dụng Streamlit Offline ([`app/demo.py`](../app/demo.py), [`app/demo_data.py`](../app/demo_data.py)):**
   - Giữ nguyên 100% 4 tab đối chiếu Hybrid/LoRA của Lead 2 và bổ sung **Tab thứ 5: `"Luồng 2 · BDD100K & Week 2"`** hiển thị:
     - Bảng xếp hạng Luồng 1 (`demo40`, kèm `Label Preservation %`).
     - Độ phủ `10/10` lớp `BDD100K` Tuần 2 của TV3 (`329` Sim + `150` Real Val, `0` leakage).
     - Kết quả Luồng 2 Downstream Pilot & thư viện ảnh thực `BDD100K` (`docs/qa_samples_luong2/`).
     - Bảng phân tích lỗi vật thể nhỏ đa phương pháp & tiến độ phân tầng CVAT.
4. **Bộ Kiểm thử Tự động ([`tests/test_tv5_qa_week2.py`](../tests/test_tv5_qa_week2.py), [`tests/test_demo_app.py`](../tests/test_demo_app.py)):** Kiểm chứng toàn bộ logic ghép cặp lỗi vật thể nhỏ, tính `Human CVAT Retention Rate`, và các loader của Streamlit Demo.

---

## 2. Phân tích Lỗi Vật thể Nhỏ (`< 32×32 px`, n = 242) Xuyên suốt Các Phương pháp

Số liệu trích từ [`outputs/metrics/tv5_week2_qa_summary.json`](../outputs/metrics/tv5_week2_qa_summary.json) tại ngưỡng chuẩn `conf >= 0.40`, `IoU >= 0.50` trên các lớp có GT (`car`, `truck`):

| Phương pháp | `TP` | `FP` | `FN` | `FN nhỏ` (`<32²`) | `FP nhỏ` | `Auto Retention (%)` | Số ảnh cứu (`rescue`) | Số ảnh giảm (`degraded`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw Sim (`demo40`)** | 175 | 20 | 276 | 219 (90.50%) | 4 | 89.74% | — | — |
| **FDA (`beta=0.005`)** | 172 | 18 | 279 | 221 (91.32%) | 3 | 90.53% | 1 | 5 |
| **FDA (`beta=0.01`)** | 172 | 21 | 279 | 221 (91.32%) | 4 | 89.12% | 2 | 6 |
| **FDA (`beta=0.03`)** | 171 | **14** | 280 | **219 (90.50%)** | **1** | **92.43%** | **6** | 9 |
| **SD1.5 + ControlNet (`s=0.40`)** | 157 | 16 | 294 | 224 (92.56%) | 3 | 90.75% | 4 | **16** |

### Các ca tiêu biểu rút ra từ phân tích định tính:
- **Ca cứu vật thể nhỏ tiêu biểu (FDA Rescue):** `Scene02_clone_Camera_0_rgb_00218.jpg` (`train`, `4` xe nhỏ): `Raw Sim` chỉ bắt đúng `1` box (`TP=1`), sau `FDA β=0.01` tăng lên **`TP=3`** (cứu thêm `2` box trong đó có xe nhỏ), vượt `ControlNet` (`TP=2`). Đã lưu mẫu tại [`docs/qa_samples_fda/compare_Scene02_clone_Camera_0_rgb_00218_rescue.jpg`](qa_samples_fda/compare_Scene02_clone_Camera_0_rgb_00218_rescue.jpg).
- **5 ca suy giảm vật thể nhỏ tiêu biểu của ControlNet (nhưng FDA giữ nguyên 100%):** `Scene20_..._00119.jpg` (`31` xe nhỏ), `Scene01_..._00008.jpg` (`29` xe nhỏ), `Scene01_..._00013.jpg` (`29` xe nhỏ), `Scene01_..._00259.jpg` (`7` xe nhỏ), `Scene01_..._00285.jpg` (`6` xe nhỏ) — cả 5 ảnh này `ControlNet` đều làm tăng `FN_small` (`+1`), trong khi `FDA β=0.01` giữ `delta_fn_small = 0`. Điều này trực quan hóa rõ lý do nhánh Lead 2 Tuần 2 phát triển `instance_protect` và `Background-Only Hybrid`.

---

## 3. Quy trình Kiểm định Human-in-the-loop trên CVAT (`TrafficDet-sim2real`)

1. **4 gói Pre-label COCO 1.0 đã sẵn sàng nạp 1-click** trong `outputs/prelabels/cvat_coco10/`:
   - `cvat_demo40_before_raw_coco10.json` (`223` box — Sim gốc)
   - `cvat_demo40_fda_0.01_coco10.json` (FDA `β=0.01`)
   - `cvat_demo40_sd15_controlnet_coco10.json` (`SD1.5 + ControlNet`)
   - `cvat_real_bdd100k_ref40_coco10.json` (`431` box trên `7` lớp từ `40` ảnh thực `BDD100K`)
2. **Thứ tự rà soát ưu tiên trong `outputs/metrics/cvat_audit_sheet.csv`:**
   - **Nhóm `P1_high` (`13` ảnh):** Tập trung toàn bộ ca cứu/suy giảm vật thể nhỏ và các ảnh có mật độ `>= 8` xe nhỏ — bắt buộc rà trước trong 10–15 phút.
   - **Nhóm `P2_medium` (`5` ảnh)** & **Nhóm `P3_low` (`22` ảnh):** Rà tiếp để đạt đủ `30–40` ảnh kiểm định cuối kỳ.
   - Sau khi điền 4 cột `human_{keep,adjust,delete,add}_boxes`, gọi `compute_human_cvat_summary("outputs/metrics/cvat_audit_sheet.csv")` để xuất tự động `Human Strict Retention %` và `Human Usable Retention %`.

---

## 4. Khung Trình diễn Cuối kỳ (7 Slide — 6 Phút + Demo Sống Offline)

1. **Slide 1 — Bài toán & Quy chuẩn:** Sim2Real Style Transfer cho Pre-labeling 10 lớp `BDD100K`, khóa checkpoint `yolov8m.pt` bằng SHA-256.
2. **Slide 2 — Dữ liệu & Ghép cặp Điều kiện (TV3):** Từ `demo40` (Tuần 1) → mở rộng **`329` ảnh Sim (`10/10` lớp) + `150` ảnh `BDD100K Val` thật (`10/10` lớp)** với `329` cặp điều kiện (`0` leakage).
3. **Slide 3 — Hai hướng Style Transfer & Bảo vệ Vật thể nhỏ (TV4 & Lead 2):** `FDA` (`+0.28% ΔmAP`, `-19.54 Clean-FID`, `44.57%` Label Preservation) vs `ControlNet` + `Smoothstep Protect` (`+1.19% AP_small`) & `Background Hybrid` (`val mAP 51.53%`).
4. **Slide 4 — Phân tích Lỗi Vật thể Nhỏ (TV5):** So sánh `242` xe nhỏ (`FDA` chỉ mất `2` xe nhỏ, `ControlNet` mất `5` xe nhỏ trên `16` ảnh giảm), chiếu ca cứu `Scene02_..._00218`.
5. **Slide 5 — Kiểm chứng Luồng 2 & Miền Thực `BDD100K` (Lead 1):** Pilot `YOLOv8n` đối chứng trên `Scene20` & `40` ảnh thực `BDD100K` + trần `431` box (`7` lớp) sẵn sàng CVAT.
6. **Slide 6 — Demo Trực tiếp (`streamlit run app/demo.py`):** Kéo thanh trượt đối chiếu ảnh (Tab 1) → Bảng điểm & KID (Tab 2) → Kiểm tra `TP/FP/FN` (Tab 3) → **Tab 5 Luồng 2 & ảnh thật `BDD100K`**.
7. **Slide 7 — Hạn chế Trung thực & Hướng mở rộng:** Ghi rõ giới hạn `train` 2/10 lớp của `sim_week2_merged`, lệnh 1-click chạy trọn bộ `329` ảnh khi đồng bộ ảnh Drive cục bộ (`python -m src.evaluation.week2_full_runner`).

---

## 5. Lệnh Tái lập Chuẩn (TV5)

```bash
cd N3-10B-sim2real-style-transfer

# 1. Tạo lại bảng kiểm định CVAT & thống kê vật thể nhỏ đa phương pháp
python -m src.qa.cvat_audit_analytics \
  --gt data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json \
  --pred-raw outputs/prelabels/demo40_before_yolov8m.json \
  --method fda_0005=outputs/prelabels/tv4_demo40/fda_0.005.json \
  --method fda_001=outputs/prelabels/tv4_demo40/fda_0.01.json \
  --method fda_003=outputs/prelabels/tv4_demo40/fda_0.03.json \
  --method controlnet=outputs/prelabels/demo40_after_sd15_controlnet_yolov8m.json

# 2. Mở Dashboard Streamlit Offline (5 tabs, không cần GPU)
streamlit run app/demo.py

# 3. Kiểm thử tự động
pytest -q
```
