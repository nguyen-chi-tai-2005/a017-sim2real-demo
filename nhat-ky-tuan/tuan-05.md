# Nhật ký tuần 05 · 07/12–13/12/2026

**Đội:** AI Phượng Hoàng · **Mã repo:** A-017  
**Báo cáo:** Tổng kết Tuần 05 & Hoàn thiện Hồ sơ Nộp Cuối kỳ Build Phase · **Ngày cập nhật:** 13/12/2026  
**Nhóm trưởng:** Nguyễn Chí Tài (@nguyen-chi-tai-2005)

---

## 1. Mục tiêu Tuần 05

Tuần 05 (`07/12 – 13/12/2026`) là tuần nước rút khép kín toàn bộ đề tài **N3-10B — Sim2Real Style Transfer & Pre-label Quality Evaluation** từ bản MVP `demo40` lên quy mô thực nghiệm đa thời tiết & kiểm chứng trực tiếp trên ảnh thật `BDD100K`, đồng thời hoàn thiện bộ hồ sơ nộp cuối kỳ trên **Phoenix Portal** trước hạn chót **23:00 ngày 13/12/2026**.

Các mục tiêu trọng tâm gồm:
1. Mở rộng dữ liệu từ gói `demo40` (2 lớp) lên bộ dữ liệu đa nguồn `VKITTI2 + SHIFT` và tách lại bộ lõi cân bằng 6 lớp (`W2 Balanced Core` — `260` ảnh, `0` rò rỉ scene/video) kèm `240` ảnh `BDD100K Style Ref` và `150` ảnh `BDD100K Real Val` (đủ `10/10` lớp).
2. Thực nghiệm và đối chứng công bằng các họ mô hình chuyển phong cách: **Condition-Matched FDA (`β=0.01`)**, **Soft-FDA + Dashcam ISP (`0` GPU)**, **CycleGAN (20 epochs)**, **Hybrid FDA → SD1.5 ControlNet + Object Protection**, và **FLUX.2 Klein Harmonized ★** (cơ chế `Klein-First Selective Rollback` + `Seed Policy` không dùng GT).
3. Chạy trọn vẹn hai luồng đánh giá định lượng: **Luồng 1** (giữ cố định pre-labeler `YOLOv8m` khóa `SHA-256` trên `52` ảnh test 6 lớp + đo `Clean-FID` với `150` ảnh thật) và **Luồng 2** (huấn luyện đối chứng `YOLOv8n` trên `156` ảnh Sim train + `Consistency Gate`, chấm trực tiếp trên `150` ảnh `BDD100K Real Val` thật).
4. Thiết kế lại ứng dụng **Sim2Real Studio** (`app/demo.py`, `app/showcase.py`, `app/mentor_showcase.py`) sẵn sàng deploy Live MVP 0-GPU, dựng video demo `≤ 3 phút`, ảnh thumbnail Demo Day, báo cáo cuối kỳ [`docs/19_final_report.md`](../N3-10B-sim2real-style-transfer/docs/19_final_report.md) và tài liệu kiểm thử [`docs/20_testing.md`](../N3-10B-sim2real-style-transfer/docs/20_testing.md).

---

## 2. Phân công và Kết quả Thực hiện theo Thành viên

| Thành viên | Vai trò trong Tuần 05 | Đầu việc đã hoàn thành & Sản phẩm bàn giao trên `main` |
|---|---|---|
| **Nguyễn Chí Tài** (`@nguyen-chi-tai-2005`) | Nhóm trưởng · Lead 1 (Evaluation, Rebalancing, Luồng 1 & Luồng 2, Tích hợp `main`) | • Xây dựng script tái cân bằng [`rebalance_week2_splits.py`](../N3-10B-sim2real-style-transfer/src/data/rebalance_week2_splits.py), khóa gói chuẩn **`W2 Balanced Core` (`260` ảnh: `156 train / 52 val / 52 test`, `0` leakage, đủ 6 lớp có GT ở cả train & test).<br>• Chạy đồng bộ benchmark **Luồng 1** (`YOLOv8m imgsz=1280 --infer-coco-rider`, khóa `SHA-256`) và `Clean-FID` cho toàn bộ 6 phương pháp trên `Test-52`.<br>• Huấn luyện và chấm điểm **Luồng 2** (`YOLOv8n`, 25 epochs) trên `150` ảnh `BDD100K Real Val` thật (`3,524` GT, 10 lớp): `FDA + Gate` đạt **`5.29%` mAP (`+0.46 pp`)**, `Soft-FDA ISP + Gate` đạt **`40.92%` Precision/Retention (`+15.28 pp`, giảm `1,522` FP)**.<br>• Nâng cấp `mentor_showcase.py`, đồng bộ báo cáo kiểm thử `20_testing.md`, `README.md` gốc và quản lý merge các nhánh lên `main`. |
| **Đặng Anh Tuyền** (`@tuyenda2011`) | Lead 2 (Diffusion / ControlNet / FLUX.2 Klein Harmonized ★ & Portable Demo) | • Nghiên cứu chuỗi chẩn đoán hình học VAE, bảo vệ vùng nền (`background hybrid`), pilot LoRA ([`docs/10`..`15`](../N3-10B-sim2real-style-transfer/docs/15_lead2_week2_handoff.md)).<br>• Phát triển nhánh đột phá **FLUX.2 Klein 4B NF4 Harmonized ★** không cần fine-tune: lọc vật thể ảo giác & khôi phục xe bị xóa bằng `SegFormer-B0 + Edge Gate + 4-level Laplacian Pyramid`, cân bằng màu `CIE Lab` và `Seed Policy` không dùng GT ([`docs/18_lead2_klein_harmonized_handoff.md`](../N3-10B-sim2real-style-transfer/docs/18_lead2_klein_harmonized_handoff.md)).<br>• Chạy trọn `52` ảnh `W2 Balanced TEST` trên GPU RTX 4050: đạt **`Clean-FID` thấp nhất bảng (`204.50` ở bản màu dashcam và `205.96` ở bản ★ màu Klein, tốt hơn cả Sim gốc `210.51`)** và đạt `Gate giữ nhãn` cao nhất nhóm stylized (`29.21%`, giữ `318/318` TP); trên pilot `TEST 8` đạt `54.14%` mAP (`+2.92 pp`).<br>• Đóng gói demo assets, giao diện `showcase.py`, video promo demo `≤ 3 phút` và thumbnail Demo Day. |
| **Phạm Anh Tuấn** (`@AnhTuan2003ml`) | TV3 (Data Engineering & Condition-Matched Manifests) | • Chuẩn hóa gói dữ liệu đa nguồn Tuần 2 (`329` ảnh Sim `VKITTI2` 6 thời tiết + `SHIFT`, `3,576` GT; `240` ảnh tham chiếu `BDD100K`; `150` ảnh `BDD100K Real Val` đủ `10/10` lớp).<br>• Sinh manifest `329` cặp ghép điều kiện thời tiết/ánh sáng Sim–Real (`mean Δluma = 20.308`, `0` trùng lặp hay rò rỉ với tập `Real Val`), bàn giao tài liệu [`docs/TV3_week2_delivery.md`](../N3-10B-sim2real-style-transfer/docs/TV3_week2_delivery.md). |
| **Nguyễn Cao Ngọc Đức** (`@ducnguyen-ai`) | TV4 (FDA, Condition-Matched FDA, CycleGAN & Image QA) | • Chạy đối chứng **Random FDA** vs **Condition-Matched FDA (`β=0.01`)** trên toàn bộ `329` ảnh Sim và huấn luyện **CycleGAN (`20` epochs)** trên dữ liệu không ghép cặp.<br>• Đo kiểm `Clean-FID` và `Canny Edge Recall` trên `36` ảnh test: chứng minh ghép theo điều kiện nâng `Edge Recall` từ `94.15%` lên **`95.98%`**, giảm `Clean-FID` từ `283.33` xuống `278.24` và giảm cảnh báo biến dạng biên trong box từ `6` xuống **`2` ảnh** (so với `23` ảnh cảnh báo của `CycleGAN`), bàn giao [`docs/16_tv4_week2_handoff.md`](../N3-10B-sim2real-style-transfer/docs/16_tv4_week2_handoff.md). |
| **Phạm Thị Lương** (`@luw369`) | TV5 (QA `TP/FP/FN`, Phân tích Vật thể Nhỏ, CVAT & Báo cáo) | • Thực hiện phân tích chuyên sâu `242` vật thể nhỏ (`area < 32² px`), xuất bộ ảnh đối chiếu 3 cột `TP/FP/FN` cho Luồng 1 và bộ minh chứng trực quan trên ảnh camera hành trình `BDD100K` thật cho Luồng 2 (`docs/qa_samples_luong2/`).<br>• Lập bảng ưu tiên kiểm định CVAT `40` ảnh (`P1/P2/P3` — [`cvat_audit_sheet.csv`](../N3-10B-sim2real-style-transfer/outputs/metrics/cvat_audit_sheet.csv)), đóng gói `431` pre-label `COCO 1.0` nạp lên CVAT và bàn giao [`docs/17_tv5_week2_qa_cvat_demo_report.md`](../N3-10B-sim2real-style-transfer/docs/17_tv5_week2_qa_cvat_demo_report.md). |

---

## 3. Dòng thời gian Tích hợp Kỹ thuật trong Tuần 05

- **07–09/12/2026 (Chốt MVP `demo-v1` & Mở cầu nối Tuần 2):**
  - Hợp nhất đủ 5 nhánh thành viên cho đợt kiểm tra MVP (`demo40`), khóa mã băm `SHA-256` cho `yolov8m.pt` và bổ sung các module ghép cặp điều kiện `condition_matching.py`, `sim2real_downstream.py` (Luồng 2).
- **10–11/12/2026 (Mở rộng dữ liệu 10 lớp, FDA/CycleGAN/Hybrid & Phát hiện lệch lớp):**
  - Tích hợp các gói bàn giao Tuần 2 của TV3, TV4, TV5 và chuỗi chẩn đoán bảo vệ hình học / LoRA pilot của Lead 2.
  - Qua kiểm toán tự động (`test_week2_consolidate.py`), nhóm phát hiện tập `train` và `test` của bản gộp `329` ảnh ban đầu chỉ rơi vào 2 lớp (`car`, `truck`) trong khi `185` ảnh đa lớp dồn vào `val`. Lead 1 viết `rebalance_week2_splits.py` tách lại bộ **`W2 Balanced Core` (`260` ảnh: `156 train / 52 val / 52 test`)** đảm bảo đủ 6 lớp có GT ở cả `train` và `test`, `0` rò rỉ scene/video.
- **12/12/2026 (Đột phá `FLUX.2 Klein Harmonized ★` & Đồng bộ 6 phương pháp trên `W2 Balanced`):**
  - Lead 2 hoàn thiện `Klein-First Selective Rollback` + `CIE Lab` + `Seed Policy` không cần GT (`PR #3`, `PR #4`) và chạy xong toàn bộ `52` ảnh `W2 Balanced TEST`.
  - Lead 1 chạy xong `Condition-Matched FDA`, `Soft-FDA + Dashcam ISP`, `Hybrid ControlNet + Protect` trên `W2 Balanced`, đo `Clean-FID` đồng bộ 6 phương pháp với `150` ảnh `BDD100K Real Val` và hoàn tất huấn luyện đối chứng **Luồng 2** trên ảnh thật.
- **13/12/2026 (Hoàn thiện Sản phẩm Trình diễn, Kiểm thử `78/78` & Đóng gói Nộp Bài):**
  - Hoàn thiện giao diện trình diễn **Sim2Real Studio** (`app/showcase.py` + `app/mentor_showcase.py`), chuẩn hóa `requirements.txt` nhẹ 0-GPU để deploy Live MVP.
  - Hợp nhất báo cáo tổng kết thực nghiệm [`docs/19_final_report.md`](../N3-10B-sim2real-style-transfer/docs/19_final_report.md), video demo `≤ 3 phút` ([`sim2real_studio_promo_demo.mp4`](../N3-10B-sim2real-style-transfer/docs/demo/sim2real_studio_promo_demo.mp4)), ảnh đại diện ([`thumbnail_final.jpg`](../N3-10B-sim2real-style-transfer/deliverables/thumbnail/thumbnail_final.jpg)), tài liệu kiểm thử [`docs/20_testing.md`](../N3-10B-sim2real-style-transfer/docs/20_testing.md) (`78/78` pytest PASS) và cập nhật `README.md` tổng thể.

---

## 4. Tóm tắt Kết quả Thực nghiệm Chính & Bài học Rút ra

1. **Luồng 1 (`W2 Balanced TEST` — 52 ảnh, 1,222 GT, 6 lớp, `YOLOv8m` cố định):**
   - **Condition-Matched FDA (`β=0.01`)** đạt `mAP@[50:95]` cao nhất (**`7.19%`**, `+0.12 pp` so với Sim gốc `7.07%`) và `mAP@50 = 10.46%` (`+0.17 pp`).
   - **Soft-FDA + Dashcam ISP (`0` GPU)** đạt `Precision` cao nhất (**`87.39%`**) và khử `-49.16` điểm nhiễu `Clean-FID` so với FDA thường (`214.05` vs `263.21`).
   - **FLUX.2 Klein Harmonized** là họ mô hình duy nhất kéo **`Clean-FID` thấp hơn cả Sim gốc** (**`204.50`** ở bản màu dashcam và **`205.96`** ở bản ★ màu Klein, so với `210.51` của Sim gốc), đồng thời giữ nguyên `Recall = 26.02%` (`318` TP) và đạt `Gate giữ nhãn` cao nhất nhóm chuyển phong cách (**`29.21%`**), trong khi `mAP@[50:95]` giảm nhẹ xuống `6.77%` (`-0.30 pp`).
2. **Luồng 2 (`YOLOv8n` train trên 156 ảnh Sim → chấm trên 150 ảnh `BDD100K Real Val` thật, 3,524 GT, 10 lớp):**
   - **Condition-Matched FDA + Consistency Gate** nâng `mAP@[50:95]` từ `4.83%` lên **`5.29%` (`+0.46 pp`)** và `mAP@50` từ `8.01%` lên **`8.76%` (`+0.75 pp`)**.
   - **Soft-FDA ISP + Consistency Gate** nâng `Precision / Retention` từ `25.64%` lên **`40.92%` (`+15.28 pp`)**, cắt giảm **`1,522` nhãn rác FP** (`2,755 → 1,233`).
   - **Nhận diện thẳng thắn giới hạn:** Cả hai cấu hình có `Recall` giảm nhẹ (`26.96% → 24.55% / 24.23%`), 4 lớp thiếu dữ liệu Sim (`pedestrian`, `rider`, `train`, `traffic sign`) vẫn có `AP = 0`, và tập `BDD100K Real Val` hiện vừa dùng chọn checkpoint `best.pt` vừa dùng chấm điểm.

---

## 5. Danh mục Sản phẩm Bàn giao Cuối kỳ (Checklist BTC)

- [x] **Mã nguồn đầy đủ trên nhánh `main`** (`78/78` bài kiểm thử tự động `pytest` đạt 100%).
- [x] **README tổng thể dự án** ([`README.md`](../README.md)) kèm kiến trúc hệ thống, bảng kết quả thật + hạn chế và hướng dẫn chạy nhanh.
- [x] **Báo cáo cuối kỳ & Tài liệu đặc tả/thiết kế** ([`docs/19_final_report.md`](../N3-10B-sim2real-style-transfer/docs/19_final_report.md) cùng bộ tài liệu `01`..`18`).
- [x] **Tài liệu kiểm thử** ([`docs/20_testing.md`](../N3-10B-sim2real-style-transfer/docs/20_testing.md)).
- [x] **Nhật ký tuần đầy đủ** (`tuan-01.md` → `tuan-05.md`).
- [x] **Video Demo `≤ 3 phút`** ([`sim2real_studio_promo_demo.mp4`](../N3-10B-sim2real-style-transfer/docs/demo/sim2real_studio_promo_demo.mp4)) & **Ảnh Thumbnail** ([`thumbnail_final.jpg`](../N3-10B-sim2real-style-transfer/deliverables/thumbnail/thumbnail_final.jpg)).
- [ ] **Hoàn tất thao tác nộp trên Phoenix Portal trước 23:00 ngày 13/12/2026:** Dán link Live MVP sau khi bấm deploy Streamlit Cloud và đính kèm link Slides thuyết trình của nhóm.
