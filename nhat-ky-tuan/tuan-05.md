# Nhật ký tuần 05 · 07/12–13/12/2026

**Đội:** AI Phượng Hoàng · **Mã repo:** A-017

**Báo cáo:** Tổng kết tuần 05 và hoàn thiện sản phẩm cuối kỳ · **Ngày cập nhật:** 13/12/2026

**Nhóm trưởng:** Nguyễn Chí Tài (@nguyen-chi-tai-2005)

## Phạm vi công việc tuần 05

Trong tuần 05 (07/12–13/12/2026), đội tiếp tục triển khai đề tài **Sim2Real Style Transfer & Pre-label Quality Evaluation** từ mốc MVP `demo40` sang tập dữ liệu đa thời tiết và đánh giá trên ảnh thật `BDD100K`. Các đầu việc chính gồm:

- Mở rộng dữ liệu từ 40 ảnh `VKITTI2` (2 lớp) sang bộ dữ liệu đa nguồn `VKITTI2 + SHIFT`, sau đó chia lại bộ lõi cân bằng 6 lớp (`W2 Balanced Core`, 260 ảnh, tách theo scene/video để tránh rò rỉ dữ liệu) cùng 240 ảnh `BDD100K` tham chiếu và 150 ảnh `BDD100K Real Val` có nhãn đủ 10 lớp.
- Chạy đối chứng các nhánh chuyển phong cách: `Condition-Matched FDA (β=0.01)`, `Soft-FDA + Dashcam ISP`, `CycleGAN (20 epoch)`, `Hybrid FDA → SD1.5 ControlNet + Protect` và `FLUX.2 Klein Harmonized`.
- Hoàn tất hai luồng đánh giá định lượng: **Luồng 1** giữ cố định `YOLOv8m` (khóa SHA-256) trên 52 ảnh Sim test và đo `Clean-FID` với 150 ảnh `BDD100K` thật; **Luồng 2** huấn luyện `YOLOv8n` trên 156 ảnh Sim train kết hợp `Consistency Gate` và chấm trên 150 ảnh `BDD100K Real Val`.
- Hoàn thiện giao diện trình diễn Streamlit (`app/demo.py`, `app/showcase.py`, `app/mentor_showcase.py`), video demo dưới 3 phút, ảnh thumbnail, [báo cáo cuối kỳ](../N3-10B-sim2real-style-transfer/docs/11_final_report.md) và [tài liệu kiểm thử](../N3-10B-sim2real-style-transfer/docs/12_testing.md).

## Phân công và kết quả từng thành viên

| Thành viên | Vai trò tuần 05 | Công việc đã thực hiện và sản phẩm trên `main` |
|---|---|---|
| Nguyễn Chí Tài (@nguyen-chi-tai-2005) | Nhóm trưởng, Lead 1 (Dữ liệu cân bằng, Luồng 1 & Luồng 2, tích hợp `main`) | Viết [`rebalance_week2_splits.py`](../N3-10B-sim2real-style-transfer/src/data/rebalance_week2_splits.py) tạo bộ `W2 Balanced Core` (260 ảnh: 156 train / 52 val / 52 test, 6 lớp có GT ở train và test). Chạy benchmark Luồng 1 (`YOLOv8m imgsz=1280`, khóa SHA-256) và `Clean-FID` cho 6 cấu hình trên 52 ảnh test. Huấn luyện và chấm Luồng 2 (`YOLOv8n`, 25 epoch) trên 150 ảnh `BDD100K Real Val`: `FDA + Gate` đạt 5,29% mAP (+0,46 đpt), `Soft-FDA ISP + Gate` đạt 40,92% precision (+15,28 đpt, giảm 1.522 FP). Tổng hợp tài liệu kiểm thử, cập nhật `README.md` và merge các nhánh vào `main`. |
| Đặng Anh Tuyền (@tuyenda2011) | Lead 2 (Diffusion, ControlNet, FLUX.2 Klein Harmonized, giao diện & media) | Thực hiện chuỗi chẩn đoán hình học VAE, thử nghiệm chỉ chỉnh nền và LoRA pilot ([`docs/archive/15_lead2_week2_handoff.md`](../N3-10B-sim2real-style-transfer/docs/archive/15_lead2_week2_handoff.md)). Xây dựng nhánh `FLUX.2 Klein 4B NF4 Harmonized` dùng `SegFormer-B0 + Edge Gate + Laplacian Pyramid`, cân bằng màu `CIE Lab` và chính sách chọn seed không dùng GT ([`docs/10_lead2_klein_harmonized_handoff.md`](../N3-10B-sim2real-style-transfer/docs/10_lead2_klein_harmonized_handoff.md)). Chạy đủ 52 ảnh `W2 Balanced TEST` trên GPU RTX 4050 (đạt Clean-FID 204,50 ở bản màu dashcam và 205,96 ở bản màu Klein; Gate 29,21%). Hoàn thiện `showcase.py`, video demo và ảnh thumbnail. |
| Phạm Anh Tuấn (@AnhTuan2003ml) | TV3 (Chuẩn hóa dữ liệu đa nguồn & ghép cặp điều kiện) | Chuẩn hóa gói dữ liệu tuần 2 gồm 329 ảnh Sim (`VKITTI2` 6 thời tiết + `SHIFT`, 3.576 GT), 240 ảnh `BDD100K` tham chiếu và 150 ảnh `BDD100K Real Val` (10 lớp). Tạo manifest 329 cặp ghép điều kiện ánh sáng/thời tiết Sim–Real (`mean Δluma = 20,308`, tách biệt với tập `Real Val`), bàn giao tại [`docs/05_tv3_week2_delivery.md`](../N3-10B-sim2real-style-transfer/docs/05_tv3_week2_delivery.md). |
| Nguyễn Cao Ngọc Đức (@ducnguyen-ai) | TV4 (FDA, CycleGAN & QA ảnh) | Chạy đối chứng `Random FDA` và `Condition-Matched FDA (β=0.01)` trên 329 ảnh Sim; huấn luyện `CycleGAN` (20 epoch) và sinh 36 ảnh test. Đo `Clean-FID` và `Canny Edge Recall` trên 36 ảnh test: ghép điều kiện nâng Edge Recall từ 94,15% lên 95,98%, giảm Clean-FID từ 283,33 xuống 278,24 và giảm số ảnh có cờ biến dạng biên từ 6 xuống 2 ảnh (so với 23 ảnh ở CycleGAN). Chi tiết tại [`docs/07_tv4_week2_handoff.md`](../N3-10B-sim2real-style-transfer/docs/07_tv4_week2_handoff.md). |
| Phạm Thị Lương (@luw369) | TV5 (QA TP/FP/FN, vật thể nhỏ & CVAT) | Phân tích 242 vật thể nhỏ (`< 32² px`), dựng bộ ảnh đối chiếu 3 cột `TP/FP/FN` cho Luồng 1 và ảnh minh họa trên `BDD100K` thật cho Luồng 2 (`docs/qa_samples_luong2/`). Lập bảng ưu tiên kiểm định CVAT 40 ảnh ([`cvat_audit_sheet.csv`](../N3-10B-sim2real-style-transfer/outputs/metrics/cvat_audit_sheet.csv)) và gói 431 pre-label `COCO 1.0`, bàn giao tại [`docs/09_tv5_week2_qa_cvat_demo_report.md`](../N3-10B-sim2real-style-transfer/docs/09_tv5_week2_qa_cvat_demo_report.md). |

## Diễn tiến công việc theo mốc thời gian

- **07–09/12/2026:** Merge đủ 5 nhánh thành viên cho mốc MVP `demo40`, khóa mã băm SHA-256 cho `yolov8m.pt` và hoàn thiện các module ghép cặp điều kiện (`condition_matching.py`) cùng pipeline Luồng 2 (`sim2real_downstream.py`).
- **10–11/12/2026:** Tích hợp gói dữ liệu và kết quả tuần 2 của TV3, TV4, TV5 và Lead 2. Khi kiểm toán tự động bằng `test_week2_consolidate.py`, đội phát hiện bản gộp 329 ảnh ban đầu chỉ có 2 lớp (`car`, `truck`) trong tập `train` và `test`, còn các ảnh đa lớp dồn vào `val`. Lead 1 tách lại thành bộ `W2 Balanced Core` (260 ảnh: 156 train / 52 val / 52 test) để cả `train` và `test` đều có đủ 6 lớp GT mà không rò rỉ scene/video.
- **12/12/2026:** Lead 2 hoàn thiện `FLUX.2 Klein Harmonized` (PR #3, PR #4) và chạy xong toàn bộ 52 ảnh `W2 Balanced TEST`. Lead 1 chạy xong `Condition-Matched FDA`, `Soft-FDA + Dashcam ISP`, `Hybrid ControlNet + Protect`, đo `Clean-FID` chung cho cả 6 cấu hình và hoàn tất huấn luyện Luồng 2 trên 150 ảnh `BDD100K Real Val`.
- **13/12/2026:** Hợp nhất báo cáo cuối kỳ (`docs/11_final_report.md`), video demo, ảnh thumbnail, bổ sung tài liệu kiểm thử (`docs/12_testing.md`, 78/78 test đạt), cấu hình chạy demo không cần GPU và cập nhật `README.md` gốc.

## Tóm tắt kết quả thực nghiệm và hạn chế ghi nhận

- **Luồng 1 (52 ảnh `W2 Balanced TEST`, 1.222 GT, 6 lớp, `YOLOv8m` cố định):**
  - `Condition-Matched FDA (β=0.01)` đạt mAP@[.50:.95] cao nhất là **7,19%** (+0,12 đpt so với 7,07% của Sim gốc) và mAP@50 là **10,46%**.
  - `Soft-FDA + Dashcam ISP` đạt precision cao nhất (**87,39%**) và giảm Clean-FID xuống **214,05** (thấp hơn mức 263,21 của FDA thường).
  - `FLUX.2 Klein Harmonized` đạt Clean-FID thấp hơn Sim gốc (**204,50** ở bản màu dashcam và **205,96** ở bản màu Klein, so với 210,51 của Sim gốc), giữ recall **26,02%** (318 TP) và Gate **29,21%**, trong khi mAP@[.50:.95] là **6,77%**.
- **Luồng 2 (`YOLOv8n` huấn luyện trên 156 ảnh Sim, chấm trên 150 ảnh `BDD100K Real Val`, 3.524 GT, 10 lớp):**
  - `FDA β=0.01 + Gate` tăng mAP@[.50:.95] từ **4,83%** lên **5,29%** (+0,46 đpt) và mAP@50 từ **8,01%** lên **8,76%**.
  - `Soft-FDA ISP + Gate` tăng precision tại ngưỡng conf ≥ 0,40 từ **25,64%** lên **40,92%** (+15,28 đpt), giảm số box FP từ 2.755 xuống 1.233.
- **Hạn chế đã ghi nhận:** Ở Luồng 2, recall giảm từ 26,96% xuống 24,55% (`FDA + Gate`) và 24,23% (`Soft-FDA ISP + Gate`), `AP_small` giảm nhẹ từ 0,57% xuống 0,53% và 0,52%. Bốn lớp không có trong Sim train (`pedestrian`, `rider`, `train`, `traffic sign`) đều có AP bằng 0. Tập `BDD100K Real Val` được dùng đồng thời để chọn checkpoint `best.pt` trong lúc huấn luyện và chấm điểm cuối; bảng kiểm định tay CVAT 40 ảnh hiện chưa có số đếm thực tế của annotator.

## Trạng thái hạng mục bàn giao cuối kỳ

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Mã nguồn trên nhánh `main` | Hoàn thành | 78/78 bài kiểm thử `pytest` đạt |
| `README.md` và sơ đồ kiến trúc | Hoàn thành | Đã cập nhật tại [`README.md`](../README.md) |
| Báo cáo cuối kỳ và tài liệu thiết kế | Hoàn thành | [`docs/11_final_report.md`](../N3-10B-sim2real-style-transfer/docs/11_final_report.md) và bộ tài liệu `01`–`18` |
| Tài liệu kiểm thử | Hoàn thành | [`docs/12_testing.md`](../N3-10B-sim2real-style-transfer/docs/12_testing.md) |
| Nhật ký tuần 01–05 | Hoàn thành | `nhat-ky-tuan/tuan-01.md` đến `tuan-05.md` |
| Video demo, slides thuyết trình và ảnh thumbnail | Hoàn thành | Đã lưu trên `main` (`docs/demo/`, `deliverables/slides/`, `deliverables/thumbnail/`) |
| Link MVP live | Hoàn thành | Đã triển khai giao diện Streamlit 0-GPU (`app/demo.py`) và nộp trên Phoenix Portal |
