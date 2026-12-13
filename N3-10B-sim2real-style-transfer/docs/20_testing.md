# Tài liệu Kiểm thử & Đảm bảo Chất lượng (Testing & QA Report)

**Đội 017 · AI Phượng Hoàng · Repo `A-017` (`N3-10B-sim2real-style-transfer`)**  
**Ngày cập nhật:** 13/12/2026 · **Kết quả kiểm thử tự động:** **`78/78` passed (`pytest 9.2.0`, 12 module kiểm thử)**

---

## 1. Mục tiêu và Chiến lược Kiểm thử

Hệ thống **Sim2Real Style Transfer & Pre-label Quality Evaluation** phải đảm bảo rằng việc chuyển phong cách ảnh mô phỏng (`Virtual KITTI 2`, `SHIFT`) sang miền giao thông thực (`BDD100K`) **không làm sai lệch tọa độ hộp nhãn 2D**, **không rò rỉ dữ liệu giữa các tập chia**, và **không thay đổi ngầm trọng số detector khi đo Trước/Sau**.

Chiến lược kiểm thử của nhóm gồm **5 lớp bảo vệ độc lập**:

1. **Kiểm thử chuẩn hóa dữ liệu & chống rò rỉ (Data & Anti-Leakage Tests):** Kiểm chứng ánh xạ taxonomy 10 lớp `BDD100K`, quy tắc lọc hộp suy biến `< 4 px`, tách tập `train / val / test` theo `Scene / Video ID` và phát hiện ảnh trùng lặp ở mức pixel/SHA-256 dù khác tên tệp.
2. **Kiểm thử bất biến hình học & bảo vệ vật thể (Geometry & Instance Protection Tests):** Kiểm chứng mọi phép biến đổi ảnh (`FDA`, `Soft-FDA + Dashcam ISP`, padding/cropping `ControlNet`, `Laplacian Rollback` & `Edge Gate` của `FLUX.2 Klein Harmonized ★`) giữ nguyên kích thước ảnh nguồn và hệ tọa độ `COCO xywh`.
3. **Kiểm thử toàn vẹn đánh giá & khóa mã băm (Evaluation & SHA-256 Integrity Gates):** Khóa cứng mã băm `SHA-256` cho checkpoint pre-labeler (`yolov8m.pt` — `5d4a90cd...e4fe5`), 15 tệp trọng số `FLUX.2-klein-4B-nf4` và `SegFormer-B0`; từ chối chấm điểm nếu danh sách `image_id` giữa hai phương pháp không khớp 1:1.
4. **Kiểm thử giao diện trình diễn Offline & Cloud-Ready (`Streamlit AppTest`):** Chạy giả lập toàn bộ ứng dụng `app/demo.py` (gồm cả chế độ repository vừa clone chưa có ảnh local và chế độ đối chiếu cặp ảnh) không cần GPU hay kết nối mạng.
5. **Kiểm định trực quan & QA Pre-label (`TP/FP/FN` & CVAT Audit):** Đối chiếu từng hộp `TP / FP / FN`, đo `Canny Edge Recall`, thống kê riêng nhóm vật thể nhỏ (`area < 32² px`) và xuất gói `COCO 1.0` kèm bảng rà soát `cvat_audit_sheet.csv`.

---

## 2. Tổng hợp Bộ Kiểm thử Tự động (`78` Test Cases / `12` Modules)

Toàn bộ mã kiểm thử đặt tại [`tests/`](../tests/) và chạy hoàn toàn độc lập với GPU / mạng Internet (sử dụng fixture tổng hợp và dữ liệu kiểm toán thực tế trong repo).

| STT | Module kiểm thử | Số test | Hạng mục & tính năng được kiểm chứng | Kết quả |
|---:|---|---:|---|---|
| 1 | [`tests/test_starter_kit.py`](../tests/test_starter_kit.py) | 10 | Tải cấu hình `taxonomy_bdd100k.yaml` & `experiment.yaml`; tính `mAP@[50:95]`, xử lý lớp khuyết GT (`N/A`); so sánh Trước/Sau & cổng kiểm tra toàn vẹn; `Consistency Gate`; chuẩn hóa GT (`van -> car`, `min_box_side_px=4.0`); gộp đa nguồn `VKITTI2 + SHIFT` & ghép cặp điều kiện; tách `rider` hình học; G-buffer `Depth/Seg`; pipeline Luồng 2 `sim2real_downstream.py`. | **10/10 PASS** |
| 2 | [`tests/test_tv4_style_transfer.py`](../tests/test_tv4_style_transfer.py) | 12 | `FDA` bảo toàn hình học ở mọi kích thước chẵn/lẻ/nhỏ và `β=0`; quét tham số cố định cặp ghép & cô lập ảnh lỗi; chống trùng pixel khác tên file; chống chồng lấn chuỗi video; bắt buộc khớp `image_id` khi đo `Clean-FID`; cô lập `seed` tiến trình huấn luyện `CycleGAN`; đo `Canny Edge Recall` & báo cáo cờ biến dạng biên trong BBox. | **12/12 PASS** |
| 3 | [`tests/test_hybrid_klein_isp.py`](../tests/test_hybrid_klein_isp.py) | 13 | `Soft-FDA` (`β=0` đồng nhất tuyệt đối) & `Dashcam ISP` tất định; hòa tần số thấp có chặn biên độ; `Guided Filter` & `4-level Laplacian Pyramid`; chặn vật thể ảo giác ngoài nền (`SegFormer + Edge Gate`); khôi phục xe bị xóa trong cụm chồng lấn; giữ nguyên 100% pixel Klein ngoài vùng sửa; cân bằng màu `CIE Lab` & khớp tông màu vùng rollback; `Seed Policy` không dùng GT ưu tiên không mất box → không sinh box thừa → diện tích sửa thấp nhất. | **13/13 PASS** |
| 4 | [`tests/test_instance_protect.py`](../tests/test_instance_protect.py) | 15 | Chế độ chỉ chỉnh nền giữ nguyên 100% pixel trong BBox lớn & nhỏ; bảo vệ lõi vật thể siêu nhỏ không bị pha loãng khi feathering; thứ tự chồng lấn, cắt biên ảnh và bắt lỗi tọa độ BBox / hệ số `alpha` không hợp lệ (`<0`, `>1`, `NaN`); giữ nguyên `image_id = 0` và danh mục 10 lớp chuẩn. | **15/15 PASS** |
| 5 | [`tests/test_diffusion_geometry.py`](../tests/test_diffusion_geometry.py) | 4 | Padding chia hết cho bội số VAE/UNet ở nhiều tỷ lệ khung hình khác nhau và khôi phục đúng từng pixel + tọa độ sau suy luận; báo lỗi tức thì nếu kích thước đầu ra hoặc ảnh điều kiện Canny lệch chuẩn. | **4/4 PASS** |
| 6 | [`tests/test_fda_handoff.py`](../tests/test_fda_handoff.py) | 5 | Kiểm tra hợp đồng bàn giao gói ảnh `FDA`: khớp `COCO image_id`, đường dẫn tương đối, kích thước raster và mã băm `SHA-256` ảnh nguồn; từ chối gói thiếu file, sai kích thước hoặc sai hash. | **5/5 PASS** |
| 7 | [`tests/test_lora_finetune.py`](../tests/test_lora_finetune.py) | 5 | Chống rò rỉ `split / group / SHA-256` trước khi huấn luyện LoRA; kiểm tra byte thực tế của manifest dữ liệu; nạp adapter offline tường minh và kiểm chứng digest tham số gốc bị đóng băng (`frozen base weights`). | **5/5 PASS** |
| 8 | [`tests/test_demo_data.py`](../tests/test_demo_data.py) | 5 | Ưu tiên đọc tệp thực nghiệm đang hoạt động trước gói nén `.zip`; cấm tự ý thay thế bằng lần chạy tương tự hoặc trộn ảnh `test` vào `train/val`; ghép đúng `1-1` `TP/FP/FN` theo lớp và độ tự tin giảm dần; phân biệt ảnh có `0 GT` hợp lệ với lỗi thiếu tệp nhãn. | **5/5 PASS** |
| 9 | [`tests/test_demo_app.py`](../tests/test_demo_app.py) | 2 | Kiểm thử giao diện `Streamlit AppTest` trên `app/demo.py`: (a) kho mã vừa clone chưa tải ảnh vẫn mở đủ điều hướng và hướng dẫn cài đặt không văng ngoại lệ; (b) nạp cặp ảnh đối chiếu, đổi chế độ xem *Thanh trượt / Song song* và lọc `train / val` cập nhật đúng số lượng. | **2/2 PASS** |
| 10 | [`tests/test_tv5_qa_week2.py`](../tests/test_tv5_qa_week2.py) | 3 | Phân tích đa phương pháp cho nhóm vật thể nhỏ, sinh bảng `cvat_audit_sheet.csv`, tổng hợp chỉ số chấm tay CVAT và kiểm chứng bộ nạp dữ liệu Tuần 2 trực tiếp trên repository thật. | **3/3 PASS** |
| 11 | [`tests/test_week2_consolidate.py`](../tests/test_week2_consolidate.py) | 3 | Kiểm toán dữ liệu Tuần 2 (tự động gắn cờ cảnh báo nếu tập `train` thiếu lớp), đối chiếu mã băm `SHA-256` khóa cứng của detector & bundle Lead 2, và tạo báo cáo tổng hợp trên repo thật. | **3/3 PASS** |
| 12 | [`tests/test_lead2_ablation.py`](../tests/test_lead2_ablation.py) | 1 | Đảm bảo quy trình chọn siêu tham số trên `train/val` hoàn tất và khóa cấu hình trước khi mở tập `test`, không để các báo cáo ghi đè nhau. | **1/1 PASS** |
| — | **Tổng cộng** | **78** | **Độ phủ toàn bộ 5 phân hệ (`data`, `style_transfer`, `prelabeling`, `evaluation`, `qa` + `app`)** | **78/78 PASS (100%)** |

---

## 3. Kết quả Kiểm toán Toàn vẹn Thực nghiệm trên Repo (`Integrity Audit`)

Bên cạnh `78` bài kiểm thử đơn vị và tích hợp, hệ thống tự động xuất biên bản kiểm toán dữ liệu & trọng số tại [`outputs/metrics/week2_consolidated_summary.json`](../outputs/metrics/week2_consolidated_summary.json):

- **Khóa cứng Pre-labeler Luồng 1 (`SHA-256`):**
  - Tệp trọng số `yolov8m.pt` được xác thực mã băm `5d4a90cd33a358673782a4ef3dc7a1e13bc7f0bf3d1da72f6ec21c4cfe2e4fe5` giống hệt 100% giữa nhánh chạy `Sim gốc` và mọi nhánh chuyển phong cách (`FDA`, `Soft-FDA ISP`, `Hybrid ControlNet`, `FLUX.2 Klein Harmonized`).
- **Kiểm chứng chống rò rỉ dữ liệu (`0 Data Leakage`):**
  - Bộ chuẩn `W2 Balanced Core` (`260` ảnh `VKITTI2 + SHIFT`: `156 train / 52 val / 52 test`) tách biệt hoàn toàn theo `Scene / Video ID` (`0` chuỗi video hay mã băm SHA-256 trùng giữa `train`, `val` và `test`).
  - Bộ tham chiếu phong cách `BDD100K Style Ref` (`240` ảnh) tách biệt 100% `Video ID` và `SHA-256` với bộ đánh giá đích `BDD100K Real Val` (`150` ảnh, `3,524` GT đủ 10/10 lớp).
- **Kiểm chứng nhất quán liên phần cứng (`MPS` vs `CUDA`):**
  - Đối chiếu chéo phép chấm `YOLOv8m (imgsz=1280)` trên cùng `52` ảnh `W2 Balanced TEST` giữa Apple Silicon `MPS` (máy Lead 1) và NVIDIA `CUDA` RTX 4050 (máy Lead 2): `mAP@[50:95]` của `Sim gốc` đạt **`7.07%` trên MPS** và **`7.10%` trên CUDA** (độ lệch số học dấu phẩy động chỉ `0.03 pp`), được ghi nhận minh bạch trong [Báo cáo cuối kỳ (`docs/19_final_report.md`)](19_final_report.md).
- **Kiểm thử Smoke-Test Giao diện Web (`Showcase` & `Mentor Showcase`):**
  - Đã kiểm chứng cả màn hình trình diễn mặc định (`app/showcase.py` — `Overview / Live Demo / Results`) lẫn màn hình kỹ thuật chuyên sâu (`?view=legacy` → `app/mentor_showcase.py`) chạy ổn định với bộ thư viện nhẹ CPU-only (`streamlit`, `Pillow`, `PyYAML`, `numpy`, `pandas`, `altair`), không phát sinh lỗi `exception` hay lỗi đường dẫn ảnh qua proxy.

---

## 4. Hướng dẫn Tái lập Kiểm thử (Reproducibility Commands)

Từ thư mục gốc của mã nguồn `N3-10B-sim2real-style-transfer/`:

```bash
# 1. Chạy toàn bộ 78 bài kiểm thử tự động (không cần GPU, hoàn tất trong ~3.5 giây)
pytest -q

# 2. Chạy kèm danh sách chi tiết từng test case
pytest -v

# 3. Kiểm tra chuẩn mã nguồn & lỗi tĩnh với Ruff
ruff check app src tests tools

# 4. Kiểm tra sức khỏe dữ liệu & gói demo đã lưu trên máy (Doctor CLI)
python tools/demo_setup.py doctor
```

Kết quả chuẩn khi chạy trên nhánh `main`:

```text
78 passed in 3.22s
```

---

## 5. Phạm vi Chưa Phủ & Hạn chế Kiểm thử (Known Testing Boundaries)

Theo đúng nguyên tắc trung thực thực nghiệm trong [`docs/19_final_report.md`](19_final_report.md):

1. **Kiểm định thủ công trên CVAT (`Human Audit`):** Pipeline xuất gói `COCO 1.0` (`431` box trên `40` ảnh `BDD100K` thật) và hàm tổng hợp `compute_human_cvat_summary` đã có đầy đủ unit test (`tests/test_tv5_qa_week2.py`), nhưng bảng [`outputs/metrics/cvat_audit_sheet.csv`](../outputs/metrics/cvat_audit_sheet.csv) hiện chưa có số đếm chấm tay thực tế cho 4 cột *giữ / sửa / xóa / vẽ thêm* và thời gian thao tác của annotator.
2. **Suy luận trực tiếp FLUX.2 Klein cho ảnh tải lên tùy ý trên Cloud:** Môi trường Live MVP trên Cloud chạy ở chế độ **0-GPU (CPU-only)** để trình diễn tức thời toàn bộ kết quả đã kiểm chứng (`W2 TEST-52`, `Klein TEST 8 / VAL 8`, `BDD100K Real Val 150 ảnh`). Chế độ tải ảnh mới lên suy luận trực tiếp với `FLUX.2-klein-4B-nf4` yêu cầu máy local có GPU CUDA và đã tải trọng số qua `python tools/demo_setup.py models`.
3. **Tập kiểm thử miền thật độc lập cho Luồng 2:** Trong Luồng 2, `150` ảnh `BDD100K Real Val` vừa đóng vai trò validation chọn checkpoint `best.pt` trong 25 epoch huấn luyện `YOLOv8n`, vừa là tập chấm điểm cuối; cần thêm một tập test ảnh thật độc lập và chạy đa `seed` để kiểm định độ ổn định thống kê.
