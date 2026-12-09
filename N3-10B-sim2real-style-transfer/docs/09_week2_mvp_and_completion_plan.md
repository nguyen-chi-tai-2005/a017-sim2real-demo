# Kế hoạch Tuần 2 & Phân luồng Sprint 2 Ngày Nộp MVP Demo Day (`demo-v1` → Hoàn thiện Đề tài)

**Ngày lập kế hoạch:** 08/12/2026 · **Điều phối:** Nguyễn Chí Tài (**Lead 1**)  
**Đề tài gốc:** *Tạo và tìm dữ liệu thu hẹp khoảng cách miền (Sim2Real) bằng Style Transfer và Đánh giá chất lượng Pre-label*  
**Quy mô nhân sự cố định (5 thành viên):**
1. **Lead 1 — Nguyễn Chí Tài** (`@nguyen-chi-tai-2005`): Pre-label, Hệ thống Đánh giá (Luồng 1 & Luồng 2), Quản trị `main`.
2. **Lead 2 — Đặng Anh Tuyền** (`@tuyenda2011`): Diffusion + ControlNet, Bảo vệ vật thể nhỏ (`instance_protect`), Cầu nối miền `BDD100K`.
3. **TV3 — Phạm Anh Tuấn** (`@AnhTuan2003ml`): Data Pipeline, **Tìm & Tuyển chọn dữ liệu** Sim (`VKITTI2`/`SHIFT`) & Real (`BDD100K`), Quản lý Split/Manifest.
4. **TV4 — Nguyễn Cao Ngọc Đức** (`@ducnguyen-ai`): Baseline FDA, CycleGAN, Đo khoảng cách phân bố (`Clean-FID`) & Kiểm định chất lượng biên (`QA Edge`).
5. **TV5 — Phạm Thị Lương** (`@luw369`): Ứng dụng Streamlit Demo, Lưới đối chiếu `TP/FP/FN`, Kiểm định thủ công trên CVAT & Tài liệu trình diễn.

---

## 1. Tổng kết Trạng thái Toàn Dự án sau khi Merge đủ 5 Thành viên (Tính đến 08/12/2026)

### 1.1. Kết quả Bàn giao Tuần 1 đã tích hợp trên `main`
- **Chuẩn dữ liệu & Split (TV3):** Gói `demo40` (`40` ảnh `VKITTI2`, tách `24 train / 8 val / 8 test` theo scene cố định, kèm SHA-256) và manifest `40` ảnh thực `BDD100K` ban ngày (`data/splits/bdd100k_fda_ref40_manifest.json`).
- **Hai nhánh Style Transfer chạy xuyên suốt (Lead 2 & TV4):**
  - *FDA (`beta ∈ {0.005, 0.01, 0.03}` — TV4):* Giữ nguyên 100% hình học; trên bộ tham chiếu Drive `beta=0.01` đạt **`ΔmAP@[50:95] = +0.28%`** (`20.58% → 20.86%`), **`ΔmAP@50 = +1.20%`**, và ở `beta=0.005` tăng `AP_small` **`+0.42%`**, giảm `Clean-FID` từ **`395.91 → 376.37`** (`-19.54` điểm).
  - *SD1.5 + ControlNet Canny (`strength=0.40` — Lead 2):* Giữ tốt nhóm vật thể lớn `AP_large` (`38.47% → 38.08%`, tăng `+2.11%` trên `val`), nhưng làm nhòe xe nhỏ/trung bình ở xa khiến `ΔmAP@[50:95] = -3.46%` (`Retention Rate` các box giữ lại vẫn tăng `+1.01%` lên `90.75%`). Đã chuẩn bị sẵn 2 notebook Kaggle `SDXL` và `RealVisXL V5.0`.
- **Hệ thống Pre-label & Chấm điểm chuẩn 10 lớp `BDD100K` (Lead 1):** Khóa mã băm SHA-256 của checkpoint, chuẩn hóa GT `0..9`, đo đủ `ΔmAP`, `Retention Rate`, `Consistency Gate` (`Label Preservation Rate = 39.47%` trên SD1.5 `s=0.40`).
- **Trực quan hóa `TP/FP/FN`, Streamlit Demo Offline & Môi trường CVAT (TV5):** Hoàn thành lưới 3 cột tô màu `TP` (xanh lá) / `FP` (đỏ) / `FN` (vàng), thống kê lỗi vật thể nhỏ (`small_object_stats.py` khớp `242` box nhỏ với Lead 1), dựng app `app/demo.py` chạy offline không cần GPU và tạo Project CVAT `TrafficDet-sim2real` (10 nhãn `BDD100K`, task `demo40_small_objects`).

### 1.2. Trạng thái Giải quyết 4 Khoảng trống Kỹ thuật so với Đề tài Gốc & `01_research_report.md`

| Mã | Khoảng trống so với đề tài gốc | Trạng thái hiện tại (08/12/2026) | Hướng chốt trong Tuần 2 |
| :---: | :--- | :--- | :--- |
| **VĐ-1** | **Thiếu vế "Tìm dữ liệu" & độ phủ GT hẹp (`2/10` lớp trên `demo40`)** | **ĐÃ CÓ CODE PIPELINE (`09/12`) · Chờ TV3 đóng gói dữ liệu mở rộng (`10/12`)** — Đã bổ sung `src/data/condition_matching.py` (`match` tìm & ghép cặp Sim–Real chống rò rỉ video/hash; `merge-coco` gộp đa nguồn `VKITTI2 + SHIFT`) và cờ `--pairs-manifest` trong `src/style_transfer/fda.py`. | **TV3 + TV4** trích tập mở rộng `VKITTI2` đa thời tiết + **bắt buộc trích subset `SHIFT` (`60–100` ảnh)** để có GT nhóm `pedestrian`, `rider`, `bicycle`, `traffic light/sign` (vì `VKITTI2` chỉ gán nhãn `Car/Van/Truck`), rồi chạy `condition_matching.py match`. |
| **VĐ-2** | **Nhánh Diffusion chưa học phân bố thực từ ảnh `BDD100K`** | **ĐÃ MỞ CỔNG HYBRID TRONG CODE (`09/12`) · Trọng tâm chạy GPU (`11–12/12`)** — `diffusion_controlnet.py` đã đọc trực tiếp cả thư mục phẳng lẫn lồng nhau (`images/...`) từ `FDA`, tự xuất `output_manifest.json` và có cờ `--raw-sim-dir` để `--protect-small` ghép đúng pixel Sim sắc nét gốc. | **Lead 2 + TV4** triển khai cầu nối **Hybrid `FDA (BDD100K matched) → ControlNet (strength 0.20–0.30) + --protect-small --raw-sim-dir`**, chấm dứt lỗi tối ảnh và cứu `AP_small/medium`. |
| **VĐ-3** | **Giới hạn Detector COCO-80 (`rider`, `traffic sign`) & thiếu cổng G-buffer `Depth/Seg`** | **ĐÃ SỬA XONG TRONG CODE (Lead 1)** — `run_prelabeler.py` đã hỗ trợ ánh xạ tự động theo `model.names`, chế độ 10 lớp `--yolo-world`, cờ `--infer-coco-rider`; `diffusion_controlnet.py` đã mở cổng `--condition-type {canny,depth,seg}` và sửa lỗi khớp GT của `--protect-small`. | Đưa vào chạy thực nghiệm chính thức trên gói dữ liệu mở rộng của Tuần 2. |
| **VĐ-4** | **Thiếu Luồng 2 kiểm chứng trên `BDD100K` thật & lệch nhỏ ở tool QA/CVAT** | **ĐÃ SỬA XONG TRONG CODE (Lead 1 + TV5)** — Đã bổ sung `sim2real_downstream.py` (`--protocol luong2_real_target`), xuất COCO 1.0 nạp 1-click vào CVAT, đồng bộ `app/demo.py` đọc cả `FDA` & `ControlNet`, và kiểm định thử `40` ảnh thực `BDD100K` (`431` box CVAT-ready trên `7` lớp, gồm `5` `rider`). | Chạy lệnh `run-benchmark` huấn luyện đối chứng `YOLOv8n` (*Sim gốc* vs *Stylized + Consistency Gate*) chấm trên tập `BDD100K val` có nhãn thật. |

---

## 2. Phân luồng Thực hiện Tuần 2: Hai Giai đoạn Không Xung đột

> [!IMPORTANT]
> **Nguyên tắc điều phối:** Để đảm bảo **100% nộp và trình diễn thành công MVP Demo Day trong 2 ngày (`08–09/12/2026`)**, nhóm **tách riêng Luồng Con A (Đóng gói MVP từ kết quả đã chạy ổn định trên `main`)** khỏi **Luồng Con B (Mở rộng dữ liệu & cải tiến mô hình cho báo cáo cuối Tuần 2)**. Tuyệt đối không sửa phá cấu trúc dữ liệu `demo40` trước khi xong buổi trình diễn MVP.

```mermaid
flowchart LR
    subgraph LuongA["LUỒNG CON A — SPRINT 48H: MVP DEMO DAY (08/12 - 09/12)"]
        A1["Khóa nhánh main & tag demo-v1 (40 ảnh Sim + 40 ảnh Real BDD100K)"] --> A2["Nạp đồng thời FDA (+ΔmAP, -FID) & ControlNet + 1 lượt --protect-small vào Streamlit Demo"]
        A2 --> A3["Upload Pre-label COCO 1.0 lên CVAT + Quay video backup 3 phút + Slide MVP"]
    end

    subgraph LuongB["LUỒNG CON B — HOÀN THIỆN ĐỀ TÀI TUẦN 2 (10/12 - 14/12)"]
        B1["VĐ-1: Tìm dữ liệu BDD100K khớp điều kiện + Bổ sung SHIFT/VKITTI2 đa lớp"] --> B2["VĐ-2: Hybrid FDA -> ControlNet (Depth/Canny) + Bảo vệ vật thể nhỏ"]
        B2 --> B3["VĐ-3 & VĐ-4: Chấm 10 lớp + Fine-tune Luồng 2 trên BDD100K Val thật + Báo cáo cuối"]
    end

    LuongA --> LuongB
```

---

## 3. LUỒNG CON A — Kế hoạch Khẩn 2 Ngày Nộp MVP Demo Day (`08/12 – 09/12/2026`)

### Mục tiêu bàn giao MVP Demo Day (`demo-v1`)
1. **Demo sống 100% offline không sợ rớt mạng/thiếu GPU** qua `streamlit run app/demo.py`, trình diễn trực quan song song:
   - **Phương pháp 1 (`FDA beta=0.01 / 0.03`):** Minh chứng **thu hẹp khoảng cách miền thành công ngay ở MVP** (`ΔmAP@[50:95] = +0.28%`, `ΔmAP@50 = +1.20%`, `Clean-FID` giảm `-19.54` điểm, tốc độ `0.39s/ảnh` CPU).
   - **Phương pháp 2 (`SD1.5 + ControlNet Canny` & bản thử nhanh `--protect-small`):** Minh chứng thực nghiệm sắc nét cho phát hiện khoa học trọng tâm **"Realism–Faithfulness Trade-off"** (`AP_large` giữ nguyên, lỗi tập trung ở vật thể nhỏ/xa, từ đó dẫn dắt hợp lý sang giải pháp `--protect-small` & Hybrid FDA-ControlNet của Tuần 2).
2. **Minh chứng quy trình gán nhãn thực tế trên CVAT:** Mở trực tiếp Task `demo40_small_objects` trên Project `TrafficDet-sim2real` đã nạp sẵn file `COCO 1.0 Pre-labels` và bảng đối chiếu `small_object_errors.csv` + kiểm định nhanh `431` box trên `40` ảnh thực `BDD100K`.

### Bảng Phân việc Cụ thể 5 Thành viên trong 2 Ngày MVP (`08/12 – 09/12`)

| Thành viên | Việc Ngày 1 (`08/12`) & Trạng thái cập nhật | Việc chốt Ngày 2 (Sáng – Trước giờ nộp `09/12`) | Đầu ra Bắt buộc cho MVP |
| :--- | :--- | :--- | :--- |
| **1. Lead 1**<br>*(Nguyễn Chí Tài)* | - **[ĐÃ XONG & PUSH `main`]** Hợp nhất đủ 5 nhánh + gói sửa VĐ-3/VĐ-4 (`21/21` pytest pass).<br>- **[ĐÃ XONG]** Đẩy sẵn 2 file COCO 1.0 lên `outputs/prelabels/cvat_coco10/` và kết quả audit 40 ảnh `BDD100K` thật lên `outputs/metrics/real_bdd100k_ref40_audit.json`. | - Chấm ngay lượt chạy `--protect-small` của Lead 2 (nếu kịp trước 11:00 sáng `09/12`).<br>- Khóa tag `demo-v1` trên `main` và chủ trì phần trả lời phản biện kỹ thuật với Mentor. | - Tag `demo-v1` sạch.<br>- Bảng điểm tổng hợp MVP & gói JSON COCO 1.0 cho CVAT. |
| **2. Lead 2**<br>*(Đặng Anh Tuyền)* | - `git pull origin main` lấy bản sửa khớp GT của `--protect-small`.<br>- Chạy **1 lượt nhanh bật `--protect-small`** (`--strength 0.30` và `0.40`, seed `42`) trên `demo40` bằng máy local RTX 4050 (~4 phút/lượt). | - Gửi thư mục ảnh + `run_metadata.json` của lượt `--protect-small` cho Lead 1 chấm điểm trước 10:30 sáng `09/12` để đưa thêm 1 dòng cải tiến vào slide MVP *(nếu trễ GPU vẫn an toàn 100% với baseline đã có)*. | - Kết quả đối chứng nhanh Bật/Tắt `--protect-small` trên `demo40` + thông số VRAM/thời gian. |
| **3. TV3**<br>*(Phạm Anh Tuấn)* | - Rà soát thống kê dữ liệu `demo40` (`451` GT chuẩn hóa: `small=242, medium=153, large=56`) và `bdd100k_fda_ref40` (`8` video ban ngày × `5` frame).<br>- Chuẩn bị 1 slide tóm tắt dữ liệu & sơ đồ tách Scene (`01,02,06` train / `18` val / `20` test) chống rò rỉ dữ liệu. | - Kiểm tra quyền truy cập link Drive nhóm đảm bảo Mentor mở được.<br>- *(Chuẩn bị trước không ảnh hưởng MVP)*: Kiểm tra sẵn các thư mục thời tiết khác của `VKITTI2` và nhãn `BDD100K val` trên Drive cho Luồng Con B. | - Slide/mục dữ liệu chuẩn xác, giải thích rõ giới hạn `2/10` lớp của `VKITTI2 demo40`. |
| **4. TV4**<br>*(Nguyễn Cao Ngọc Đức)* | - **[ĐÃ CÓ SẴN 3 MẪU FDA TRONG `docs/qa_samples_fda/`]** `git pull` và xuất thêm đủ `40` ảnh đối chiếu 3 cột `TP/FP/FN` của `FDA beta=0.01` & `0.03` trên máy trình chiếu.<br>- Tổng hợp bảng nhỏ đối chiếu `Clean-FID` + `QA Edge Recall` + tốc độ xử lý. | - Phối hợp TV5 chọn **3 cặp ảnh tiêu biểu nhất** (1 ảnh FDA tăng TP so với Sim gốc, 1 ảnh ControlNet giữ xe lớn nhưng sót xe xa, 1 ảnh so sánh phổ màu) đưa vào Slide MVP. | - Bộ ảnh QA 3 cột của `FDA` hiển thị trên Streamlit Demo + bảng `Clean-FID`. |
| **5. TV5**<br>*(Phạm Thị Lương)* | - `git pull origin main` lấy sẵn file `outputs/prelabels/cvat_coco10/cvat_demo40_fda_0.01_coco10.json` upload thẳng vào Task `demo40_small_objects` trên CVAT (`Upload Annotations -> COCO 1.0`), chụp màn hình CVAT.<br>- Dựng khung Slide MVP Demo Day (6–7 slide). | - Rà tay nhanh `10` ảnh trên CVAT điền vào `cvat_audit_sheet.csv` để có con số *Human Retention* mẫu.<br>- Chạy thử `streamlit run app/demo.py` (đã hiện sẵn cả `ControlNet` & `FDA`), **quay video dự phòng 2–3 phút** trước giờ nộp 2 tiếng. | - App Streamlit chạy mượt cả `FDA` & `ControlNet`, ảnh chụp CVAT thực tế, Slide + Video MVP. |

### Cấu trúc Bài Trình bày MVP Demo Day (Gợi ý 7 Slide ngắn gọn — 5 đến 7 phút)
1. **Bài toán & Kiến trúc Thực nghiệm:** Sim2Real Pre-labeling trên chuẩn 10 lớp `BDD100K`, khóa cố định Pre-labeler bằng SHA-256.
2. **Dữ liệu & Thiết kế Chống rò rỉ (TV3):** Tách theo Scene `VKITTI2` (`demo40`) + `40` ảnh thực `BDD100K` tham chiếu.
3. **Hai nhánh Style Transfer đã chạy xong (TV4 & Lead 2):** `FDA` (bảo toàn pha 100%, siêu nhanh) đối sánh với `SD1.5 + ControlNet Canny`.
4. **Kết quả Định lượng & Phát hiện Khoa học (Lead 1):** `FDA` cải thiện dương cả `ΔmAP` lẫn `Clean-FID`; `ControlNet s=0.40` bộc lộ rõ quy luật *Realism–Faithfulness Trade-off* trên `242` vật thể nhỏ (`AP_small/medium`).
5. **Demo Trực tiếp (TV5):** Mở `streamlit run app/demo.py` xem lưới 3 cột `TP/FP/FN` + mở Project CVAT `TrafficDet-sim2real` đã nạp Pre-label tự động + kết quả thử trên `40` ảnh thực `BDD100K`.
6. **Lộ trình 5 Ngày Cuối Tuần 2 để Hoàn tất Đề tài:** Mở rộng 10 lớp (`SHIFT` + Condition-Matched `BDD100K`), Hybrid `FDA → ControlNet + Instance Protection`, và kiểm chứng Luồng 2 trên `BDD100K val` thật.

---

## 4. LUỒNG CON B — Kế hoạch Hoàn thiện Đề tài trong Phần Còn Lại Tuần 2 (`10/12 – 14/12/2026`)

Sau khi nộp xong MVP Demo Day vào ngày `09/12`, cả 5 thành viên chuyển sang **Luồng Con B** để đóng trọn vẹn cả 4 vấn đề kỹ thuật và hoàn thiện báo cáo nghiệm thu cuối.

### 4.1. Ba Chốt Chặn Chống Nghẽn Tiến Độ (Rút kinh nghiệm từ Tuần 1)

> [!WARNING]
> Để tránh tình trạng thành viên sau phải ngồi chờ thành viên trước trong quỹ thời gian 5 ngày (`10/12 – 14/12`), nhóm áp dụng **3 chốt chặn điều phối**:
> 1. **Chống nghẽn tải dữ liệu lớn & đảm bảo đủ lớp ngày `10/12` (Cơ chế Dữ liệu 2 Tầng cho TV3):**
>    - *Tầng Bắt buộc (chốt trước 18:00 ngày `10/12`):*
>      1. Mở rộng `VKITTI2` từ Drive nhóm lên `120–180` ảnh đa thời tiết (`clone, morning, overcast, rain, fog, sunset`).
>      2. **Bắt buộc kèm ít nhất `60–100` ảnh subset `SHIFT`** (dùng `prepare_datasets.py --dataset shift --max-images 100` rồi gộp bằng `condition_matching.py merge-coco`), bởi **`bbox.txt` gốc của `VKITTI2` chỉ có `Car/Van/Truck`** — nếu thiếu `SHIFT` thì 8 lớp còn lại (`pedestrian, rider, bicycle, traffic light, traffic sign`...) sẽ vẫn `0 GT` ở cả Luồng 1 lẫn Detector B Luồng 2.
>      3. Trích `200–300` ảnh **`BDD100K` trên Drive** tách đôi không trùng video: `100–200` ảnh tham chiếu ghép cặp điều kiện (`condition_matching.py match --exclude-real-dir ...`) và `100` ảnh `BDD100K val` có nhãn GT đủ 10 lớp (*phục vụ Luồng 2 & Clean-FID*).
>    - *Tầng Mở rộng song song:* Nếu tốc độ mạng/GPU cho phép, nâng tổng gói Sim lên `300–500` ảnh mà **không làm chậm giờ chạy GPU sáng `11/12` của Lead 2 và TV4**.
> 2. **Chống nghẽn chờ tuần tự giữa TV4 và Lead 2 ngày `11–12/12`:**
>    - *Ngày `11/12` chạy song song độc lập:* Lead 2 chạy ngay `ControlNet (Canny / Depth) + --protect-small` ở `strength ∈ {0.25, 0.35}` trên ảnh Sim gốc; cùng lúc TV4 chạy `Condition-Matched FDA`.
>    - *Ngày `12/12` mới ghép chuỗi:* Đưa ảnh `Condition-Matched FDA` của TV4 vào **Hybrid `FDA → ControlNet + --protect-small`** đúng trên **1 mức `strength` tốt nhất** đã chọn ở ngày `11/12` (tiết kiệm 2/3 thời gian GPU). Nhánh phụ `CycleGAN` của TV4 được giới hạn tối đa `≤ 4 giờ` trên Colab/Kaggle để không ảnh hưởng bảng `Clean-FID` chính.
> 3. **Bảo vệ nhánh `main` sau MVP:** Sau khi gắn tag `demo-v1` ngày `09/12`, mọi thực nghiệm ngày `10–14/12` thực hiện trên nhánh riêng từng thành viên (`feat/...`) và chỉ merge vào `main` khi vượt qua `pytest` + kiểm định `verify_comparison_integrity` của Lead 1.

### 4.2. Lịch trình 5 Ngày (`10/12 – 14/12/2026`)

| Mốc thời gian | Trọng tâm Kỹ thuật | Tiêu chí Hoàn thành (Definition of Done) |
| :--- | :--- | :--- |
| **Ngày `10/12` (Thứ 5)**<br>*Đóng Vấn đề 1 ("Tìm dữ liệu" & Mở rộng lớp)* | - Mở rộng gói Sim lên `200–300` ảnh (đa thời tiết `VKITTI2` + trích xuất tập con `SHIFT` có `pedestrian, rider, bicycle, traffic light, traffic sign`).<br>- Chạy thuật toán **Tìm & Ghép cặp ảnh `BDD100K` theo điều kiện thời tiết/ánh sáng** (*Condition-Matched Retrieval*) và chuẩn bị gói `100–200` ảnh `BDD100K val` có nhãn GT thật (tách rời hoàn toàn tập tham chiếu). | Có manifest cố định `train / val / test` phủ **`≥ 7–10` lớp `BDD100K`** và bảng ghép cặp `(Sim frame, Matched Real BDD100K frame)`. |
| **Ngày `11–12/12` (Thứ 6 – Thứ 7)**<br>*Đóng Vấn đề 2 (Học miền thực `BDD100K` & Bảo vệ vật thể nhỏ)* | - Chạy **Hybrid `FDA (Condition-Matched BDD100K) → ControlNet (RealVisXL / SD1.5)`** ở `strength ∈ {0.20, 0.30}` kết hợp `--protect-small` và thử `--condition-type depth` trên tập `train/val`.<br>- Chạy đối chứng `FDA` có ghép cặp điều kiện vs. ghép ngẫu nhiên, và 1 lượt `CycleGAN` (20–30 epochs trên Colab/Kaggle) trên cùng split. | Ảnh Diffusion hết bị tối, mang đúng tông màu/ánh sáng `BDD100K`; chọn được cấu hình tối ưu trên tập `val` giúp **`ΔmAP@[50:95]` và `AP_small` tăng vượt baseline**. |
| **Ngày `13/12` (Chủ nhật)**<br>*Khóa Kết quả Thực nghiệm Vấn đề 3 & 4 (Luồng 1 + Luồng 2)* | - **Luồng 1 (10 lớp):** Chấm điểm một lần duy nhất trên tập `test` đã khóa bằng cả `yolov8m.pt` và detector 10 lớp (`--yolo-world` / `--bdd10-weights`), xuất `Consistency Gate` & `Clean-FID`.<br>- **Luồng 2 (`BDD100K` thật):** Chạy `sim2real_downstream.py run-benchmark` huấn luyện `YOLOv8n` (`25` epochs) trên *Sim gốc* vs *Sim Stylized + Consistency Gate*, chấm `ΔmAP_real` & `Retention_real` trên `BDD100K val` thật. | Đủ bộ số liệu Ablation 2 luồng + Clean-FID lưu trong `outputs/metrics/`, không chỉnh sửa tham số theo tập `test`. |
| **Ngày `14/12` (Thứ 2)**<br>*Kiểm định CVAT cuối & Đóng gói Nghiệm thu* | - Kiểm định Human-in-the-loop trên CVAT (`30–50` ảnh), đối chiếu tỷ lệ giữ nhãn thực tế của con người với `Retention Rate` tự động.<br>- Cập nhật `app/demo.py`, hoàn thiện Báo cáo Nghiên cứu & Thực nghiệm cuối cùng, đóng băng code (`demo-final`). | Repo sạch 100% (`pytest` & `ruff` xanh), Báo cáo cuối + Slide + Video + Demo hoàn chỉnh. |

---

### 4.3. Phân công Chi tiết 5 Thành viên cho Giai đoạn Hoàn thiện Tuần 2 (`10/12 – 14/12`)

#### 1. Lead 1 — Nguyễn Chí Tài *(Pre-label 10 lớp, Đánh giá Luồng 1 & Luồng 2, Tổng hợp Khoa học)*
- **Đầu việc chính:**
  1. Vận hành đánh giá **Luồng 1** trên tập dữ liệu mở rộng đa lớp với song song 2 chế độ Pre-labeler đã nâng cấp trong `src/prelabeling/run_prelabeler.py`: checkpoint khóa `yolov8m.pt` (kèm `--infer-coco-rider`) và bộ 10 lớp đầy đủ (`--yolo-world` hoặc `--bdd10-weights`).
  2. Chạy chính thức **Luồng 2 (`src/evaluation/sim2real_downstream.py run-benchmark`)**: lọc nhãn Sim sau dịch bằng `Consistency Gate`, fine-tune đối chứng `YOLOv8n` (*Raw Sim* vs *Stylized Sim đã lọc*) và đo trực tiếp `ΔmAP_real` + `Pre-label Retention Rate` trên tập **`BDD100K val` có nhãn thật**.
  3. Kiểm duyệt toàn bộ PR, đảm bảo tính toàn vẹn thực nghiệm (`verify_comparison_integrity`) và viết phần Phân tích Định lượng / Ablation Study trong báo cáo cuối.
- **Sản phẩm bàn giao:** Bộ bảng điểm JSON/Markdown của Luồng 1 (10 lớp) & Luồng 2 (`BDD100K val` thật), checkpoint downstream và báo cáo tổng hợp.

#### 2. Lead 2 — Đặng Anh Tuyền *(Cầu nối Miền thực `BDD100K` cho Diffusion & Ablation Bảo vệ Vật thể nhỏ)*
- **Đầu việc chính:**
  1. **Giải quyết Vấn đề 2:** Phối hợp nhận ảnh `FDA Condition-Matched` từ TV4 làm đầu vào cho `ControlNet` (**Hybrid `FDA → ControlNet`** với `SD1.5` local hoặc `RealVisXL V5.0` trên Kaggle T4×2) ở `strength ∈ {0.20, 0.28, 0.35}` để ảnh vừa mang đúng phân bố màu/độ sáng của `BDD100K` thật, vừa có chi tiết kết cấu thực tế.
  2. Thực hiện bảng **Ablation cốt lõi của nhóm trên tập `val`**:
     - *(Cấu hình 1)* ControlNet Canny thuần (`protect_small=False`)
     - *(Cấu hình 2)* ControlNet + `--protect-small` (`instance_protect.py`)
     - *(Cấu hình 3)* Hybrid `FDA (BDD100K) → ControlNet` + `--protect-small` (và thử `--condition-type depth` trên `VKITTI2` có Depth G-buffer).
  3. Xuất toàn bộ bộ ảnh cấu hình thắng cuộc trên tập `test` kèm `run_metadata.json` và `output_manifest.json`.
- **Sản phẩm bàn giao:** Bộ ảnh stylized chất lượng cao đã gắn kết phân bố `BDD100K`, bảng đo tốc độ/VRAM và kết quả Ablation bảo vệ vật thể nhỏ.

#### 3. TV3 — Phạm Anh Tuấn *(Tìm & Tuyển chọn Dữ liệu Sim/Real Đa lớp — Đóng Vấn đề 1)*
- **Đầu việc chính:**
  1. **Mở rộng độ phủ lớp Sim (`VKITTI2` đa thời tiết + `SHIFT`):** Dùng `src/data/prepare_datasets.py` và `vkitti2_converter.py` chuẩn bị gói đánh giá mở rộng (`200–300` ảnh Sim) có mặt đầy đủ nhóm lớp vật thể nhỏ (`pedestrian`, `rider`, `bicycle`, `motorcycle`, `traffic light`, `traffic sign`), tách `train / val / test` nghiêm ngặt theo scene/video.
  2. **Xây dựng bước "Tìm dữ liệu" trên `BDD100K` (*Condition-Matched Data Search*):** Lọc từ `BDD100K` ra:
     - Gói **Tham chiếu Phong cách (`300` ảnh `BDD100K train`)** phân tầng theo `weather` & `timeofday` (`clear/daytime`, `rainy`, `overcast`, `dawn/dusk`) + độ sáng trung bình để ghép cặp đúng điều kiện với từng ảnh Sim.
     - Gói **Kiểm định Thực tế Luồng 2 (`100–200` ảnh `BDD100K val` kèm nhãn GT COCO 10 lớp chuẩn hóa)** tách biệt 100% với gói tham chiếu.
- **Sản phẩm bàn giao:** Gói dữ liệu mở rộng đa lớp, bảng manifest ghép cặp điều kiện Sim–Real (có SHA-256) và thống kê phân bố 10 lớp `BDD100K`.

#### 4. TV4 — Nguyễn Cao Ngọc Đức *(Condition-Matched FDA, CycleGAN đối chứng & Đo `Clean-FID` quy mô mở rộng)*
- **Đầu việc chính:**
  1. Nâng cấp lượt chạy `FDA` theo cặp ảnh **Condition-Matched `BDD100K`** do TV3 tuyển chọn (so sánh trực tiếp *Random-Matched FDA* vs *Condition-Matched FDA*), đồng thời xuất bộ ảnh tiền căn chỉnh phổ màu `FDA (beta=0.01)` chuyển cho Lead 2 chạy chuỗi **Hybrid `FDA → ControlNet`**.
  2. Chạy hoàn chỉnh 1 baseline đối kháng **`CycleGAN`** (`20–30` epochs trên GPU Colab/Kaggle bằng `notebooks/tv4_fda_cyclegan.ipynb`) trên tập mở rộng để có đủ 3 đại diện thế hệ Style Transfer (*Fourier FDA* vs *GAN CycleGAN* vs *Diffusion ControlNet*) đúng như `01_research_report.md`.
  3. Đo **`Clean-FID`** (`measure_fid.py`) và **`QA Edge Recall`** (`check_quality.py`) đồng bộ cho tất cả các phương pháp (kể cả ảnh của Lead 2) trên tập Real `BDD100K` độc lập.
- **Sản phẩm bàn giao:** Ảnh `Condition-Matched FDA`, kết quả `CycleGAN`, và bảng tổng hợp `Clean-FID` + `Edge Recall` xuyên suốt mọi phương pháp.

#### 5. TV5 — Phạm Thị Lương *(Kiểm định Human-in-the-loop trên CVAT, Phân tích Lỗi & Đóng gói Trình diễn Cuối)*
- **Đầu việc chính:**
  1. Nạp gói Pre-label COCO 1.0 trước và sau Style Transfer (của cấu hình tốt nhất) lên Project CVAT `TrafficDet-sim2real`, thực hiện **kiểm định thủ công trên `30–50` ảnh** (đếm tỷ lệ box giữ nguyên không cần sửa, box phải chỉnh biên, box xóa bỏ và box vẽ bù) để báo cáo chỉ số **Human CVAT Retention Rate** đối chiếu với `Retention Rate` tự động của Lead 1.
  2. Chạy `small_object_stats.py` và `visualize_comparison.py` cho tất cả các phương pháp cuối (FDA, CycleGAN, Hybrid ControlNet + Protect-Small), phân loại trực quan các ca cứu được vật thể nhỏ và các ca còn hạn chế.
  3. Nâng cấp `app/demo.py` hiển thị thêm tab kết quả **Luồng 2 trên ảnh thật `BDD100K`**, chủ trì ghép Slide tổng kết, Báo cáo cuối và Video demo nghiệm thu.
- **Sản phẩm bàn giao:** Bảng kết quả kiểm định CVAT thực tế (`cvat_audit_sheet.csv` đã chấm), bộ ảnh phân tích lỗi `TP/FP/FN`, Dashboard Streamlit hoàn chỉnh và bộ Slide/Video cuối kỳ.

---

### 4.4. Bộ Lệnh CLI Đã Tích Hợp Sẵn Trên `main` Cho Từng Thành Viên (`git pull` & Chạy Ngay)

Các lỗ hổng nối ống giữa 5 thành viên đã được vá và kiểm thử tự động trên `main` (`09/12/2026`). Sau khi `git pull origin main`, từng thành viên chạy đúng các lệnh chuẩn sau từ thư mục `N3-10B-sim2real-style-transfer`:

```bash
# [TV3] 1. Gộp đa nguồn VKITTI2 đa thời tiết + SHIFT thành 1 gói COCO chuẩn 0..9 (>= 7-10 lớp)
python -m src.data.condition_matching merge-coco \
  --source vkitti2=data/processed/vkitti2_multi/vkitti2_multi_bdd10.json \
  --source shift=data/processed/shift_sub100/shift_sub100_bdd10.json \
  --output data/processed/sim_week2_merged/sim_week2_bdd10.json

# [TV3] 2. Tìm & ghép cặp ảnh BDD100K khớp thời tiết/độ sáng (tự loại bỏ video trùng tập BDD100K val)
python -m src.data.condition_matching match \
  --sim-dir data/processed/sim_week2_merged \
  --real-dir data/raw/bdd100k_style_ref \
  --exclude-real-dir data/raw/bdd100k_real_val \
  --sim-meta data/processed/sim_week2_merged/sim_week2_bdd10.json \
  --out-manifest data/splits/week2_condition_pairs.json

# [TV4] 3. Chạy Condition-Matched FDA nhận trực tiếp bảng ghép cặp của TV3
python -m src.style_transfer.fda \
  --sim-dir data/processed/sim_week2_merged \
  --real-dir data/raw/bdd100k_style_ref \
  --pairs-manifest data/splits/week2_condition_pairs.json \
  --out-dir data/stylized/fda_cond_matched \
  --sweep --report outputs/metrics/week2_fda_cond.json

# [Lead 2] 4. Chạy chuỗi Hybrid (FDA Condition-Matched -> ControlNet + Bảo vệ vật thể nhỏ từ ảnh Sim gốc)
python -m src.style_transfer.diffusion_controlnet \
  --sim-dir data/stylized/fda_cond_matched/fda_0.01/images \
  --raw-sim-dir data/processed/sim_week2_merged \
  --coco-gt data/processed/sim_week2_merged/sim_week2_bdd10.json \
  --out-dir data/stylized/hybrid_fda_controlnet_protect \
  --strength 0.28 --protect-small --low-vram

# [TV4] 5. Đo Clean-FID đồng bộ cho cả FDA, CycleGAN và ảnh ControlNet/Hybrid của Lead 2
python -m src.style_transfer.measure_fid \
  --sim-dir data/processed/sim_week2_merged \
  --real-dir data/raw/bdd100k_real_val \
  --fda-root data/stylized/fda_cond_matched \
  --fda-report outputs/metrics/week2_fda_cond.json \
  --extra-method "Hybrid_FDA_ControlNet=data/stylized/hybrid_fda_controlnet_protect" \
  --out-json outputs/metrics/week2_clean_fid.json

# [Lead 1] 6. Huấn luyện đối chứng Detector B (Luồng 2: Sim gốc vs Stylized+Gate) & chấm trên BDD100K Val thật
python -m src.evaluation.sim2real_downstream run-benchmark \
  --sim-gt data/processed/sim_week2_merged/sim_week2_bdd10.json \
  --sim-raw-dir data/processed/sim_week2_merged \
  --sim-stylized-dir data/stylized/hybrid_fda_controlnet_protect \
  --stylized-verif-preds outputs/prelabels/week2_hybrid_verif.json \
  --real-val-gt data/raw/bdd100k_real_val/bdd100k_val_bdd10.json \
  --real-val-dir data/raw/bdd100k_real_val/images \
  --fid-json outputs/metrics/week2_clean_fid.json \
  --out-dir runs/luong2_week2_final
```
