# Sim2Real Style Transfer & Pre-label Quality Evaluation

**Chủ đề 10 · Sim2Real:** Thu hẹp khoảng cách miền từ dữ liệu mô phỏng (**Virtual KITTI 2 / SHIFT**) sang dữ liệu thực tế (**BDD100K**) bằng **Style Transfer** (`FDA`, `CycleGAN/CUT`, `ControlNet + Diffusion img2img`) và đánh giá sự cải thiện chất lượng gán nhãn tự động (**Pre-labeling**).

## Trạng thái Cuối kỳ (13/12/2026 — Đã hoàn tất & hợp nhất trên `main`)

- **Báo cáo tổng kết chính thức:** Xem **[`docs/11_final_report.md`](docs/11_final_report.md)** (kiến trúc, giao thức dữ liệu `W2 Balanced Core` 260 ảnh + `BDD100K Real Val` 150 ảnh, kết quả Luồng 1 & Luồng 2 và các hạn chế thực nghiệm).
- **Tài liệu kiểm thử (`78/78` pytest PASS):** Xem **[`docs/12_testing.md`](docs/12_testing.md)**.
- **Tổng quan dự án, Video Demo (`≤ 3 phút`) & Thumbnail:** Xem **[`../README.md`](../README.md)** ở thư mục gốc repository.
- **Mở nhanh giao diện trình diễn `Sim2Real Studio` (0-GPU):** `streamlit run app/demo.py` (hoặc `python tools/run_demo.py`).

### Lịch sử kế hoạch Tuần 1–2 (Tham khảo)

- Xem **[Kế hoạch Tuần 2 & Phân luồng Sprint 2 Ngày MVP Demo Day](docs/03_week2_mvp_and_completion_plan.md)** và [kế hoạch tổng thể 21 ngày](docs/02_week1_team_plan.md) để nắm tiến độ hiện tại, đầu việc từng thành viên và tiêu chí nghiệm thu.
- **Trạng thái tích hợp (08/12/2026 — Đã merge đủ `5/5` nhánh thành viên lên `main`):**
  - **Dữ liệu (TV3):** Đã khóa gói `demo40` (`VKITTI2` tách theo scene + SHA-256) và manifest `40` ảnh thực `BDD100K` ([`docs/archive/TV3_DATA_PIPELINE.md`](docs/archive/TV3_DATA_PIPELINE.md)).
  - **Style Transfer (TV4 & Lead 2):** Hoàn thành baseline **`FDA`** đạt cải thiện dương `ΔmAP@[50:95] = +0.28%`, `ΔmAP@50 = +1.20%`, giảm `Clean-FID` `-19.54` điểm ([`docs/archive/07_tv4_fda_integration.md`](docs/archive/07_tv4_fda_integration.md)) và baseline **`SD1.5 + ControlNet Canny`** chứng minh thực nghiệm quy luật *Realism–Faithfulness Trade-off* trên vật thể nhỏ ([`docs/archive/05_lead2_week1_handoff_week2_plan.md`](docs/archive/05_lead2_week1_handoff_week2_plan.md)), mở sẵn cổng G-buffer `Depth / Segmentation`.
  - **Pre-label & Đánh giá Luồng 1 + Luồng 2 (Lead 1):** Đã hỗ trợ ánh xạ tự động theo `model.names` cho mọi checkpoint `BDD100K`, chế độ 10 lớp `--yolo-world`, tách hình học `--infer-coco-rider`, xuất `COCO 1.0` nạp thẳng CVAT, và khép kín pipeline **Luồng 2 (`src/evaluation/sim2real_downstream.py`)** kiểm chứng trực tiếp trên ảnh thật `BDD100K` ([`docs/archive/06_lead1_week1_handoff_eval_report.md`](docs/archive/06_lead1_week1_handoff_eval_report.md)).
  - **QA `TP/FP/FN`, Streamlit Demo Offline & CVAT (TV5):** Hoàn thành lưới đối chiếu 3 cột tô màu `TP/FP/FN`, thống kê lỗi vật thể nhỏ, ứng dụng `streamlit run app/demo.py` đọc sẵn cả `FDA` & `ControlNet` không cần GPU, và Project CVAT 10 nhãn `TrafficDet-sim2real` ([`docs/archive/08_tv5_qa_report.md`](docs/archive/08_tv5_qa_report.md)).
- **Trọng tâm Tuần 2 (`08–14/12/2026`):** (1) Nộp **MVP Demo Day (`demo-v1`)** trong 2 ngày `08–09/12`; (2) Mở rộng **Tìm dữ liệu `BDD100K` khớp điều kiện** + đa lớp (`VKITTI2` đa thời tiết / `SHIFT`), nối chuỗi **Hybrid `FDA → ControlNet + --protect-small`** và chạy benchmark Luồng 2 trên tập `BDD100K val` có nhãn thật.

Các phương pháp trong báo cáo nghiên cứu là hướng tham khảo, không phải tất cả đều cần triển khai trong 3 tuần. Kết quả trên ảnh Sim đã chuyển phong cách chưa chứng minh cải thiện trên ảnh thật BDD100K.

---

## 1. Chỉ số Đầu ra Cốt lõi (Baseline $\rightarrow$ Pilot)

1. **Chênh lệch độ chính xác ($\Delta\text{mAP}$):** Chỉ số chính là **2D Box $\text{mAP}_{50:95}$** sau trừ trước style transfer, báo thêm $\text{AP}_{50}$ và $\text{AP}$ theo lớp/kích thước ($\text{AP}_{\text{small}}$) trên chuẩn 10 lớp `BDD100K`.
2. **Chất lượng pre-label (*Pre-label Retention Rate* — $R_{\text{retain}}$):** Báo precision và recall tại ngưỡng confidence/IoU cố định ($\tau_{\text{conf}} \ge 0.40$, $\text{IoU} \ge 0.50 / 0.75$). Retention tự động hiện có là số prediction khớp GT chia số prediction vượt ngưỡng; đây là chỉ số thay thế, cần đối chiếu thêm bằng kiểm định thủ công trên CVAT.
3. **Bảo toàn vật thể (*Label Preservation Rate*):** Kiểm soát hiện tượng ảo giác (*hallucination*) làm mất/biến dạng vật thể nhỏ sau dịch ảnh qua `consistency_gate.py` kết hợp kiểm tra thủ công; báo riêng, không lọc bỏ GT khó để tăng điểm.

---

## 2. Cấu trúc Thư mục & Phân quyền cho Nhóm 5 Thành viên

```text
sim2real-style-transfer/
├── configs/
│   ├── experiment.yaml              # Tham số thực nghiệm chuẩn (Baseline -> Pilot)
│   ├── taxonomy_bdd100k.yaml        # Chuẩn 10 lớp gốc của BDD100K ánh xạ với SHIFT & VKITTI2
│   └── cvat_labels.json             # Cấu hình 10 lớp BDD100K import trực tiếp vào CVAT
├── docs/
│   ├── 01_research_report.md        # Tổng quan bài báo nghiên cứu & đề xuất cải tiến
│   ├── 02_week1_team_plan.md        # Kế hoạch 3 tuần: bắt buộc trước, nâng cao sau (5 thành viên)
│   └── 03_git_workflow_5_members.md # Quy tắc chia nhánh Git không xung đột code
├── src/
│   ├── data/                        # [TV3] Chuẩn hóa SHIFT / VKITTI2 / BDD100K -> COCO 10 lớp
│   ├── style_transfer/              # [Lead 2 & TV4] img2img chính, FDA phụ; cải tiến & CycleGAN/CUT sau
│   ├── prelabeling/                 # [Lead 1] Sinh nhãn tự động 2D BBox xuất chuẩn COCO JSON
│   ├── evaluation/                  # [Lead 1] Tính ΔmAP, Retention Rate & Consistency Gate (2D BBox)
│   └── qa/                          # [TV5] Xuất ảnh so sánh 3 cột phục vụ kiểm định CVAT & báo cáo
├── tests/
│   └── test_starter_kit.py          # Smoke test & kiểm thử tự động pipeline 2D BBox 10 lớp
├── data/                            # Dữ liệu raw / processed / stylized (đã chặn bởi .gitignore)
├── weights/                         # Trọng số mô hình .pt / .safetensors (đã chặn bởi .gitignore)
└── outputs/                         # Kết quả JSON metrics, pre-labels và hình ảnh trực quan
```

---

## 3. Hướng dẫn Chạy Nhanh (Quickstart)

**Demo trên máy khác:** làm theo [hướng dẫn cài demo](docs/04_demo_portable.md).
Gồm bộ cài nhẹ để xem TEST/VAL, script tải model đúng phiên bản và gói dữ liệu
demo riêng; không đưa model hoặc ảnh sinh tự động vào Git.

Các lệnh dưới đây chạy các thành phần starter kit theo chuẩn **2D BBox 10 lớp `BDD100K`**. Runner ControlNet hiện dùng SD1.5 + Canny, có blending bảo vệ vật thể nhỏ. Kiểm tra tham số dòng lệnh thực tế hoặc file `configs/experiment.yaml` trước khi chạy.

Trên Windows PowerShell, nếu đã có `uv`, có thể tạo môi trường và chạy kiểm tra cơ bản như sau (chưa xác nhận cài đặt/chạy thành công trên máy hiện tại):

```powershell
uv venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```

Các bước dưới dùng cú pháp Bash; trong PowerShell, gọi `.\.venv\Scripts\python.exe` và viết lệnh một dòng hoặc dùng dấu backtick để xuống dòng.

### Bước 1: Cài đặt môi trường
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chuẩn hóa dữ liệu về 10 lớp `BDD100K` (TV3)
```bash
# Chuyển đổi SHIFT hoặc BDD100K
python -m src.data.prepare_datasets \
  --input data/raw/shift/det_2d.json \
  --output data/processed/shift_val_bdd10.json \
  --dataset shift --max-images 3000

# Hoặc chuyển đổi Virtual KITTI 2
python -m src.data.vkitti2_converter \
  --rgb-dir data/raw/vkitti2/Scene01/clone/frames/rgb/Camera_0 \
  --bbox-txt data/raw/vkitti2/Scene01/clone/bbox.txt \
  --info-txt data/raw/vkitti2/Scene01/clone/info.txt \
  --output data/processed/vkitti2_scene01_bdd10.json
```

### Bước 3: Chạy Style Transfer từ Sim sang BDD100K (TV4 & Lead 2)

Xem [bàn giao FDA và kết quả demo40 của TV4](docs/archive/07_tv4_fda_integration.md) để chạy cùng COCO GT của TV3 và checkpoint của Lead 1.
```bash
# [TV4] Fast Baseline không cần GPU: Fourier Domain Adaptation (FDA)
python -m src.style_transfer.fda \
  --sim-dir data/raw/shift/images \
  --real-dir data/raw/bdd100k/images \
  --out-dir data/stylized/fda_beta001/images \
  --beta 0.01

# [Lead 2] Structure-Guided Diffusion img2img + ControlNet + Bảo vệ vật thể nhỏ
python -m src.style_transfer.diffusion_controlnet \
  --sim-dir data/raw/shift/images \
  --out-dir data/stylized/controlnet_s040/images \
  --coco-gt data/processed/shift_val_bdd10.json \
  --strength 0.40
```

### Bước 4: Sinh Pre-label & Chấm điểm $\Delta\text{mAP}$ + Retention Rate (Lead 1)
```bash
# Sinh pre-label trước và sau Style Transfer
python -m src.prelabeling.run_prelabeler \
  --image-dir data/raw/shift/images \
  --coco-gt data/processed/shift_val_bdd10.json \
  --out-pred outputs/prelabels/pred_before.json

python -m src.prelabeling.run_prelabeler \
  --image-dir data/stylized/controlnet_s040/images \
  --coco-gt data/processed/shift_val_bdd10.json \
  --out-pred outputs/prelabels/pred_after_controlnet.json

# Xuất bảng so sánh ΔmAP & Pre-label Retention Rate chuẩn của nhóm
python -m src.evaluation.evaluate_prelabel \
  --gt data/processed/shift_val_bdd10.json \
  --pred-before outputs/prelabels/pred_before.json \
  --pred-after outputs/prelabels/pred_after_controlnet.json \
  --method-name "ControlNet img2img (t0=0.40)" \
  --out-json outputs/metrics/controlnet_s040.json
```

### Bước 5: Xuất lưới ảnh đối chiếu 3 cột `TP/FP/FN`, Chạy Streamlit Demo & Nạp CVAT (TV5 & Lead 1)
```bash
# Xuất lưới 3 cột tô màu TP (xanh lá) / FP (đỏ) / FN (vàng) + bảng cvat_audit_sheet.csv
python -m src.qa.visualize_comparison \
  --sim-dir data/raw/TV3_delivery/data/processed/demo40 \
  --stylized-dir outputs/local_tv3_demo40 \
  --gt data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json \
  --pred-before outputs/prelabels/demo40_before_yolov8m.json \
  --pred-after outputs/prelabels/demo40_after_sd15_controlnet_yolov8m.json \
  --out-dir outputs/qa_vis --max-samples 40

# Mở dashboard offline (cài bộ dependency nhẹ, chép ảnh theo app/README.md)
pip install -r app/requirements.txt
streamlit run app/demo.py

# Xuất Pre-labels sang chuẩn COCO 1.0 đầy đủ để upload 1-click vào CVAT
python -m src.prelabeling.run_prelabeler \
  --coco-gt data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json \
  --convert-existing-pred outputs/prelabels/tv4_demo40/fda_0.01.json \
  --out-cvat-coco outputs/prelabels/cvat_coco10/cvat_demo40_fda_0.01_coco10.json
```

---

Hướng dẫn web demo Hybrid, dữ liệu chép riêng và giới hạn kết quả: [app/README.md](app/README.md).

## 4. Kiểm thử Tự động (Smoke Test)
```bash
pytest -v
```
