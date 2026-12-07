# Lead 1 — Bàn giao Tuần 1: Quy chuẩn Pre-label, Thống nhất GT & Kết quả Chấm điểm Baseline

**Ngày bàn giao:** 06/12/2026 · **Phụ trách:** Nguyễn Chí Tài (**Lead 1** — Pre-label & Evaluation)  
**Nhánh làm việc:** `feat/lead1-eval-prelabel`

---

## 1. Tóm tắt Sản phẩm Bàn giao Tuần 1 của Lead 1

1. **Khóa cấu hình thực nghiệm trung tâm ([`configs/experiment.yaml`](../configs/experiment.yaml)):**
   - Nguồn dữ liệu: `vkitti2` $\rightarrow$ `bdd100k`, tách scene cố định khớp với gói `TV3_delivery`.
   - Checkpoint Pre-labeler cố định cho mọi phép so sánh Trước/Sau: **`yolov8m.pt`** (`conf = 0.25`, `nms_iou = 0.60`).
   - Chỉ số đánh giá chính: **2D Box `mAP@[50:95]` (%)** và $\Delta\text{mAP}_{50:95}$, kèm `mAP@50`, `AP_small`, `AP_medium`, `AP_large` và `Pre-label Retention Rate` tại ngưỡng cố định `conf >= 0.40`, `IoU >= 0.50 / 0.75`.

2. **Nâng cấp bộ Pre-labeler ([`src/prelabeling/run_prelabeler.py`](../src/prelabeling/run_prelabeler.py)):**
   - Tự động đọc cấu hình từ `configs/experiment.yaml`, xuất bảng ánh xạ & độ phủ 10 lớp (`--print-coverage`).
   - Tự động đọc `output_manifest.json` hoặc khớp linh hoạt đường dẫn `images/<tên_ảnh>.jpg` (gói `TV3_delivery`) với `<tên_ảnh>.jpg` phẳng (đầu ra local của Lead 2) mà **không sửa đổi ảnh hay file GT gốc**.
   - Xuất kèm sidecar `*.meta.json` ghi nhận checkpoint, ngưỡng, số ảnh xử lý và thời gian suy luận (`avg_ms_per_image`).

3. **Bộ chuẩn hóa GT & Chấm điểm chuẩn 10 lớp ([`src/evaluation/gt_normalization.py`](../src/evaluation/gt_normalization.py), [`src/evaluation/evaluate_prelabel.py`](../src/evaluation/evaluate_prelabel.py), [`src/evaluation/consistency_gate.py`](../src/evaluation/consistency_gate.py)):**
   - Giải quyết trọn vẹn **4 điểm cần thống nhất** mà TV3 và Lead 2 nêu tại [`05_lead2_week1_handoff_week2_plan.md`](05_lead2_week1_handoff_week2_plan.md):
     1. **Chuẩn hóa Category ID:** Tự động ánh xạ `1..10` của `TV3_delivery` về chuẩn `0..9` của `configs/taxonomy_bdd100k.yaml` theo tên lớp.
     2. **Quy ước lớp `Van`:** Mặc định chuẩn (`--van-policy car`) gộp `Van -> car (ID 2)` đúng theo `configs/taxonomy_bdd100k.yaml`; hỗ trợ `--van-policy truck` để chạy đối chứng độ nhạy với bản tạm của TV3.
     3. **Quy ước 17 BBox siêu nhỏ (`< 4 px`):** Mặc định chuẩn (`--min-box-side 4.0`) lọc 17 box nhiễu render `1–3 px` đúng theo `configs/taxonomy_bdd100k.yaml` (`468 -> 451` GT boxes); hỗ trợ `--min-box-side 0` để đối chứng không lọc.
     4. **Ảnh không có GT (`image_id = 400008` ở `val`):** Giữ nguyên trong danh sách ảnh đánh giá (không xóa để làm đẹp điểm); đồng thời tính mẫu số `Retention / Precision` trên tập lớp có gán nhãn trong GT (`car`, `truck`) để không phạt nhầm các phát hiện hợp lệ trên `traffic light` / `traffic sign` vốn có trên ảnh RGB nhưng không được gán trong `bbox.txt` của VKITTI2 (vẫn lưu song song tổng số pre-label cả 10 lớp trong JSON).
   - Tự động đánh dấu `"N/A"` cho các lớp có `0 GT` và kiểm tra tính toàn vẹn (`verify_comparison_integrity`) đảm bảo Trước & Sau dùng đúng cùng một checkpoint.

4. **Bộ kết quả Pre-label & Metrics lưu sẵn cho TV4 / TV5 dựng Demo & Kiểm định CVAT:**
   - Predictions JSON + Metadata: `outputs/prelabels/` (`integration2_*`, `demo40_before_yolov8m.json`, `demo40_after_sd15_controlnet_yolov8m.json`).
   - Bảng điểm JSON + Markdown: `outputs/metrics/` (`integration2_*`, `demo40_sd15_controlnet_{all,train,val,test}.{json,md}`, `demo40_sd15_controlnet_tv3_provisional.{json,md}`, `consistency_demo40_sd15_controlnet.json`).
   - Bộ kiểm thử tự động: [`tests/test_starter_kit.py`](../tests/test_starter_kit.py) kiểm tra đầy đủ các trường hợp biên.

---

## 2. Độ Phủ 10 Lớp `BDD100K` của Checkpoint `yolov8m.pt` trên `TV3_delivery`

| ID (`0..9`) | ID TV3 (`1..10`) | Lớp `BDD100K` | Trạng thái trên `yolov8m.pt` (COCO-80) | Số GT trên `demo40` (Chuẩn `Van->car`, `>=4px`) | Cách báo cáo |
|---:|---:|:---|:---|---:|:---|
| `0` | `1` | `pedestrian` | Hỗ trợ (`COCO[0] person`) | `0` | `N/A` |
| `1` | `2` | `rider` | Thiếu trên COCO-80 (cần `--bdd10-weights`) | `0` | `N/A` |
| `2` | `3` | **`car`** | **Hỗ trợ đầy đủ (`COCO[2] car`)** | **`441`** | **Chấm chính thức** |
| `3` | `4` | **`truck`** | **Hỗ trợ đầy đủ (`COCO[7] truck`)** | **`10`** | **Chấm chính thức** |
| `4` | `5` | `bus` | Hỗ trợ đầy đủ (`COCO[5] bus`) | `0` | `N/A` |
| `5` | `6` | `train` | Hỗ trợ đầy đủ (`COCO[6] train`) | `0` | `N/A` |
| `6` | `7` | `motorcycle` | Hỗ trợ đầy đủ (`COCO[3] motorcycle`) | `0` | `N/A` |
| `7` | `8` | `bicycle` | Hỗ trợ đầy đủ (`COCO[1] bicycle`) | `0` | `N/A` |
| `8` | `9` | `traffic light` | Hỗ trợ đầy đủ (`COCO[9] traffic light`) | `0` *(26 preds)* | `N/A` (không tính FP oan) |
| `9` | `10` | `traffic sign` | Hỗ trợ một phần (`COCO[11] stop sign`) | `0` *(4->8 preds)* | `N/A` (không tính FP oan) |

---

## 3. Kết quả Đánh giá Thực tế trên Sản phẩm Tuần 1 (TV3 + Lead 2)

### 3.1. Bộ `demo40` đầy đủ (40 ảnh, 451 GT boxes — Baseline SD1.5 + ControlNet Canny `s=0.40`)

| Chỉ số | Trước Style Transfer (Sim gốc) | Sau Style Transfer (SD1.5 ControlNet) | Chênh lệch ($\Delta$) |
| :--- | ---: | ---: | ---: |
| **`mAP@[50:95]` (%) [Chỉ số chính]** | **20.58** | **17.12** | **-3.46** |
| **`mAP@50` (%)** | 33.58 | 28.41 | **-5.17** |
| **`AP_small` (`< 32² px`, n=242)** | 5.89 | 4.30 | **-1.59** |
| **`AP_medium` (`32²–96² px`, n=153)** | 25.41 | 20.79 | **-4.62** |
| **`AP_large` (`>= 96² px`, n=56)** | 38.47 | 38.08 | **-0.39** |
| **`Retention / Precision @IoU>=0.5` (%)** | 89.74 (175/195) | 90.75 (157/173) | **+1.01** |
| **`Retained GT Recall @IoU>=0.5` (%)** | 38.80 (175/451) | 34.81 (157/451) | **-3.99** |
| **Theo lớp — `car` `AP@[50:95]` (n=441)** | 22.98 | 20.03 | **-2.95** |
| **Theo lớp — `truck` `AP@[50:95]` (n=10)** | 18.19 | 14.20 | **-3.99** |

### 3.2. Phân tách theo Split cố định của TV3 & Đối chứng Quy ước GT

| Tập đánh giá / Cấu hình GT | Số ảnh (GT) | `mAP@[50:95]` Trước | `mAP@[50:95]` Sau | $\Delta\text{mAP}_{50:95}$ | `Retention @0.5` Trước $\rightarrow$ Sau | `Recall @0.5` Trước $\rightarrow$ Sau |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| **`integration2` · SD1.5 ControlNet** | 2 (79) | 11.55 | 8.71 | **-2.84** | 84.21% $\rightarrow$ 92.31% (**+8.10**) | 20.25% $\rightarrow$ 15.19% (**-5.06**) |
| **`integration2` · Realistic Vision V5.1** | 2 (79) | 11.55 | 8.14 | **-3.41** | 84.21% $\rightarrow$ 92.86% (**+8.65**) | 20.25% $\rightarrow$ 16.46% (**-3.79**) |
| **`demo40` · `train` (Scene01, 02, 06)** | 24 (227) | 15.64 | 12.27 | **-3.37** | 90.48% $\rightarrow$ 90.91% (**+0.43**) | 41.85% $\rightarrow$ 35.24% (**-6.61**) |
| **`demo40` · `val` (Scene18)** | 8 (35) | 51.68 | 44.07 | **-7.61** | 94.12% $\rightarrow$ 90.62% (**-3.50**) | 91.43% $\rightarrow$ 82.86% (**-8.57**) |
| **`demo40` · `test` (Scene20)** | 8 (189) | 50.41 | 38.62 | **-11.79** | 87.27% $\rightarrow$ 92.31% (**+5.04**) | 25.40% $\rightarrow$ 25.40% (**+0.00**) |
| **Đối chứng TV3 tạm (`Van->truck`, `<4px` giữ nguyên)** | 40 (468) | 21.51 | 17.45 | **-4.06** | 93.33% $\rightarrow$ 95.38% (**+2.05**) | 38.89% $\rightarrow$ 35.26% (**-3.63**) |

### 3.3. Nhận xét Kỹ thuật Quan trọng (Cơ sở cho Tuần 2)

1. **Nhất quán định tính & định lượng với ghi chú của Lead 2:** Đúng như Lead 2 đã quan sát bằng mắt thường (ảnh SD1.5 ControlNet Canny ở `strength=0.40` hơi tối và làm nhòe chi tiết xe ở xa), số liệu định lượng xác nhận:
   - Nhóm vật thể lớn ở gần (**`AP_large`**) gần như **được bảo toàn hoàn toàn** (`38.47% -> 38.08%`, trên `val` còn **tăng `+2.11%`** từ `49.34% -> 51.45%` và trên `test` **tăng `+0.17%`**).
   - Sự sụt giảm $\Delta\text{mAP}_{50:95} = -3.46\%$ tập trung chủ yếu ở **xe cỡ trung bình và nhỏ ở xa** (`AP_medium` giảm `-4.62%`, `AP_small` giảm `-1.59%`), khiến tổng số box phát hiện vượt ngưỡng giảm từ `195` xuống `173` (kéo `Recall` giảm `-3.99%`, dù `Precision / Retention Rate` của các box còn lại tăng nhẹ `+1.01%` lên `90.75%`).
2. **Ý nghĩa trực tiếp cho Tuần 2:**
   - Kết quả Baseline A này cung cấp **đường cơ sở định lượng hoàn chỉnh và trung thực** (báo rõ cả chênh lệch âm theo đúng quy ước đề tài).
   - Chứng minh bằng số liệu lý do cần thử nghiệm: (a) baseline **FDA** của TV4 (bảo toàn pha/biên 100% và dùng ảnh thực BDD100K), (b) giảm nhẹ `denoising_strength` (`0.25–0.30`) hoặc dùng SDXL/RealVisXL trên `train/val`, và (c) bật **Instance-Protected Blending (`--protect-small`)** ở Mức B để cứu nhóm `AP_small` / `AP_medium`.

---

## 4. Lệnh Chạy Lại Chuẩn (Reproducibility)

Khi đã đặt gói `TV3_delivery` tại `data/raw/TV3_delivery/` (như hướng dẫn của Lead 2), mọi thành viên chạy lại toàn bộ bước của Lead 1 bằng 3 lệnh sau từ thư mục `N3-10B-sim2real-style-transfer`:

```bash
# 1. Sinh pre-label trước & sau bằng cùng checkpoint yolov8m.pt
python -m src.prelabeling.run_prelabeler \
  --config configs/experiment.yaml \
  --weights weights/yolov8m.pt \
  --image-dir data/raw/TV3_delivery/data/processed/demo40 \
  --coco-gt data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json \
  --out-pred outputs/prelabels/demo40_before_yolov8m.json

python -m src.prelabeling.run_prelabeler \
  --config configs/experiment.yaml \
  --weights weights/yolov8m.pt \
  --image-dir outputs/local_tv3_demo40 \
  --coco-gt data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json \
  --out-pred outputs/prelabels/demo40_after_sd15_controlnet_yolov8m.json

# 2. Chấm điểm ΔmAP@[50:95], Retention Rate & xuất bảng 10 lớp BDD100K
python -m src.evaluation.evaluate_prelabel \
  --config configs/experiment.yaml \
  --gt data/raw/TV3_delivery/data/processed/demo40/vkitti2_demo40_bdd10.json \
  --pred-before outputs/prelabels/demo40_before_yolov8m.json \
  --pred-after outputs/prelabels/demo40_after_sd15_controlnet_yolov8m.json \
  --manifest data/raw/TV3_delivery/data/splits/manifest.json \
  --split all --van-policy car --min-box-side 4.0 \
  --method-name "Demo-40 (all) · SD1.5 + ControlNet Canny (s=0.40)" \
  --out-json outputs/metrics/demo40_sd15_controlnet_all.json \
  --out-md outputs/metrics/demo40_sd15_controlnet_all.md

# 3. Chạy kiểm thử tự động
pytest -v
```

> **Dành cho TV5 (`visualize_comparison.py`):** Lưu ý các file `outputs/prelabels/*.json` đã được xuất theo chuẩn ID `0..9` (`car=2, truck=3`). Khi dựng ảnh đối chiếu 3 cột từ `vkitti2_demo40_bdd10.json` của TV3 (vốn đánh ID `1..10`), hãy gọi hàm `normalize_coco_gt` trong `src.evaluation.gt_normalization` để đồng bộ nhãn GT và nối tên file ảnh qua `basename`.

---

## 5. Bổ sung Sau Merge Nhánh TV4 (`main` ngày 07/12/2026)

Để **TV5** dựng Demo & kiểm định CVAT ngay từ nhánh `main` mà không bị thiếu các file JSON/CSV của **TV4** (vốn bị `.gitignore` chặn ở nhánh cũ trước khi merge) và hoàn thiện kiểm chứng mã băm checkpoint (`SHA-256`), Lead 1 đã đồng bộ bổ sung:

1. **Mã băm `detector_weights_sha256` trong mọi sidecar `.meta.json`:** `run_prelabeler.py` tự động tính SHA-256 của checkpoint (`yolov8m.pt` = `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`, khớp 100% với bản chạy của TV4) và `evaluate_prelabel.py` kiểm tra chéo mã băm này.
2. **Manifest 40 ảnh thực `BDD100K` ban ngày tái lập trực tiếp từ Drive nhóm:** [`data/splits/bdd100k_fda_ref40_manifest.json`](../data/splits/bdd100k_fda_ref40_manifest.json) (8 video ban ngày × 5 frame từ `bdd100k/images/track/val`, kèm Drive ID & SHA-256). *(Báo cáo pilot cục bộ riêng của TV4 vẫn giữ nguyên tại [`07_tv4_fda_integration.md`](07_tv4_fda_integration.md)).*
3. **Đầy đủ kết quả FDA lưu sẵn trên `main` cho TV5 đọc trực tiếp:**
   - Ảnh stylized FDA chuẩn `beta=0.01`: `outputs/fda_tv3_demo40_b001/` (40 ảnh phẳng + `output_manifest.json`, cấu trúc giống hệt `outputs/local_tv3_demo40/` của Lead 2).
   - Pre-labels + Sidecar SHA-256: `outputs/prelabels/tv4_demo40/fda_{0.005,0.01,0.03}.json`.
   - Bảng điểm $\Delta\text{mAP}$ & QA CSV/JSON: `outputs/metrics/tv4_demo40/` (`fda.json`, `qa_fda_*.json`, `review_fda_*.csv`, `eval_{0.005,0.01,0.03}_{all,train,val,test}.{json,md}`).
   - Trên bộ `bdd100k_fda_ref40` tái lập từ Drive, **`FDA beta=0.01` đạt $\Delta\text{mAP}_{50:95} = \mathbf{+0.28\%}$ (`20.58% -> 20.86%`) và $\Delta\text{mAP}_{50} = \mathbf{+1.20\%}$ (`33.58% -> 34.78%`)**, còn `FDA beta=0.005` tăng `AP_small` **`+0.42%`** (`5.89% -> 6.31%`).
