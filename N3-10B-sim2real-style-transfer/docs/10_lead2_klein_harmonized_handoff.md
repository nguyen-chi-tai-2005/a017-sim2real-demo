# Lead 2: Bàn giao Klein Harmonized ★ (màu Klein) + chọn seed rẻ

## Tóm tắt

- **Sản phẩm:** ảnh SIM (VKITTI2) qua Klein 4B NF4 (không fine-tune), rồi hậu xử lý Klein-First.
  Bản mặc định trên demo là **Klein Harmonized ★ (màu Klein)**: ngoài vùng phải sửa, ảnh giữ
  **đúng từng pixel** của Klein thô. Chỉ những chỗ Klein vẽ thêm vật thể lạ (SegFormer + Edge Gate)
  hoặc làm mất xe mới được thay bằng nội dung SIM, rồi vá màu theo vùng Klein xung quanh.
- **Chọn seed rẻ:** sinh seed 31337 trước, chỉ sinh lại bằng seed 2024, rồi 7, khi ảnh trượt kiểm tra.
  Kiểm tra không dùng nhãn GT. Trung bình 1.7 lần sinh/ảnh (~17 s GPU/ảnh trên RTX 4050 Laptop).
- **Kết quả:** trên TEST 8, bản ★ có mAP50-95 **54.14**, cao hơn SIM gốc (51.22) và Klein thô (50.86).
  Trên VAL 8, bản ★ đạt 52.69, thấp hơn SIM gốc 53.58. Còn 2 ảnh mất 1 box (xem *Giới hạn*).
- Toàn bộ là **thử nghiệm trên 16 ảnh**, không phải benchmark độc lập. Seed 31337 được chọn
  từ chính 16 ảnh này.

## Chạy demo trên máy khác

Làm theo [04_demo_portable.md](04_demo_portable.md). Ảnh demo (555 file, ~257 MiB: bundle Harmonized
TEST 8 / VAL 8 + W2 TEST 52 + ảnh pilot cũ) đã được commit vào Git, nên chỉ cần `git pull` rồi
`python tools/run_demo.py`. Không cần gói zip. Danh sách file: `python tools/demo_setup.py list`.

Gói zip vẫn tạo được bằng `export` nếu cần chuyển máy không có Git; `import` giờ nhận tối đa 1000 file
mỗi gói (trước đây là 500). Không commit `seeds/`, `_seed42/`, `_pre_smooth/`, ảnh so sánh JPEG hay model.

### Giao diện (trang Sim2Real Studio)

- **Thanh bên:** chọn tập TEST/VAL (8 ảnh mỗi tập) hoặc W2 TEST (52 ảnh) và khung hình. Công tắc "Xem báo cáo cũ"
  dùng để mở các trang Tuần 1–2.
- **Dải chỉ số:** mAP@[50:95], Precision, chi phí và tốc độ của bản ★.
- **Khung đối chiếu Trước/Sau:** chọn 2 trong 7 phiên bản: SIM gốc, Klein thô, Guard cũ, Soft-FDA,
  Harmonized cũ, Harmonized · màu dashcam, Klein Harmonized ★ (màu Klein). Có 2 cách xem:
  kéo đối chiếu hoặc đặt song song. Có thêm phóng to chi tiết và nút tải ảnh.
- **"Cơ chế chặn đồ dư thừa":** Klein thô → mask (vùng đen = đã sửa) → bản ★.
- **"Bảng điểm đối chứng":** điểm YOLO của 7 phiên bản.
- Khung tải ảnh lên đã bị bỏ khỏi trang này.

Cả 5 phiên bản có Klein đều dựng từ **cùng một ảnh Klein thô** (seed đã chọn), nên so sánh
giữa chúng là công bằng.

## Các phiên bản

| Nhãn demo | File | Cách tạo |
| --- | --- | --- |
| SIM gốc | `original.png` | VKITTI2 |
| Klein thô | `klein_candidate.png` | Klein 4B NF4, 4 bước, guidance 1.0, `RETOUCH_PROMPT`, seed đã chọn |
| Guard cũ | `klein_guarded.png` | `compose_protected` (conservative, chỉ trộn trời/cây) |
| Soft-FDA | `soft_fda_isp.png` | Soft-FDA + ISP trên ảnh SIM, không GPU, không dùng Klein |
| Harmonized cũ | `klein_harmonized_prev.png` | Klein-First ở commit b41e6a0 (bản đông cứng trong `tools/`) |
| Harmonized · màu dashcam | `klein_harmonized.png` | Klein-First hiện tại, có trung hòa màu theo CIE Lab |
| **Klein Harmonized ★** | `klein_harmonized_vivid.png` | Klein-First hiện tại, `VIVID_KWARGS` (`klein_exact=True`) |

Những thay đổi chính so với b41e6a0, trong `src/style_transfer/klein_protection.py`:

- Vá màu vùng sửa theo loại vật liệu (`match_rollback_colour`).
- Lọc vân trên cỏ, cây và đường (bộ lọc texture, dải tán cây; trên đường chỉ bắt vạch kẻ bị thêm/xóa).
- Kiểm tra "tường" giả trên bờ cỏ.
- Vẽ lại xe SIM bị Klein xóa khỏi cụm xe chồng nhau.
- Làm mịn sắc độ màu.
- Tùy chọn `klein_exact`.

## Chọn seed (`src/style_transfer/seed_policy.py`)

Mỗi seed được chấm trên bản ★ của nó. Mốc so sánh là các box xe YOLOv8m tìm thấy trên ảnh SIM
(conf ≥ 0.4, IoU 0.5); không dùng GT.

- `lost`: box SIM không còn tìm thấy.
- `extra`: box mới mà ảnh SIM không có (thường là xe ảo).
- `rollback`: tỷ lệ pixel Klein phải sửa.

Seed **đạt** khi `lost = 0`, `extra = 0` và `rollback ≤ 5%`. Thứ tự thử: 31337 → 2024 → 7.
Nếu không seed nào đạt, chọn seed tốt nhất trong các seed đã thử theo thứ tự ưu tiên
`(lost, extra, rollback)`. [`upload_klein.py`](../src/style_transfer/upload_klein.py) ở chế độ
`--protect-mode harmonized` dùng đúng chính sách này và ghi `seed` cùng `seed_policy`
(các seed đã thử và điểm của chúng) vào metadata.

Vì sao không giữ seed 42 cũ: trên TEST, seed 42 phải sửa 6–35% diện tích ảnh. Seed được chọn đa số
chỉ phải sửa 1–5%, nên giữ được nhiều màu Klein hơn. Kiểm tra `extra` được thêm sau khi thấy ở
500178 seed 31337 sinh một xe trắng ảo, và bản ★ chỉ xóa được một phần.

| Ảnh | Seed chọn | Đã thử | lost / extra | rollback |
| --- | --- | --- | --- | --- |
| TEST 500008 | 7 | 31337, 2024, 7 | 0 / 1 | 2.9% |
| TEST 500119 | 31337 | 31337 | 0 / 0 | 2.3% |
| TEST 500122 | 31337 | 31337 | 0 / 0 | 3.2% |
| TEST 500178 | 2024 | 31337, 2024 | 0 / 0 | 0.9% |
| TEST 500259 | 2024 | 31337, 2024 | 0 / 0 | 1.4% |
| TEST 500331 | 2024 | 31337, 2024, 7 | 0 / 0 | 23.3% |
| TEST 500711 | 31337 | 31337 | 0 / 0 | 2.3% |
| TEST 500790 | 31337 | 31337, 2024, 7 | 0 / 1 | 3.4% |
| VAL 400008 | 31337 | 31337 | 0 / 0 | 4.8% |
| VAL 400119 | 31337 | 31337 | 0 / 0 | 3.0% |
| VAL 400122 | 31337 | 31337 | 0 / 0 | 2.1% |
| VAL 400178 | 2024 | 31337, 2024 | 0 / 0 | 3.3% |
| VAL 400239 | 31337 | 31337 | 0 / 0 | 2.9% |
| VAL 400259 | 2024 | 31337, 2024, 7 | 1 / 0 | 5.6% |
| VAL 400285 | 31337 | 31337 | 0 / 0 | 3.0% |
| VAL 400331 | 31337 | 31337 | 0 / 0 | 2.7% |

Tổng cộng 27 lần sinh cho 16 ảnh (1.7 lần/ảnh), thay vì 80 lần nếu thử cả 5 seed.
Điểm của mọi seed nằm trong `outputs/demo_uploads/multiseed_selection.json`.

## Kết quả YOLOv8m

Checkpoint khóa SHA-256 theo `outputs/klein_realism_pilot/validation_smoke.json`.
GT lấy từ demo40 BDD10 (van tính là car, box ≥ 4 px). TP/FP tính ở conf 0.4, IoU 0.5;
mAP tính từ conf 0.001.

| Phiên bản | TEST TP/FP | TEST mAP50 / 50-95 | VAL TP/FP | VAL mAP50 / 50-95 |
| --- | --- | --- | --- | --- |
| SIM gốc | 48/6 | 65.91 / 51.22 | 32/2 | 92.33 / 53.58 |
| Klein thô | 46/8 | 65.52 / 50.86 | 30/0 | 85.15 / 48.04 |
| Guard cũ | 48/6 | 65.70 / 51.07 | 31/2 | 92.21 / 53.26 |
| Soft-FDA | 45/6 | 65.63 / 50.95 | 31/2 | 91.18 / 52.54 |
| Harmonized cũ | 49/6 | 66.15 / 51.67 | 30/1 | 87.71 / 50.53 |
| Harmonized · màu dashcam | 49/5 | 65.78 / 53.77 | 33/1 | 94.06 / 52.32 |
| **Klein Harmonized ★** | **50/6** | **66.41 / 54.14** | 32/1 | 93.48 / 52.69 |

TEST có 189 box GT (187 car, 2 truck). Recall thấp ở mọi phiên bản (~25%) vì nhiều xe ở xa
rất nhỏ; con số này không phản ánh riêng phương pháp. Kết quả chi tiết nằm trong
`outputs/demo_uploads/{test,val}8_harmonized/assessment_{test,val}8.json`.

## W2 Balanced TEST (52 ảnh, 1222 GT, 6 lớp)

Lead 1 yêu cầu sinh 52 ảnh TEST bằng `src.style_transfer.run_klein_harmonized_batch` (lưu cả bản ★ và bản dashcam)
và chấm Luồng 1 (YOLOv8m, imgsz 1280, `--infer-coco-rider`). Trên demo, chọn **W2 TEST (52 ảnh)** ở thanh bên.

| Phương pháp | mAP@[50:95] | mAP@50 | Prec@0.4 | Recall@0.4 | Gate giữ nhãn |
| --- | --- | --- | --- | --- | --- |
| Sim thô | 7.07 | 10.29 | 87.12 | 26.02 | 30.52% |
| FDA 0.01 | **7.19** | **10.46** | 86.70 | 25.61 | 28.81% |
| Soft-FDA ISP | 6.70 | 9.94 | 87.39 | 24.96 | 28.89% |
| Hybrid ControlNet | 4.72 | 7.60 | 85.33 | 20.95 | 22.91% |
| Klein Harmonized · màu dashcam | 6.42 | 9.59 | 83.11 | 25.37 | 28.48% |
| **Klein Harmonized ★** | 6.77 | 9.71 | 83.25 | 26.02 | **29.21%** |

- Gate là tỷ lệ box GT của Sim mà YOLO vẫn tìm lại được trên ảnh đã chuyển phong cách (IoU ≥ 0.5, cùng lớp),
  tính trên cùng 52 ảnh cho mọi phương pháp. Gate của Sim, FDA và Soft-FDA trên 52 ảnh là file mới
  (`w2_bal_consistency_{raw,fda001,soft_fda_isp}_test52.json`); các file gate chính thức của Lead 1 tính trên 2975 box.
  File GT `sim_week2_balanced_test52_bdd10.json` được tạo lại bằng cách lọc `split == test`; chạy lại gate
  Hybrid ra đúng 22.91% như kết quả của Lead 1.
- Sim, FDA, Soft-FDA và Hybrid được chấm trên Mac (mps), Klein trên CUDA. Chấm lại Sim trên CUDA được 7.10,
  so với 7.07 (lệch +0.03).
- Meta của file dự đoán Klein ghi `num_missing_images: 208`, vì bộ chấm duyệt cả 260 ảnh trong GT nhưng Klein
  chỉ sinh cho TEST. Khi tính điểm với `--split test` thì chỉ dùng đúng 52 ảnh này.
- **Lỗi đã sửa:** `run_klein_harmonized_batch.py` ghi `output_manifest.json` dạng `{"images": [...]}`, trong khi
  `run_prelabeler` đọc dạng danh sách. Hậu quả là lần chấm đầu cho 0 dự đoán. Script giờ ghi dạng danh sách
  (`file_name` = ảnh đầu ra) và ghi thêm `run_summary.json`.
- **Chọn seed trên tập này tốn hơn nhiều:** trung bình 2.65 lần sinh/ảnh (so với 1.7 trên 16 ảnh demo), khoảng
  44 s GPU/ảnh. Chỉ 7/52 ảnh đạt kiểm tra ngay seed đầu, và 32/52 ảnh phải sửa trên 5%. Seed 31337 và
  ngưỡng 5% được chọn trên 16 ảnh demo nên không tổng quát tốt. Nên nới ngưỡng `MAX_ROLLBACK` hoặc
  giảm số seed dự phòng nếu cần tiết kiệm.
- **Chưa chạy cho Klein:** FID (máy này không có 150 ảnh thật BDD100K val) và Luồng 2 (cần sinh Klein
  thêm 156 ảnh train). Lead 1 không yêu cầu hai phần này.

## Giới hạn đã biết

- **TEST 500790:** bản ★ mất 1 TP so với SIM. Xe vẫn còn nhưng box lệch nhẹ (IoU với GT 0.49,
  dưới ngưỡng 0.5). Klein còn vẽ thêm một xe trắng ở lề phải; bản ★ đã xóa được.
- **VAL 400259:** cả 5 seed đều làm mất một xe nhỏ ở xa, nên đổi seed không khắc phục được.
- **TEST 500331:** phải sửa 23% diện tích (sườn đồi). Vùng sửa nhìn mịn hơn phần còn lại của ảnh.
- Seed 42 cũ (bản Harmonized trước đây) không mất box nào so với SIM. Bản mới đổi lấy ít vật thể
  lạ hơn và mAP cao hơn, nhưng đánh đổi 2 trường hợp trên. Nếu cần tuyệt đối không mất box,
  có thể thêm 42 làm seed dự phòng cuối trong `SEED_ORDER`.
- **Chưa chạy trọn trên GPU:** đường sinh ảnh thật `upload_klein.py --protect-mode harmonized`
  có chính sách seed, nhưng chưa chạy thử đầu-cuối. Phần chấm seed đã được kiểm tra và khớp
  16/16 với lần chạy theo lô.
- Kiểm tra bằng YOLO chỉ là thước đo gián tiếp; nó không chấm độ chân thực hay mọi kiểu ảo giác.
  Biển báo, cọc hay cây do Klein thêm vào chỉ bị bắt nếu SegFormer hoặc Edge Gate thấy.
- Bộ nhớ: Klein NF4 cần khoảng 6–7 GB RAM ảo trống. Trên máy 16 GB, nếu WSL đang chạy,
  nên chạy `wsl --shutdown` trước khi sinh ảnh.

## Tái tạo trên máy nguồn

Cần có model Klein, SegFormer, YOLOv8m (`tools/demo_setup.py models`) và các bundle trong
`outputs/demo_uploads/{test,val}8_harmonized/`.

```text
python tools/klein_multiseed.py --generate   # sinh seeds/seed_<n>.png (~10 s/lần sinh)
python tools/klein_multiseed.py --select     # chấm điểm và chọn seed -> klein_candidate.png
python tools/rebuild_klein_baselines.py      # Guard cũ + Harmonized cũ từ Klein đã chọn
python tools/rebuild_harmonized_bundles.py   # Harmonized mới + ★, YOLO, ảnh so sánh
python tools/demo_setup.py export --archive outputs/archives/<tên_mới>.zip
```

Kiểm tra bản code đông cứng: `python tools/rebuild_klein_baselines.py --verify` chạy lại trên
ảnh seed 42 và so với các file cũ trong `_seed42/` và `_pre_smooth/`. Kết quả đã kiểm: khớp từng
pixel cả 16 ảnh.

Test: `python -m pytest tests -q` (104 test, gồm test cho `seed_policy`, `match_rollback_colour`,
`smooth_chroma`, bộ lọc texture của Edge Gate, khôi phục xe bị xóa, `klein_exact` và vạch kẻ đường).
