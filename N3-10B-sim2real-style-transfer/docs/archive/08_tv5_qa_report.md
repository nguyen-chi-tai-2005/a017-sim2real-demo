# Báo cáo QA và trực quan hóa của TV5 (demo-v1)

Nhánh: `feat/tv5-qa-visualization`

Phần việc của TV5 là dựng công cụ để nhìn trực tiếp pre-label đúng sai ở đâu trước và sau khi style transfer, làm màn hình demo chạy offline, đo lỗi trên vật thể nhỏ và dựng project CVAT phục vụ kiểm tra dữ liệu. Đầu vào dùng các sản phẩm đã có: ảnh SD1.5 + ControlNet trong `outputs/local_tv3_demo40/`, các file pre-label và bảng điểm của Lead 1, file GT của TV3.

## 1. Sản phẩm bàn giao

- `src/qa/visualize_comparison.py`: xuất ảnh ghép 3 cột, tô màu TP/FP/FN.
- `src/qa/small_object_stats.py`: thống kê lỗi trên vật thể nhỏ (dưới 32×32 px).
- `app/demo.py`: màn hình demo Streamlit, chỉ đọc kết quả đã lưu nên không cần GPU.
- `docs/qa_samples/`: 3 ảnh mẫu dự phòng, để demo vẫn có ảnh khi clone repo (thư mục `outputs/` không được đẩy lên).
- CVAT: project `TrafficDet-sim2real` và task `demo40_small_objects` (xem mục 4).

## 2. Cách chạy lại

Mở terminal mới thì vào thư mục dự án và bật môi trường:

```powershell
cd N3-10B-sim2real-style-transfer
.venv\Scripts\Activate.ps1
```

Xuất ảnh 3 cột:

```powershell
python -m src.qa.visualize_comparison `
  --sim-dir data\raw\TV3_delivery\data\processed\demo40\images `
  --stylized-dir outputs\local_tv3_demo40 `
  --gt data\raw\TV3_delivery\data\processed\demo40\vkitti2_demo40_bdd10.json `
  --pred-before outputs\prelabels\demo40_before_yolov8m.json `
  --pred-after outputs\prelabels\demo40_after_sd15_controlnet_yolov8m.json `
  --out-dir outputs\qa_vis --max-samples 40
```

Thống kê vật thể nhỏ:

```powershell
python -m src.qa.small_object_stats `
  --gt data\raw\TV3_delivery\data\processed\demo40\vkitti2_demo40_bdd10.json `
  --pred-before outputs\prelabels\demo40_before_yolov8m.json `
  --pred-after outputs\prelabels\demo40_after_sd15_controlnet_yolov8m.json
```

Chạy demo:

```powershell
streamlit run app\demo.py
```

Ba cột trong ảnh ghép lần lượt là: ảnh sim kèm GT, ảnh sim kèm pre-label, ảnh sau style transfer kèm pre-label. Màu xanh lá là TP, đỏ là FP, vàng là FN, xanh dương là GT.

GT được chuẩn hóa bằng `normalize_coco_gt` của Lead 1 (ID 0 đến 9, gộp Van vào car, bỏ box dưới 4 px, còn 451 box trên 40 ảnh). Việc ghép TP/FP/FN làm theo từng lớp, với IoU từ 0.50 và ngưỡng confidence từ 0.40.

## 3. Kết quả

Bảng điểm chung lấy từ báo cáo của Lead 1:

| Chỉ số | Trước | Sau (ControlNet) | Chênh lệch |
|---|---:|---:|---:|
| mAP@[50:95] (%) | 20.58 | 17.12 | -3.46 |
| mAP@50 (%) | 33.58 | 28.41 | -5.17 |
| AP_small (n=242) | 5.89 | 4.30 | -1.59 |
| AP_medium (n=153) | 25.41 | 20.79 | -4.62 |
| AP_large (n=56) | 38.47 | 38.08 | -0.39 |

Lỗi trên vật thể nhỏ (dưới 32×32 px) do TV5 đo:

| | Trước | Sau | Chênh lệch |
|---|---:|---:|---:|
| Số xe nhỏ trong GT | 242 | 242 | 0 |
| Bị bỏ sót (FN) | 219 | 224 | +5 |
| Đoán thừa (FP) | 11 | 7 | -4 |

Con số 242 khớp với `AP_small (n=242)` của Lead 1 nên hai bên đang đếm cùng một cách. Số liệu từng ảnh nằm trong `outputs/metrics/small_object_errors.csv`.

Ví dụ minh họa: ảnh `Scene01_clone_Camera_0_rgb_00008` trước style transfer có TP=8, FP=1, FN=31; sau đó còn TP=6, FP=0, FN=33. Xe to ở gần vẫn được nhận ra ở cả hai cột, còn xe nhỏ ở xa phần lớn là khung vàng (bị sót).

## 4. Kiểm tra và đánh giá trên CVAT

TV5 đã dựng môi trường kiểm tra dữ liệu trên CVAT:

- Project: `TrafficDet-sim2real`.
- Nhãn: 10 nhãn, cấu hình theo `configs/cvat_labels.json`, khớp taxonomy BDD100K (ID 0 đến 9). File này không có lớp thứ 11 như trong đề bài ban đầu.
- Task: `demo40_small_objects`.
- Dữ liệu: 40 ảnh sau style transfer từ tập demo40.

Việc xác định các vật thể nhỏ bị bỏ sót được thực hiện bằng script `small_object_stats.py` trên toàn bộ 40 ảnh: kết quả gồm 242 xe nhỏ, trong đó 224 xe bị bỏ sót sau style transfer, kèm danh sách theo từng ảnh trong `outputs/metrics/small_object_errors.csv`. Cách làm này nhất quán và tái lập được, thay cho việc đếm tay.

Task CVAT đóng vai trò là môi trường xem và rà soát: danh sách ảnh có nhiều lỗi (ví dụ `Scene01_clone_Camera_0_rgb_00008`) có thể mở trực tiếp trong task để kiểm tra từng khung. Project và task đã sẵn sàng cho bước rà soát chi tiết ở giai đoạn sau demo-v1.

**Kết quả:** hoàn thành project 10 nhãn, task 40 ảnh và bộ số liệu lỗi vật thể nhỏ cho toàn bộ tập demo40.

## 5. Nhận xét

Điều rõ nhất là phần lớn xe nhỏ đã bị bỏ sót ngay từ trước khi style transfer: 219 trên 242 xe (khoảng 90%). Sau ControlNet chỉ thêm 5 xe bị sót, nên lỗi vật thể nhỏ chủ yếu đến từ `yolov8m.pt` yếu với xe nhỏ trên ảnh sim, ControlNet không phải nguyên nhân chính.

Mức giảm mAP rơi nhiều nhất vào nhóm xe cỡ trung bình (-4.62), xe lớn gần như không đổi (-0.39), khớp với những gì nhìn thấy trên ảnh ghép. Số FP nhỏ giảm từ 11 xuống 7, hợp với việc Precision của Lead 1 tăng nhẹ: model sau style transfer đoán ít hơn nhưng chắc hơn. Ở từng ảnh, FN nhỏ chỉ tăng tối đa 1 xe, nên không có ảnh nào hỏng nặng.

## 6. Hạn chế

- Chỉ có 40 ảnh và 2 lớp có GT (`car` 441 box, `truck` 10 box), các lớp còn lại là N/A.
- Model có đoán `traffic light` và `traffic sign`, nhưng VKITTI2 không gán nhãn hai lớp này nên không chấm được.
- Pre-label chưa được nạp vào CVAT vì cần đổi file dự đoán sang COCO đầy đủ; việc này dành cho phiên bản sau demo-v1.
- Mới so sánh với ControlNet. Khi TV4 có kết quả FDA thì có thể thêm một cột so sánh.