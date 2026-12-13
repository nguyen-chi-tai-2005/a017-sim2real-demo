# TV4 · FDA và tích hợp Tuần 1

**Phụ trách:** Nguyễn Cao Ngọc Đức · **Nhánh:** `feat/tv4-fda-integration` · **Lượt chạy:** 07/12/2026

Phần bắt buộc của TV4 là bàn giao ảnh baseline FDA cho Lead 1, kiểm tra tên ảnh, kích thước và bbox trước/sau, rồi chạy lại đánh giá theo cấu hình của nhóm. CycleGAN và Clean-FID là các lượt thăm dò bổ sung.

## Dữ liệu và cấu hình

- Sim là `demo40` của TV3 từ [gói bàn giao](https://drive.google.com/drive/folders/1zd_v-n1IosEtcr-8tXcWm3Lv1bu4_WMV). Đã đối chiếu SHA-256 cho 45 tệp gồm 40 ảnh, COCO GT và bốn tệp split/manifest. Train có 24 ảnh ở Scene01/02/06, val có 8 ảnh ở Scene18, test có 8 ảnh ở Scene20.
- BDD100K lấy từ gói pilot cục bộ đã chuẩn bị trước. 40 ảnh từ tám video dùng làm tham chiếu FDA; 10 ảnh Real giữ riêng từ hai video `b2505382-272e7823` và `b255cd6c-5ccba454` dùng cho Clean-FID. Gói TV3 cung cấp ảnh Sim và nhãn gốc. Các thư mục Real đặt riêng trong `data/raw/`.
- Chạy các module pre-label và evaluator của Lead 1 ở commit `a5b4eb1`, dùng cùng checkpoint `yolov8m.pt` từ Ultralytics Assets v8.4.0 cho cả bốn lượt. Lead 1 ghi tên checkpoint nhưng chưa ghi hash trong sidecar cũ. SHA-256 của bản dùng trong lượt này là `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`. Ngưỡng detection 0.25, NMS IoU 0.60, Retention/Recall đo tại conf ≥ 0.40 và IoU ≥ 0.50. Bộ GT thô giữ nguyên. Evaluator áp dụng taxonomy 10 lớp, `Van → car` và cạnh bbox tối thiểu 4 px.
- FDA dùng seed 42 và ghép cùng cặp Sim/Real cho cả ba mức beta. Output giữ đường dẫn COCO tương đối `images/Scene...jpg` bên dưới root đưa vào Lead 1.

## Kết quả baseline FDA

120/120 ảnh thành công trong 15,56 giây. Cả 40 ảnh mỗi beta giữ nguyên kích thước 1242×375 và đường dẫn COCO. QA không thấy lỗi ID, tên ảnh, bbox hoặc mức raster. Ba beta có lần lượt 3, 3, 4 ảnh gắn cờ thay đổi cấu trúc trong bbox. Các cờ này cần TV5 xem lại; bbox cùng tọa độ chưa xác nhận nội dung vật thể được bảo toàn.

| Phương pháp | mAP@[50:95] all | mAP@[50:95] test | AP_small all | AP_small test | Retention @0.50 test | Recall @0.50 test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sim gốc | 20,59 | 50,45 | 6,13 | 5,84 | 88,89 | 25,40 |
| FDA 0.005 | 21,19 | 43,70 | 5,70 | 5,46 | 89,58 | 22,75 |
| FDA 0.01 | 20,97 | 43,66 | 5,63 | 5,36 | 91,84 | 23,81 |
| FDA 0.03 | 21,37 | 50,42 | 5,11 | 4,81 | 95,83 | 24,34 |

Đơn vị bảng là %. Tập all có 40 ảnh và 451 bbox sau chuẩn hóa. Tập test có 8 ảnh và 189 bbox, trong đó chỉ 2 bbox truck. Cả ba beta làm AP_small và Recall giảm trên test. Beta 0.03 gần mAP tổng của ảnh gốc nhất trên test (−0,03 điểm) và có Retention cao hơn (+6,94 điểm), đồng thời AP_small giảm 1,03 điểm. Dùng beta 0.03 để đối chiếu khi báo cáo baseline. Giữ ảnh gốc làm đối chứng và kiểm tra thêm trên nhiều scene trước khi chọn cấu hình. Chỉ có car và truck đủ GT để chấm trong gói này.

## Cách chạy lại và bàn giao

Từ thư mục dự án trong A-017, đặt gói TV3 dưới `data/raw/TV3_delivery`, hai thư mục Real dưới `data/raw`, và model trong `weights`. Dùng output root mới khi chạy lại FDA. Khi dùng Clean-FID 0.1.35 với cache Inception do Clean-FID phân phối, đặt `inception-2015-12-05.pt` dưới `weights`.

```powershell
$sim = 'data/raw/TV3_delivery/data/processed/demo40'
$gt = "$sim/vkitti2_demo40_bdd10.json"
$img = 'data/stylized/tv4_demo40'
$out = 'outputs/metrics/tv4_demo40'
$viz = 'outputs/visualizations/tv4_demo40'
python -m src.style_transfer.fda --sim-dir $sim --real-dir data/raw/tv4_bdd_reference --out-dir $img --sweep --seed 42 --report "$out/fda.json" --gallery-dir "$viz/fda"
foreach ($beta in '0.005','0.01','0.03') {
    python -m src.style_transfer.check_quality --sim-dir $sim --stylized-dir "$img/fda_$beta/images" --coco-gt $gt --gallery "$viz/qa_fda_$beta" --report "$out/qa_fda_$beta.json" --review-csv "$out/review_fda_$beta.csv"
}
python -m src.style_transfer.measure_fid --sim-dir $sim --real-dir data/raw/tv4_bdd_eval --fda-root $img --fda-report "$out/fda.json" --weights-dir weights --out-json "$out/fid_demo40.json" --device cuda --seed 42
python -m pytest -q tests/test_tv4_style_transfer.py
```

Để chạy lại phần Lead 1, dùng checkout `feat/lead1-eval-prelabel` và làm việc từ thư mục dự án trong checkout đó. Đặt `$project` thành đường dẫn tuyệt đối đến thư mục dự án TV4; các biến dưới đây trỏ tới dữ liệu và đầu ra của TV4.

```powershell
$sim = "$project/data/raw/TV3_delivery/data/processed/demo40"
$gt = "$sim/vkitti2_demo40_bdd10.json"
$weights = "$project/weights/yolov8m.pt"
$manifest = "$project/data/raw/TV3_delivery/data/splits/manifest.json"
$pred = "$project/outputs/prelabels/tv4_demo40"
$out = "$project/outputs/metrics/tv4_demo40"
python -m src.prelabeling.run_prelabeler --image-dir $sim --coco-gt $gt --out-pred "$pred/before.json" --weights $weights --conf 0.25 --nms-iou 0.60 --device cuda:0
foreach ($beta in '0.005','0.01','0.03') {
    python -m src.prelabeling.run_prelabeler --image-dir "$project/data/stylized/tv4_demo40/fda_$beta/images" --coco-gt $gt --out-pred "$pred/fda_$beta.json" --weights $weights --conf 0.25 --nms-iou 0.60 --device cuda:0
    foreach ($split in 'all','test') {
        python -m src.evaluation.evaluate_prelabel --gt $gt --pred-before "$pred/before.json" --pred-after "$pred/fda_$beta.json" --manifest $manifest --split $split --van-policy car --min-box-side 4.0 --method-name "FDA $beta ($split)" --out-json "$out/eval_${beta}_$split.json" --out-md "$out/eval_${beta}_$split.md"
    }
}
```

TV5 nhận gallery `outputs/visualizations/tv4_demo40`, CSV `review_fda_*.csv` trong thư mục metrics, COCO GT nguyên bản và predictions của Lead 1. Overlay đọc category theo tên để nhận đúng cả ID tạm 1–10 và ID chuẩn 0–9. Kiểm định hình ảnh vẫn do reviewer thực hiện. Dữ liệu, ảnh xuất và trọng số nằm ở các thư mục Git bỏ qua, cấu hình và kết quả tóm tắt đi theo nhánh.

QA mặc định tìm biên Canny trong bán kính 1 px theo mỗi trục. Dùng `--edge-radius-px 2` để chạy đối chứng khi cần phân biệt dịch biên nhẹ với biên bị mất. Chọn đường dẫn report, review CSV và gallery riêng cho lượt đối chứng. JSON ghi bán kính thực tế dùng cho cả ảnh và bbox. Bán kính rộng hơn có thể khớp cả một biên lân cận thuộc vật thể khác, vì vậy giữ cùng bán kính khi so sánh phương pháp và dùng overlay để xác nhận.

Ngưỡng Canny mặc định là `50 120`. Nếu ảnh sau chuyển phong cách giảm tương phản, có thể chạy đối chứng với `--canny-thresholds 30 80`. QA áp dụng cùng cặp ngưỡng cho ảnh gốc, ảnh stylized và các crop bbox, rồi lưu cấu hình vào JSON. Recall bằng 0 nghĩa là không tìm thấy biên khớp theo cấu hình đã chọn. Khi ảnh gốc không có biên, báo cáo ghi `null`. Đối chiếu overlay trước khi kết luận mất chi tiết.

Khi quét nhiều beta, FDA resize ảnh tham chiếu một lần cho mỗi cặp bằng cùng nội suy bilinear. Thời gian chuẩn bị cặp dùng chung được tính vào thời gian tổng.

Notebook [TV4 trên GPU](../notebooks/tv4_fda_cyclegan.ipynb) dùng bốn thư mục split và CSV `split,file_name,group`. Với TV3, group là scene, và với BDD100K video là ID video. Notebook đã kiểm tra schema và cú pháp, chưa chạy trực tiếp trên Colab/Kaggle.


## Thử nghiệm bổ sung

Clean-FID trên 40 Sim và 10 Real lần lượt là 395,91 với ảnh gốc, 376,37 ở beta 0.005, 384,54 ở beta 0.01 và 415,41 ở beta 0.03. Real eval đến từ hai video, vì vậy chỉ dùng các điểm này để mô tả pilot. Chênh lệch FID và AP_small phản ánh hai phép đo khác nhau. Xem `fid_demo40.csv` và `fid_demo40.json` trong thư mục metrics.

CycleGAN dùng checkout chính thức tại `2a7afba2895d52556dd5dfe07e8555ef657ced6f`. Một epoch smoke test dùng 24 bước ở 256×256, lấy 24 ảnh Sim train của TV3 và giới hạn Real train ở 24 ảnh trong gói 40 ảnh tham chiếu. Cả bốn thư mục train/test được kiểm tra theo scene/video và hash pixel. Train mất 26,90 giây, peak CUDA reserved 6.872 MiB. Generator G_A xuất 8/8 ảnh Scene20 ở kích thước gốc, trung bình 0,202 giây mỗi ảnh. QA gắn cờ 5 ảnh để xem lại. Checkpoint này chỉ xác nhận luồng chuẩn bị, train và inference hoạt động.

Với CycleGAN, dùng `cyclegan_runner prepare --groups-csv` trên các thư mục đã tạo từ manifest TV3, `train --epochs 1 --max-images 24 --seed 42`, rồi `infer --epoch 1` trên testA. Xem các ô trong notebook để cấu hình đầy đủ. Giữ val riêng khi cần chọn cấu hình. Kết quả đối chứng 8 ảnh Sim và 10 ảnh Real ở `fid_test8.csv` sau khi chạy Clean-FID với cùng tám ảnh ở mỗi phương pháp. Có thể tái dùng các ảnh FDA đã lưu bằng cách lấy tám file theo manifest test.
