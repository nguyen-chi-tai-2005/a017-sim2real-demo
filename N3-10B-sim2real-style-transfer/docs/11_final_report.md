# Báo cáo cuối kỳ — Sim2Real Style Transfer và đánh giá chất lượng pre-label

**Đội 017 · A-017 · N3-10B**

**Ngày chốt báo cáo** 13/12/2026 · **Mốc mã nguồn và kết quả** `5233079`

## 1. Tóm tắt

Nhóm xây dựng pipeline chuyển ảnh giao thông mô phỏng sang phong cách ảnh thật, kiểm tra khả năng tái sử dụng nhãn 2D bounding box và đưa nhãn dự đoán vào quy trình rà soát trên CVAT. Thực nghiệm trả lời hai câu hỏi. **Luồng 1** đo ảnh hưởng của chuyển phong cách khi giữ cố định detector. **Luồng 2** đo tác động lên detector được huấn luyện trên dữ liệu Sim và đánh giá trên ảnh BDD100K thật.

Trên **52 ảnh Sim test** có GT thuộc sáu lớp, **FDA β=0.01** đạt mAP@[.50:.95] **7,19%**, tăng **0,12 điểm phần trăm** so với Sim gốc. **Klein Harmonized màu dashcam** đạt Clean-FID thấp nhất (**204,50**), trong khi mAP là **6,42%**. Trên **150 ảnh BDD100K thật**, huấn luyện bằng **FDA β=0.01 + Consistency Gate** nâng mAP từ **4,83% lên 5,29%**, trong khi recall giảm từ **26,96% xuống 24,55%** tại ngưỡng vận hành. Các kết quả cho thấy độ gần miền ảnh thật, chất lượng phát hiện và tỷ lệ giữ box cần được đo riêng.

## 2. Bài toán và phạm vi

Ảnh mô phỏng có thể cung cấp nhãn hộp sẵn, song khác ảnh dashcam thật về màu sắc, ánh sáng, độ tương phản và kết cấu. Chuyển phong cách có thể làm ảnh gần miền đích hơn, đồng thời làm mờ, dịch chuyển, thêm hoặc xóa vật thể. Khi hình học thay đổi, nhãn mô phỏng gốc có thể trở nên sai dù ảnh vẫn giữ nguyên kích thước.

Nhóm dùng taxonomy BDD100K gồm 10 lớp. ID ảnh, tên tệp, kích thước, split và nhãn COCO được dùng để ghép các phiên bản của cùng một ảnh. Trong Luồng 1, GT Sim gốc cung cấp mốc kiểm tra mức giữ cấu trúc. Trong Luồng 2, GT BDD100K kiểm tra khả năng phát hiện trên ảnh thật. CVAT là nơi rà lại box và ghi nhận công chỉnh sửa của người dùng. [Nền tảng nghiên cứu](01_research_report.md) · [Taxonomy BDD100K](../configs/taxonomy_bdd100k.yaml)

## 3. Kiến trúc end-to-end

Đọc từ ô **①** xuống **⑤**. Sau bước chuyển phong cách, pipeline tách thành nhánh **Luồng 1** để đánh giá pre-label và nhánh **Luồng 2** để đánh giá detector trên ảnh thật.

```mermaid
flowchart TD
    D["① Chuẩn bị dữ liệu<br/>Ảnh Sim + COCO + manifest train / val / test"]
    S["② Tạo các phiên bản của cùng ảnh Sim<br/>Sim gốc · FDA · Soft-FDA ISP · Hybrid ControlNet · Klein Harmonized"]
    R["BDD100K tham chiếu<br/>Màu và ánh sáng cho FDA"]
    E["BDD100K Val có nhãn<br/>150 ảnh thật"]
    F["QA ảnh<br/>Clean-FID so với BDD100K<br/>Edge Recall so với ảnh Sim tương ứng"]
    P["③A Luồng 1<br/>YOLOv8m cố định dự đoán trên ảnh gốc và ảnh đã chuyển"]
    Q["④A Đánh giá trên GT Sim<br/>mAP · precision · recall · tỷ lệ giữ nhãn"]
    T["③B Luồng 2<br/>Huấn luyện YOLOv8n trên Sim gốc hoặc Sim đã chuyển + Gate"]
    U["④B Đánh giá trên BDD100K Val<br/>mAP · AP_small · precision · recall"]
    V["⑤ Trình diễn và rà soát<br/>Streamlit đối chiếu kết quả · CVAT nhận pre-label COCO"]

    D --> S
    R --> S
    S -->|"Cùng ảnh test và image_id"| P
    P --> Q
    D -->|"GT Sim tương ứng"| Q
    S -->|"Ảnh của split train"| T
    D -->|"Nhãn train gốc"| T
    T --> U
    E -->|"Ảnh và GT thật"| U
    S --> F
    E -->|"Ảnh thật tham chiếu khi đo FID"| F
    Q --> V
    U --> V
    F --> V
```

### Các phương pháp đã thực nghiệm

- **FDA** thay biên độ tần số thấp của ảnh Sim bằng thống kê từ ảnh thật tham chiếu, giữ pha của ảnh nguồn trong phép biến đổi. Nhóm đối chứng ghép ngẫu nhiên và ghép theo điều kiện ở cùng `β=0.01`. **Soft-FDA ISP** là biến thể dùng cho đối chứng mở rộng.
- **CycleGAN** học dịch ảnh giữa hai miền từ dữ liệu không ghép cặp. TV4 đã chạy 20 epoch và đo riêng trên tập Sim test 36 ảnh.
- **Hybrid ControlNet** kết hợp FDA với chỉnh sửa ảnh có điều kiện. Nhóm cũng khảo sát bảo vệ đối tượng nhỏ và chỉ chỉnh nền trong các pilot.
- **Klein Harmonized** dùng FLUX.2 Klein 4B NF4 pretrained, sinh ảnh trong 4 bước. Hậu xử lý khôi phục vùng mà mô hình có dấu hiệu thêm vật thể hoặc làm mất xe, sau đó hòa màu với vùng xung quanh. Chính sách thử seed dùng box YOLO trên Sim gốc và tỷ lệ diện tích cần sửa. Nhánh này đã có kết quả Luồng 1. [FDA và CycleGAN](07_tv4_week2_handoff.md) · [Hybrid](06_lead2_hybrid_fda.md) · [Klein Harmonized](10_lead2_klein_harmonized_handoff.md)

## 4. Dữ liệu và giao thức đánh giá

| Tập | Quy mô và độ phủ | Vai trò |
|---|---|---|
| `demo40` | 40 ảnh VKITTI2, 451 GT, hai lớp `car` và `truck` | Đối chứng ban đầu và phân tích lỗi vật thể nhỏ. Bảng `all` gồm nhiều split. |
| Sim Week 2 Merged | 329 ảnh, 3.576 GT, 10 lớp trên toàn gói. Train/val/test lần lượt 108/185/36 ảnh | Chuẩn hóa và bàn giao đa nguồn. Train và test của gói này chỉ có `car` và `truck`. |
| W2 Balanced Core | 260 ảnh VKITTI2 + SHIFT, chia 156 train / 52 val / 52 test | Nguồn cho Luồng 1 trên 52 ảnh và Luồng 2 trên 156 ảnh train. Split train có 1.557 GT thuộc sáu lớp. Split test có 1.222 GT thuộc sáu lớp, trong đó 1.155 box là `car`. |
| BDD100K tham chiếu | 240 ảnh trong pool bàn giao Tuần 2 | Ghép theo điều kiện cho FDA và lấy mẫu train CycleGAN. |
| BDD100K Real Val | 150 ảnh, 3.524 GT sau chuẩn hóa, 10 lớp có GT | Đánh giá detector Luồng 2 và làm đối chiếu phân bố ảnh cho Clean-FID. |

Pipeline dùng cùng ID ảnh trong từng phép so sánh. GT được chuẩn hóa về taxonomy dự án, gộp `van` vào `car` và loại hộp có cạnh dưới 4 px theo giao thức đánh giá. Bộ BDD100K tham chiếu dùng để chuyển phong cách được tách khỏi Real Val. [Bàn giao TV3](05_tv3_week2_delivery.md) · [GT W2 Balanced Core](../data/processed/sim_week2_merged/sim_week2_balanced_core_bdd10.json) · [Kiểm toán dữ liệu và checkpoint](../outputs/metrics/week2_consolidated_summary.md)

**Cách đọc số liệu.** mAP@[.50:.95] lấy trung bình AP trên các ngưỡng IoU từ 0,50 đến 0,95. AP_small đo riêng hộp có diện tích dưới 32² px. Ở điểm vận hành conf ≥ 0,40 và IoU ≥ 0,50, **precision** chia số box khớp GT cho số box dự đoán vượt ngưỡng, còn **recall** chia số box khớp cho số box GT. **Gate giữ nhãn** đo tỷ lệ hộp Sim gốc được detector tìm lại ở cùng lớp và IoU ≥ 0,50 theo cấu hình Gate. Clean-FID đo khoảng cách phân bố ảnh, càng thấp càng gần tập BDD100K dùng để đối chiếu. Edge Recall đo phần biên ảnh gốc còn được tìm thấy trong vùng lân cận ở ảnh đã chuyển. [Mã đánh giá pre-label](../src/evaluation/evaluate_prelabel.py) · [Mã Consistency Gate](../src/evaluation/consistency_gate.py)

## 5. Kết quả Luồng 1 — Giữ cố định detector

### 5.1. W2 Balanced TEST — 52 ảnh, 1.222 GT, 6 lớp có GT

Detector YOLOv8m, `imgsz=1280`, dùng tùy chọn `--infer-coco-rider` theo báo cáo Lead 2. Các điểm mAP, precision, recall và Gate dưới đây tính theo phần trăm.

| Phương pháp | mAP@[.50:.95] ↑ | mAP@50 ↑ | Precision ↑ | Recall ↑ | Gate ↑ | Clean-FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Sim gốc | 7,07 | 10,29 | 87,12 | 26,02 | 30,52 | 210,51 |
| FDA β=0.01 | **7,19** | **10,46** | 86,70 | 25,61 | 28,81 | 263,21 |
| Soft-FDA ISP | 6,70 | 9,94 | **87,39** | 24,96 | 28,89 | 214,05 |
| Hybrid ControlNet | 4,72 | 7,60 | 85,33 | 20,95 | 22,91 | 246,98 |
| Klein Harmonized · màu dashcam | 6,42 | 9,59 | 83,11 | 25,37 | 28,48 | **204,50** |
| Klein Harmonized ★ · màu Klein | 6,77 | 9,71 | 83,25 | 26,02 | 29,21 | 205,96 |

FDA β=0.01 cho mAP tốt nhất trong bảng, với chênh lệch nhỏ so với Sim gốc. Klein ★ giữ recall bằng Sim gốc ở ngưỡng đã chọn và có Clean-FID thấp hơn, đồng thời mAP và Gate giữ nhãn đều giảm. Kết quả này hỗ trợ trình diễn quy trình cân bằng giữa phong cách ảnh và bảo toàn nhãn. Độ chênh nhỏ cần được đọc trong bối cảnh một tập test hẹp và phép chấm chạy trên cả MPS lẫn CUDA. Phép kiểm tra lại riêng Sim gốc cho mAP **7,10% trên CUDA** so với **7,07% trên MPS**. Các số FID dùng cùng 150 ảnh BDD100K Real Val. [Luồng 1 và cấu hình Klein](10_lead2_klein_harmonized_handoff.md) · [Clean-FID của cả sáu cấu hình](../outputs/metrics/w2_bal_test52_all6_clean_fid.json)

### 5.2. Đối chứng demo40 và pilot Klein

Trên toàn bộ `demo40`, mAP lần lượt là **20,58%** với Sim gốc, **20,86%** với FDA β=0.01 và **17,12%** với SD1.5 + ControlNet Canny ở strength 0.40. Trong phân tích 242 hộp nhỏ, Sim gốc bỏ sót 219 hộp, FDA β=0.01 bỏ sót 221 hộp và cấu hình ControlNet kể trên bỏ sót 224 hộp tại ngưỡng vận hành. Một ảnh có thể cải thiện dù số lỗi toàn tập tăng.

Ở pilot Klein 8 TEST + 8 VAL, Klein ★ đạt **54,14%** trên TEST 8 so với **51,22%** của Sim gốc, và **52,69%** trên VAL 8 so với **53,58%** của Sim gốc. Chính sách seed được chọn từ các ảnh pilot này, nên đây là kết quả phát triển cấu hình. Bảng W2 Balanced TEST 52 ở trên là đối chứng mở rộng. [Bảng demo40](../outputs/metrics/week2_consolidated_summary.md) · [Phân tích lỗi TV5](09_tv5_week2_qa_cvat_demo_report.md) · [Pilot Klein](10_lead2_klein_harmonized_handoff.md)

### 5.3. Đối chứng TV4 — FDA và CycleGAN trên 36 ảnh Sim test

TV4 chạy hai cấu hình FDA trên cùng 329 ảnh, cùng `β=0.01` và seed 42. CycleGAN học trên 108 ảnh Sim train và 108 ảnh BDD100K tham chiếu trong **20 epoch**, mất **718 giây** (11 phút 58 giây) theo log bàn giao, rồi sinh đủ 36 ảnh test. Bảng dùng 36 ảnh Sim cùng ID và 150 ảnh BDD100K Real Val. QA dùng Canny 50/120 và bán kính 1 px.

| Phương pháp | Clean-FID ↓ | Edge Recall ↑ | Ảnh có cờ thay đổi biên trong box ↓ |
|---|---:|---:|---:|
| Sim gốc | **240,125** | — | — |
| FDA ghép ngẫu nhiên | 283,330 | 94,15% | 6 |
| FDA ghép điều kiện | 278,235 | **95,98%** | **2** |
| CycleGAN, 20 epoch | 253,262 | 83,12% | 23 |

Ghép điều kiện cải thiện cả ba chỉ số so với ghép ngẫu nhiên trong lượt này. CycleGAN có FID thấp hơn hai biến thể FDA nhưng có nhiều cảnh báo biên hơn. Đây là đánh giá thăm dò trên 36 ảnh của `Scene20` với hai lớp có GT. Cờ biên khoanh vùng ảnh cần xem lại. [Báo cáo và lệnh tái lập của TV4](07_tv4_week2_handoff.md)

## 6. Kết quả Luồng 2 — Huấn luyện detector và chấm trên ảnh thật

Benchmark dùng cùng **156 ảnh Sim train** và cùng **150 ảnh BDD100K Real Val**. Bảng so sánh YOLOv8n huấn luyện trên ảnh Sim gốc với YOLOv8n huấn luyện trên ảnh đã chuyển và nhãn giữ lại bằng Consistency Gate. FDA giữ **758/1.557 GT (48,68%)**, còn Soft-FDA ISP giữ **742/1.557 GT (47,66%)**. Do thiết kế này thay đổi cả ảnh và tập nhãn giữ lại, chênh lệch đo được thuộc về **phương pháp chuyển phong cách kết hợp Gate**.

| Dữ liệu huấn luyện | mAP@[.50:.95] ↑ | Thay đổi mAP | mAP@50 ↑ | AP_small ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Sim gốc | 4,83% | — | 8,01% | **0,57%** | 25,64% | **26,96%** |
| FDA β=0.01 + Gate | **5,29%** | **+0,46 đpt** | **8,76%** | 0,53% | 37,66% | 24,55% |
| Soft-FDA ISP + Gate | 5,03% | +0,20 đpt | 8,63% | 0,52% | **40,92%** | 24,23% |

FDA + Gate có mAP cao nhất, còn Soft-FDA ISP + Gate có precision cao nhất ở ngưỡng vận hành. Cả hai có recall và AP_small thấp hơn Sim gốc. Ví dụ, FDA + Gate cho **865/2.297** box dự đoán đúng tại ngưỡng đã chọn, so với **950/3.705** ở Sim gốc. Với cùng **3.524 GT**, số GT tìm được giảm dù tỷ lệ box đúng trong số box dự đoán tăng. Vì vậy, giá trị hỗ trợ gán nhãn còn tùy chi phí sửa box sai và chi phí vẽ bù box thiếu.

Tập ảnh thật có GT cho 10 lớp, trong khi Sim train chỉ có sáu lớp và rất lệch về `car`. AP@[.50:.95] của `pedestrian`, `rider`, `train` và `traffic sign` đều bằng 0 trong ba cấu hình. Ngoài ra, pipeline dùng BDD100K Real Val làm validation trong quá trình huấn luyện, rồi chấm checkpoint `best.pt` trên chính tập đó. Kết quả phản ánh **hiệu năng trên tập validation miền thật**. Cần tập thật độc lập để xác nhận mức cải thiện. [FDA + Gate](../outputs/metrics/luong2_w2_balanced/fda001_gate_real_bdd100k.md) · [Soft-FDA ISP + Gate](../outputs/metrics/luong2_w2_balanced/soft_fda_isp_gate_real_bdd100k.md) · [Giao thức huấn luyện và chấm điểm](../src/evaluation/sim2real_downstream.py)

## 7. Demo và CVAT

Streamlit hiển thị ảnh trước/sau, box dự đoán, ca TP/FP/FN và bảng chỉ số từ kết quả lưu sẵn. Từ thư mục dự án, chạy `python tools/run_demo.py` theo hướng dẫn thiết lập môi trường để mở demo. Luồng CVAT dùng ảnh và pre-label COCO 1.0, với taxonomy 10 lớp và tên tệp tương ứng giữa ảnh và nhãn. Nhóm đã có gói minh họa trên 40 ảnh BDD100K thật chứa **431 box dự đoán trên 7 lớp**. Đây là khối lượng pre-label để rà soát. [Hướng dẫn demo](04_demo_portable.md) · [Báo cáo QA và CVAT](09_tv5_week2_qa_cvat_demo_report.md)

## 8. Hạng mục chưa có kết quả xác nhận

| Hạng mục | Trạng thái tại mốc báo cáo |
|---|---|
| **Klein Edit LoRA** | Bản demo và kết quả đã công bố sử dụng checkpoint NF4 pretrained. Chưa có checkpoint Edit LoRA, thời gian train hoặc bảng so sánh checkpoint gốc với Fine-tuned Klein trong A-017. |
| **Luồng 2 cho Klein, Hybrid ControlNet và CycleGAN** | Các bảng trên 150 ảnh thật hiện có cho FDA β=0.01 + Gate và Soft-FDA ISP + Gate. Chưa có benchmark detector huấn luyện trên các biến thể Klein, Hybrid ControlNet hoặc CycleGAN theo cùng giao thức. |
| **Bảng QA chung trên cùng 36 ảnh của TV4** | Đã có FDA và CycleGAN. Chưa có Edge Recall và cờ QA của ControlNet/Hybrid trên đúng 36 ID này. Hybrid đã có kết quả riêng trên W2 Balanced TEST 52. |
| **Kiểm định tay CVAT** | Có bảng kiểm định 40 ảnh. Tại mốc báo cáo, cả 40 dòng đều trống ở bốn cột đếm tay giữ, sửa, xóa và vẽ thêm box. Chưa có Human CVAT Retention Rate hoặc thời gian sửa nhãn đo thực tế. |
| **Đánh giá độc lập và độ ổn định** | Chưa có bài chấm Luồng 2 trên tập BDD100K thật độc lập với tập chọn checkpoint, hoặc nhiều seed train để ước lượng biến thiên. |
| **Tự động gán nhãn từ giao diện CVAT và Klein chạy trực tiếp** | Repo có luồng nhập COCO. Chưa có xác nhận detector riêng đã đăng ký trong CVAT. Bàn giao Klein ghi nhận nhánh upload với chế độ `harmonized` chưa được xác nhận chạy trọn đầu-cuối trên GPU. |

[Trạng thái Klein](10_lead2_klein_harmonized_handoff.md) · [Bảng chấm tay CVAT](../outputs/metrics/cvat_audit_sheet.csv) · [QA TV4](07_tv4_week2_handoff.md)

## 9. Kết luận

Nhóm đã kết nối được dữ liệu Sim, chuyển phong cách, pre-label, hai luồng đánh giá và trình diễn. **FDA β=0.01** là cấu hình có mAP cao nhất trong các đối chứng Luồng 1 trên 52 ảnh. **FDA β=0.01 + Consistency Gate** cho mAP cao nhất trong các cấu hình đã chấm Luồng 2 trên BDD100K Real Val, với mức tăng **0,46 điểm phần trăm**, đi kèm suy giảm recall và AP_small. **Klein Harmonized** cho FID thấp nhất trong bảng 52 ảnh ở biến thể màu dashcam và cung cấp đầu ra trực quan cho demo.

Để xác nhận lợi ích đối với quy trình gán nhãn, nhóm cần hoàn thành kiểm định tay CVAT và đo số box phải vẽ bù cùng thời gian chỉnh sửa. Để xác nhận lợi ích đối với detector, cần chấm thêm trên tập ảnh thật độc lập và tăng độ phủ các lớp hiếm trong Sim train.
