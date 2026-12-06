# Lead 2 — Bàn giao Tuần 1 và chuẩn bị Tuần 2

Ngày bàn giao: 06/12/2026. Phạm vi commit là sản phẩm Lead 2; việc chấm điểm và
nghiệm thu tích hợp toàn nhóm vẫn do Lead 1/TV4/TV5 phối hợp thực hiện.

## Sản phẩm Tuần 1

- Runner local: `src/style_transfer/diffusion_controlnet.py`, có seed, prompt,
  chọn checkpoint/VAE, CPU offload, ghi metadata và đo thời gian/VRAM.
- Baseline A tắt blending bảo vệ vật thể nhỏ mặc định; không cần GT để sinh ảnh.
- `outputs/local_tv3_integration2/`: hai ảnh tích hợp TV3 bằng SD1.5 + ControlNet Canny.
- `outputs/local_tv3_demo40/`: đủ 40/40 ảnh TV3, giữ tên và kích thước 1242 × 375.
  Tổng thời gian xử lý 219,466 giây, trung bình 5,487 giây/ảnh; peak VRAM PyTorch
  cấp phát 2.814 MiB trên RTX 4050 Laptop 6 GB. Thời gian chưa tính nạp model.
- Trong bộ demo40 có `run_metadata.json`, `run_summary.json`, `output_manifest.json`
  và `tv3_source_manifest.json` để nối lại ảnh với ID/split nguồn.
- `outputs/local_prompt_comparison/`: thử riêng prompt, strength 0.55 và ControlNet
  scale 0.65 trên một ảnh train, cùng seed 42, lưu riêng baseline và ảnh gốc.
- `outputs/local_realistic_vision_integration2/`: hai ảnh thử Realistic Vision V5.1
  với VAE sd-vae-ft-mse; có metadata, revision và tóm tắt đối chiếu.
- `outputs/local_controlnet/`: lượt kiểm tra môi trường ban đầu.

Các ảnh đầu ra nhỏ và JSON của các lượt local được đưa vào Git theo yêu cầu bàn giao.
Model, môi trường Python và dataset thô không nằm trong commit.
Lệnh chạy lại được ghi trong [hướng dẫn local](04_lead2_local_run.md).

## Ghi chú chất lượng và việc sử dụng BDD100K

**Ảnh sinh hiện chưa quá chân thật; chưa có cải thiện thị giác rõ rệt, ổn định so với
ảnh nguồn/baseline.** Một số đầu ra vẫn tối, thay đổi chi tiết xe hoặc vật thể xa.
Đổi prompt chưa tạo khác biệt lớn trên mẫu thử; tăng strength làm thay đổi rõ hơn
nhưng có thể làm ảnh tối, mất màu và biến dạng chi tiết.

**Các lượt local hiện chưa dùng ảnh BDD100K làm ảnh tham chiếu hoặc dữ liệu fine-tune.**
Đầu vào là VKITTI2 từ gói TV3 và model pretrained có sẵn. Cụm “BDD100K style” trong
prompt chỉ là mô tả văn bản, không chứng minh model đã học hoặc khớp miền BDD100K.
Đây là giới hạn của thiết lập hiện tại; chưa có đối chứng để kết luận việc chưa dùng
BDD100K là nguyên nhân duy nhất khiến ảnh chưa chân thật. BDD100K vẫn là chuẩn taxonomy
và miền đích của dự án, không bị loại khỏi kế hoạch.

Chưa thực hiện chấm mAP trước/sau hoặc kiểm định toàn bộ vật thể; tên/kích thước ảnh
khớp nhau không đảm bảo GT BBox còn đúng về ngữ nghĩa.

## Cách Lead 1 / TV5 nhận kết quả

1. Dùng `outputs/local_tv3_demo40/` làm bộ baseline local bàn giao; hai ảnh tích hợp
   nằm riêng trong `outputs/local_tv3_integration2/`.
2. Lấy gói nguồn từ [Drive TV3](https://drive.google.com/drive/folders/1zd_v-n1IosEtcr-8tXcWm3Lv1bu4_WMV).
   GT demo40 là `data/processed/demo40/vkitti2_demo40_bdd10.json` trong gói.
3. COCO nguồn dùng `file_name = images/<tên ảnh>`, còn đầu ra local đặt trực tiếp
   `<tên ảnh>` trong thư mục output. Dùng `output_manifest.json` để nối tên, không sửa
   ảnh/GT gốc hoặc đổi ID ảnh tùy ý.
4. Trước khi chấm điểm, thống nhất ID lớp TV3 1–10 với repo 0–9, mapping Van (TV3:
   truck; repo: car), và quy tắc xử lý 17 BBox có cạnh dưới 4 px. Giữ ảnh không có GT
   trong manifest; không tự xóa để cải thiện điểm. Gói hiện chỉ có nhãn car/truck.

## Chuẩn bị Tuần 2

Hai notebook độc lập với môi trường/model local:

- [SDXL Base + ControlNet Canny](../notebooks/lead2_kaggle_sdxl_controlnet.ipynb).
- [RealVisXL V5.0 + xinsir ControlNet Canny](../notebooks/lead2_kaggle_realvisxl_controlnet.ipynb).

Notebook mặc định lấy đúng bộ `integration2` từ Drive TV3, kiểm tra SHA256, dùng FP16,
CPU offload và hai tiến trình cho hai T4. Mỗi GPU nhận một phần ảnh, không cộng VRAM
hai card thành một. Kết quả gồm ảnh, manifest, model revision, prompt, seed, thời gian,
VRAM và log; có cell đóng gói ZIP. Chọn `DATASET = "demo40"` để chạy toàn bộ bộ demo.

Trạng thái: đã kiểm tra cú pháp và logic chọn ảnh/hash tại local. Theo log người chạy,
bước cài thư viện Kaggle đã thành công; chưa có kết quả xác nhận inference RealVisXL/SDXL
trên Kaggle, chưa có số đo hai T4. Không xem notebook chuẩn bị là kết quả thực nghiệm.

Thứ tự làm tiếp:

1. Chạy integration2 trên Kaggle, kiểm tra ảnh lỗi, hình dạng xe và mức VRAM thực tế.
2. Chỉnh tham số trên ảnh train; dùng val để chọn cấu hình, giữ test theo scene của TV3.
3. Chạy cấu hình đã chọn trên demo40, giao cho Lead 1/TV5 so sánh với baseline local
   bằng cùng checkpoint pre-labeler và GT đã thống nhất.
4. Sau khi bản A được nghiệm thu mới chọn một hướng nâng cao. Nếu fine-tune phong cách
   BDD100K, chuẩn bị ảnh train tham chiếu riêng, tránh trùng dữ liệu đánh giá; chưa
   fine-tune trong các notebook hiện tại và không mặc định phải fine-tune mới hoàn thành Tuần 1.
