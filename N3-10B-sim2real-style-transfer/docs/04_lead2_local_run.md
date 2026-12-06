# Lead 2 — Chạy ControlNet trên máy local

Máy đã kiểm tra ngày 06/12/2026: Windows, NVIDIA GeForce RTX 4050 Laptop GPU,
6 GB VRAM; Python 3.11 trong `.venv`, PyTorch nhận CUDA.

Chạy từ thư mục `N3-10B-sim2real-style-transfer`. Dùng Python trong `.venv`
vì lệnh `python` ngoài môi trường hiện trỏ tới Windows App Execution Alias.

## Kết quả thử local ngày 06/12/2026

Đã chạy thành công `rgb_00000.jpg`, đầu ra tại
`outputs/local_controlnet/rgb_00000.jpg`; metadata tại
`outputs/local_controlnet/run_metadata.json`.

- Kích thước nguồn và đầu ra: 1242 × 375.
- Seed 42, strength 0.40, ControlNet scale 0.85, cấu hình 20 inference steps
  (img2img thực hiện 8 denoising steps ở strength này), blending tắt.
- Thời gian xử lý và lưu ảnh: 9,522 giây; chưa tính tải/nạp model.
- Peak VRAM PyTorch cấp phát: 2.814 MiB trên tổng 6.140,5 MiB.
- PyTorch `2.15.0+cu132`, Diffusers `0.39.0`, Transformers `4.57.6`,
  Accelerate `1.16.0`, Pillow `12.3.0`.

Đây là một lượt kiểm tra chạy được, chưa phải benchmark batch hay kết quả mAP.
Đã xem ảnh đầu ra; cần tiếp tục kiểm tra thay đổi chi tiết vật thể bằng GT.

## Chạy thử một ảnh

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet --sim-dir data/raw/lead2_local/Scene01/clone/Camera_0 --out-dir outputs/local_controlnet --low-vram --max-images 1 --seed 42
```

Hai ảnh `rgb_00000.jpg`, `rgb_00001.jpg` được lấy từ Drive của nhóm, nhánh
`Scene01/clone/frames/rgb/Camera_0`. Nguồn và ID file được ghi tại
`data/raw/lead2_local/Scene01/clone/source_manifest.json` (không commit dữ liệu).
Đây là ảnh kiểm tra local ban đầu. Gói TV3 bàn giao đã được tải riêng về
`data/raw/TV3_delivery/`.

## Chạy hai ảnh tích hợp TV3

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet --sim-dir data/raw/TV3_delivery/data/processed/integration2/images --out-dir outputs/local_tv3_integration2 --low-vram --seed 42
```

Ảnh đã sinh và metadata nằm ngay tại `outputs/local_tv3_integration2/`.
Các lượt chạy local lưu kết quả trong `outputs/`, ngoài thư mục dữ liệu đầu vào.

`--low-vram` dùng model CPU offload; CUDA dùng trọng số SD1.5 FP16.
Lần đầu cần Internet để tải model, các lượt sau dùng cache Hugging Face.
Thời gian tải và nạp model không nằm trong thời gian xử lý từng ảnh.
Nếu bộ tải Xet bị treo hoặc gặp timeout như lượt thử đầu, trong cùng phiên
PowerShell đặt các biến sau trước khi chạy lại:

```powershell
$env:HF_HUB_DISABLE_XET='1'
$env:HF_HUB_DOWNLOAD_TIMEOUT='60'
```

Đầu ra giữ tên file và kích thước ảnh nguồn. File `run_metadata.json` trong
thư mục đầu ra lưu seed (đặt lại cho từng ảnh), prompt, model, cấu hình,
thời gian và peak VRAM được PyTorch cấp phát. Peak này không bao gồm toàn bộ
bộ nhớ driver hoặc ứng dụng khác. Cùng seed không đảm bảo kết quả giống từng
pixel khi đổi phần cứng hoặc thư viện.

## Chạy batch và bảo vệ vật thể nhỏ

Bộ demo40 của TV3 dùng lệnh sau; đầu ra nằm ngoài `data/`:

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet --sim-dir data/raw/TV3_delivery/data/processed/demo40/images --out-dir outputs/local_tv3_demo40 --low-vram --seed 42
```

Đây là baseline pretrained SD1.5 local. Notebook Kaggle dùng SDXL riêng;
không fine-tune hoặc thay nhãn trong bước sinh ảnh.

Bỏ `--max-images 1` để chạy tất cả ảnh trực tiếp trong thư mục đầu vào.
Baseline A mặc định không dùng blending và không cần GT.

Khi đã chuyển sang phần nâng cao, thêm cả hai tham số sau để bảo vệ vật thể nhỏ:

```powershell
--protect-small --coco-gt data/processed/vkitti2_subset_bdd10.json
```

Lưu bản nâng cao vào thư mục đầu ra riêng để giữ kết quả baseline A.
Chưa có GT và đánh giá trước/sau thì ảnh sinh ra chỉ xác nhận pipeline chạy được,
chưa chứng minh cải thiện chất lượng pre-label.

## Thử Realistic Vision riêng trên local

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.diffusion_controlnet --sim-dir data/raw/TV3_delivery/data/processed/integration2/images --out-dir outputs/local_realistic_vision_integration2 --sd-model-id SG161222/Realistic_Vision_V5.1_noVAE --sd-variant none --vae-model-id stabilityai/sd-vae-ft-mse --low-vram --seed 42
```

Checkpoint này không có variant Diffusers tên `fp16`, nên đặt `--sd-variant none`;
runner vẫn chuyển trọng số sang FP16 khi chạy CUDA. Dùng VAE riêng theo khuyến nghị
của [tác giả Realistic Vision](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE).
Đây là thử nghiệm checkpoint + VAE khác, không phải fine-tune trên dữ liệu nhóm.
Lượt thử giữ prompt, seed 42, strength 0.40, ControlNet scale 0.85 và 20 steps như baseline.
`run_metadata.json` lưu model/VAE và revision được chỉ định nếu có; dùng
`--sd-revision` và `--vae-revision` để khóa bản tải khi chạy lại.

SD1.5 vẫn là model mặc định; notebook Kaggle SDXL độc lập với thử nghiệm này.
