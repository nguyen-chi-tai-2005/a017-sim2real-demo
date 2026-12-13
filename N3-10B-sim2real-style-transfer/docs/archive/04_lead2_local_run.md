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

## Điều chỉnh suy luận, không huấn luyện thêm

Runner hỗ trợ `--guidance-scale` (mặc định `7.5`) và
`--control-guidance-end` (mặc định `1.0`). Tham số đầu điều chỉnh độ bám prompt;
tham số sau là tỷ lệ tiến trình khử nhiễu còn áp dụng ControlNet.
Giá trị `0.8` ngừng điều khiển ở phần cuối, không có nghĩa giảm scale xuống `0.8`.
Cả hai được ghi trong `run_metadata.json`. Các mặc định giữ hành vi cũ.

Khi thử cấu hình, dùng ảnh val, giữ seed và đầu vào cố định, lưu mỗi lượt vào
thư mục rỗng riêng. Chỉ dùng ảnh test sau khi chốt cấu hình.
Tăng số bước hoặc đổi checkpoint không tự chứng minh chất lượng tốt hơn;
cần xem ảnh và kiểm tra vật thể trước khi chọn. Không trộn kết quả này với LoRA.

## Pilot SDXL với ảnh thực tham chiếu, không fine-tune

`src/style_transfer/pretrained_sdxl.py` chạy RealVisXL V5.0 + Canny SDXL nhỏ,
đối chiếu tắt/bật IP-Adapter pretrained với cùng ảnh Sim và seed.
Chỉ nhận ảnh `val` có SHA-256 khớp manifest; ảnh tham chiếu phải nằm trong
pool `train`. Không có bước huấn luyện hoặc nạp LoRA của nhóm.

Encoder văn bản và encoder ảnh tham chiếu chạy trước rồi được giải phóng.
Denoiser dùng sequential CPU offload để giảm VRAM, chậm hơn cách giữ toàn bộ
model trên GPU. Ảnh được đổi kích thước cùng tỷ lệ, đệm cạnh, rồi cắt bỏ phần
đệm trước khi trả về kích thước gốc. Chế độ IP-Adapter chỉ bật block gắn với
phong cách; không bảo đảm mọi vật thể được giữ đúng, nên vẫn cần kiểm tra ảnh.

Trọng số local đặt tại `weights/realvisxl_v50`,
`weights/controlnet_canny_sdxl_small`, `weights/ip_adapter_sdxl` và
`weights/sdxl_vae_fp16_fix`. Mỗi thư mục có `download_provenance.json` ghi
revision và SHA-256; không commit trọng số.

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.pretrained_sdxl --input outputs/pretrained_realism_val_pilot/input_val/Scene18_clone_Camera_0_rgb_00239.jpg --reference data/raw/bdd100k_lora_pilot/images/train/019539db-fe9960ba.jpg data/raw/bdd100k_lora_pilot/images/train/01746216-721df8d4.jpg --out-dir outputs/sdxl_reference_pilot/run_01
```

Đầu ra gồm PNG tách thư mục `sdxl_control` / `sdxl_reference` và `protocol.json`
ghi nguồn ảnh, cấu hình, thời gian và VRAM thực đo. Đây là pilot, không phải
kết quả test cuối. API tham khảo: [IP-Adapter](https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter)
và [giảm bộ nhớ](https://huggingface.co/docs/diffusers/optimization/memory).

## Klein 4B: chỉnh sửa Sim thành ảnh chụp bằng model có sẵn

Runner `src/style_transfer/pretrained_klein.py` dùng FLUX.2 Klein 4B,
bản NF4 pretrained (lượng tử hóa 4-bit), với model CPU offload trên GPU 6 GB.
Không huấn luyện, không nạp LoRA của nhóm. Phụ thuộc tùy chọn được khóa ở
`requirements-klein.txt`; môi trường local dùng `uv pip`:

```powershell
uv pip install --python .venv/Scripts/python.exe --no-deps bitsandbytes==0.50.2
.\.venv\Scripts\python.exe -m src.style_transfer.pretrained_klein --input outputs/pretrained_realism_val_pilot/input_val/Scene18_clone_Camera_0_rgb_00239.jpg outputs/pretrained_realism_val_pilot/input_val/Scene18_clone_Camera_0_rgb_00331.jpg --out-dir outputs/klein_realism_pilot/new_run --seed 42 --steps 4
```

Trọng số đặt ở `weights/flux2_klein_4b_nf4`; provenance ghi repo, revision và
SHA-256 từng safetensors. Tokenizer được đọc bằng backend tương thích và kiểm
tra mã token trùng tokenizer.json gốc. Ảnh nguồn được đệm phải/dưới lên bội 32,
không đổi tỷ lệ; sau khi sinh ảnh, cắt phần đệm về đúng kích thước nguồn.
Đầu vào lớn hơn một megapixel bị từ chối để tránh tự động resize trong pipeline.

`protocol.json` lưu prompt đầy đủ, seed, phiên bản thư viện, thời gian và bộ nhớ
thực đo từng ảnh. Mặc định nhận ảnh val có SHA-256 khớp manifest trong pilot này.
Ảnh đẹp hơn không xác nhận nhãn còn đúng: model chỉnh sửa có thể thêm biển báo,
đổi vạch đường hoặc bỏ vật thể. Kiểm tra cả ảnh và các bbox trước khi dùng GT cũ.

Nguồn: [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B),
[bản NF4](https://huggingface.co/hlhc/FLUX.2-klein-4B-bnb-4bit).

### Klein cho ảnh upload trong demo

Mở `http://localhost:8501/?view=structure`, chọn **Tải ảnh của bạn** →
**Klein · ảnh AI** → **Xử lý ảnh**. Demo gọi worker
`src.style_transfer.upload_klein` bằng Python trong `.venv`, dùng checkpoint NF4
đã tải tại `weights/flux2_klein_4b_nf4` (không tải mạng khi xử lý).
Giữ cấu hình 4 bước, seed 42, guidance 1.0 và prompt bảo toàn bố cục.
Ảnh được pad lên bội số 32 rồi crop về kích thước gốc; từ chối ảnh vượt
1 megapixel sau padding, không tự co ảnh. Ảnh upload không cần nằm trong manifest.

Mỗi yêu cầu Klein nạp model trong worker riêng rồi giải phóng khi hoàn tất.
Thời gian trên giao diện tính cả nạp model; chỉ một yêu cầu Klein chạy tại một
thời điểm trong server demo. Lưu ảnh đầu vào, kết quả và metadata/hash trong
`outputs/demo_uploads/<request-id>/` (Git bỏ qua). Có thể chọn lại **Chỉnh màu · nhanh**.
Klein không có depth/semantic thật cho upload, vẫn có thể thêm/xóa/thay đổi vật thể.

### Chạy test sau khi chốt cấu hình

Klein mặc định vẫn nhận ảnh val. Để đánh giá test, thêm `--split test` và
`--locked-protocol outputs/klein_realism_pilot/edit_02/protocol.json`.
Runner đối chiếu prompt, model/revision/hash, số bước, seed và guidance với
protocol val; cấu hình lệch bị từ chối. SHA-256 protocol val được ghi vào
protocol test. Không chỉnh cấu hình dựa trên kết quả test này.

Lượt test cố định nằm trong `outputs/klein_realism_pilot/test_frozen/`:
`test_lock.json` ghi đủ 8 frame Scene20 từ manifest, `run/` chứa ảnh và
protocol, `evaluation.json` ghi đánh giá trước/sau bằng cùng YOLOv8m.
Demo hiển thị TEST và VAL riêng, chỉ mở bộ test sau khi đủ ảnh và có đánh giá.
Điểm detector trên test không thay thế đánh giá độ chân thực, và GT của bộ
này chỉ phủ các lớp thực sự được gán nhãn.

Kết quả lượt đã khóa: đủ 8/8 ảnh, 189 GT boxes sau chuẩn hóa. YOLOv8m
mAP50:95 từ `51.22%` (Sim gốc) xuống `47.42%` (Klein), chênh `-3.80` điểm
phần trăm. Tại conf 0.40 / IoU 0.50, TP/FP/FN là `48/6/141` trước và
`52/13/137` sau. Đây là kết quả detector trên một scene test, không xác nhận
cải thiện chất lượng nhãn hoặc chứng minh độ chân thực; xem JSON và từng ảnh.
