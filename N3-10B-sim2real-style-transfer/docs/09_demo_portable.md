# Chạy demo trên máy khác

Code và ảnh demo (555 file, ~257 MiB, repo private) nằm trong Git: `git pull` là có đủ ảnh.
Model không đưa vào Git, tải bằng script. Không chép `.venv` giữa hai máy.

## 1. Cài môi trường xem demo (không cần GPU)

Từ thư mục `N3-10B-sim2real-style-transfer`, dùng Python 3.11:

```text
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Linux:

```bash
.venv/bin/python -m pip install -r requirements-demo.txt
```

Các lệnh `python` bên dưới cần dùng Python trong `.venv` vừa tạo (kích hoạt môi
trường hoặc thay `python` bằng đường dẫn trên). `requirements-demo.txt` là bộ cài
nhẹ riêng; không cần cài toàn bộ `requirements.txt` cho luồng này.

## 2. Ảnh TEST/VAL/W2

Ảnh demo đã có trong Git (thư mục `outputs/demo_uploads/{test8,val8}_harmonized`,
`data/stylized/w2_balanced_klein_harmonized*`, `outputs/klein_*_pilot`, ...). Danh sách đầy đủ:
`python tools/demo_setup.py list`. Sau `git pull`:

```text
python tools/demo_setup.py doctor
python tools/run_demo.py
```

Gói zip vẫn dùng được khi không có Git (`export` / `import --archive ... --sha256 ...`); zip và Git
chứa cùng một danh sách file. Các thư mục này nằm trong `.gitignore`: khi thêm ảnh demo mới, chạy
`python tools/demo_setup.py list --materialize` rồi `git add -f` đúng các đường dẫn được in ra.

Mở `http://localhost:8501/?view=structure`. Trang Sim2Real Studio có bộ Klein Harmonized
8 ảnh TEST + 8 ảnh VAL (7 phiên bản mỗi ảnh, mặc định bản ★ màu Klein), mục W2 TEST 52 ảnh
(Sim / Klein thô / Klein dashcam / Klein ★ + bảng Luồng 1 và gate 6 phương pháp), thanh so
sánh, phóng to và tải kết quả; chi tiết ở [18_lead2_klein_harmonized_handoff.md](18_lead2_klein_harmonized_handoff.md). Bản TEST chưa có ghép nền. Các bảng thí nghiệm cũ
ngoài Klein/giữ cấu trúc không nằm trong gói này, có thể báo thiếu dữ liệu.

Không sửa protocol để thay đường dẫn máy cũ: bộ đọc tự tìm ảnh nguồn trong
`outputs/demo_assets/sources/`, rồi kiểm tra SHA-256. Metadata, lock và kết quả
gốc giữ nguyên byte. Import từ chối ZIP sai hash, đường dẫn vượt thư mục, file
không khai báo hoặc ghi đè dữ liệu local khác nội dung.

## 3. Bật xử lý ảnh mới

Chỉ xem ảnh đã sinh thì không cần model. Để upload và chạy suy luận, cài PyTorch
trước, chọn bản Windows/Linux và CUDA phù hợp GPU/driver theo
[hướng dẫn PyTorch](https://pytorch.org/get-started/locally/), sau đó:

```text
python -m pip install -r requirements-klein.txt
python tools/demo_setup.py models --which all
python tools/demo_setup.py doctor --inference
python tools/run_demo.py
```

Script dùng `hf_hub_download` với commit cố định, tải đúng 15 file trong
`configs/demo_models.json` và kiểm tra kích thước/SHA-256, không dùng `main` trôi.
Các bản hiện dùng:

| Chức năng | Model | Revision |
|---|---|---|
| Sinh ảnh AI | `hlhc/FLUX.2-klein-4B-bnb-4bit` | `199c1411ab9dc4111e9fe7e8e3dc3fc4e63c2648` |
| Mask để chỉnh màu / bảo vệ | `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` | `21b3847fae21ddee674abd31129307b6a1235bd9` |

Upload có thêm **Klein + bảo vệ**: dùng prompt ảnh dashcam trung tính, rồi chạy
SegFormer trên ảnh nguồn và ảnh sinh. Chỉ pha tối đa 55% ảnh AI vào phần trong
vùng cây/trời đồng thuận; đường và vùng vật thể bị chặn dùng ảnh gốc. Đây là
composition sau sinh, không phải ràng buộc cứng trong Klein. Có thể xem ảnh AI
trước bảo vệ, kết quả sau bảo vệ và mask trong demo; không cần chạy diffusion
lần thứ hai. Chế độ này cần cả hai model (`models --which all`), không cần
gói tham chiếu màu hay nhãn GT cho ảnh upload. Kiểm tra model SegFormer trước
khi nạp Klein để không tốn lượt sinh nếu thiếu checker.

Klein upload thường cũng dùng prompt trung tính mới. Kết quả TEST/VAL đã lưu
trước đó giữ nguyên prompt/protocol cũ; chưa chạy TEST với cấu hình mới.
Thử phát triển trên 2 ảnh VAL cho kết quả đếm xe của prompt mới là 9 TP / 0 FP /
1 FN, còn sau bảo vệ là 8 TP / 0 FP / 2 FN (YOLOv8m, conf 0.4, IoU 0.5).
Giữ nhiều pixel nguồn không bảo đảm detector tốt hơn; xe và đường còn vẻ CGI.
Đây không phải kết luận tổng quát hoặc điểm đánh giá mọi vật thể.

Model Klein khoảng 4.5 GiB trên đĩa, cần GPU NVIDIA/CUDA. Máy hiện tại đã chạy
được với RTX 4050 6 GiB và RAM 16 GiB; quá trình nạp có thể dùng nhiều RAM/swap.
Đây là cấu hình đã thử, không phải cam kết tương thích mọi GPU 6 GiB. SegFormer
chỉnh màu chạy CPU; riêng màu dùng `models --which colour` nhưng vẫn cần PyTorch,
Transformers, OpenCV và gói ảnh tham chiếu. Klein có thể thêm/xóa/đổi vật thể.

Môi trường suy luận đã thử tại máy nguồn: Python 3.11,
Torch `2.15.0+cu132`, Diffusers `0.39.0`, Transformers `4.57.6`,
Accelerate `1.16.0`, bitsandbytes `0.50.2`. Không tự chọn CUDA cho máy mới;
`doctor --inference` kiểm tra việc nạp thư viện, model và CUDA, nhưng không thay
thế một lần chạy ảnh thật trên GPU mới. Linux có đường dẫn và launcher tương ứng,
chưa được kiểm chứng bằng suy luận trên một máy Linux trong phiên này.

Nếu tách môi trường Streamlit và GPU, đặt `SIM2REAL_PYTHON` trỏ đến Python của
môi trường GPU trước khi khởi động demo. Nếu không đặt, demo tìm
`.venv/Scripts/python.exe` (Windows), `.venv/bin/python` (Linux), rồi Python đang chạy.

## Xuất lại gói trên máy nguồn

```text
python tools/demo_setup.py export --archive outputs/archives/demo_assets_new.zip
python tools/demo_setup.py models --verify-only
```

Export không ghi đè ZIP cũ. Không đóng gói model, lịch sử upload, `.venv`, cache
hay script thí nghiệm. Gói ảnh là bằng chứng demo đã chạy, không phải benchmark
độc lập mới. Nếu chia sẻ dữ liệu ra ngoài nhóm, kiểm tra điều kiện sử dụng bộ dữ
liệu và model tương ứng. Tài liệu API tải model:
[Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/guides/download).
