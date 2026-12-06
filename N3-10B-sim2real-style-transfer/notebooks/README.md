# Notebook Lead 2 — Chuẩn bị Tuần 2

- `lead2_kaggle_sdxl_controlnet.ipynb`: SDXL Base + ControlNet Canny.
- `lead2_kaggle_realvisxl_controlnet.ipynb`: RealVisXL V5.0 + xinsir Canny SDXL.

Upload notebook vào Kaggle, bật Internet và GPU T4 ×2, chạy từ đầu trong session mới.
Mặc định dùng hai ảnh `integration2` từ gói TV3; đổi `DATASET = "demo40"` để chạy đủ
40 ảnh sau khi thử tích hợp. Nếu tải model dùng nhiều RAM hoặc gặp OOM, có thể thử một
worker với CPU offload và ghi nhận thay đổi cấu hình trong kết quả.

Đây là notebook pretrained chuẩn bị cho Tuần 2, chưa phải kết quả inference Kaggle
đã xác nhận. Ảnh local Tuần 1 còn chưa chân thật rõ rệt; chưa dùng ảnh BDD100K làm
tham chiếu/fine-tune. Không khẳng định model Kaggle sẽ tốt hơn trước khi có kết quả.

Xem [bàn giao Tuần 1 và kế hoạch Tuần 2](../docs/05_lead2_week1_handoff_week2_plan.md)
để biết kết quả local, giới hạn và quy trình đánh giá.
