# Báo cáo tiến độ Tuần 1 · Nhóm A-017 · Sim2Real

Cập nhật ngày 07/12/2026. Phạm vi báo cáo là phần bắt buộc Tuần 1 theo kế hoạch Sim2Real. Tiến độ của từng vai trò dựa trên cập nhật của nhóm và bằng chứng chạy đã kiểm tra. Chưa xác nhận bộ bàn giao tích hợp đủ dữ liệu, GT, ảnh stylized, dự đoán và kết quả kiểm định.

## Tiến độ từng thành viên và phụ thuộc

| Vai trò | Đã có | Còn thiếu | Đang đợi |
| --- | --- | --- | --- |
| TV3 · Dữ liệu và nhãn | Nhóm báo có VKITTI2 và BDD100K thô trên Drive. Có `vkitti2_converter.py` và `prepare_datasets.py`. | Gói tích hợp 2 ảnh, gói demo 20–50 ảnh kèm COCO JSON, manifest ID cố định tách theo scene và thống kê instance theo lớp. Cần thống kê trên gói thực để xác nhận độ phủ lớp. | Không có phụ thuộc đầu vào đã nêu. Lead 1, Lead 2, TV4 và TV5 cùng cần gói của TV3. |
| Lead 2 · Style transfer img2img | Có `diffusion_controlnet.py`. Có thể kiểm tra môi trường GPU và đo thời gian một ảnh trước. | Chốt GPU, VRAM và thời gian/ảnh. Sinh ảnh batch và ghi seed, prompt, thời gian. Trong bản code đã kiểm tra, `protect_small` mặc định bật. Cần tách baseline Mức A và lượt bật bảo vệ vật thể nhỏ để có đối chứng Mức B. | Chờ gói TV3 để chạy batch đồng bộ. |
| TV4 · FDA và tích hợp | Đã chạy pilot cục bộ 50 ảnh Sim ở mỗi beta 0.005, 0.01, 0.03. Cả 150 ảnh thành công, giữ tên và kích thước 1242×375, có lưới 5 cột và danh sách QA. CycleGAN đã qua smoke test trên fixture. | Chạy lại baseline trên gói chuẩn, đối chiếu bbox với GT, bàn giao ảnh và nối luồng với Lead 1. FID pilot chỉ dùng để ưu tiên beta 0.005 cho lượt kiểm định tiếp theo. | Chờ gói Sim và COCO GT từ TV3, cùng tập Real tham chiếu được nhóm chốt. |
| Lead 1 · Pre-label và đánh giá | Có thể hoàn thiện runner pre-label và chốt checkpoint, phiên bản cùng ngưỡng suy luận độc lập. | Chạy cùng pre-labeler trước/sau style transfer, xuất `pred_before.json`, `pred_after.json` và bảng mAP/Recall/Retention. | Chờ ảnh + GT của TV3 và ảnh stylized từ Lead 2/TV4. |
| TV5 · Demo và kiểm định CVAT | Có `visualize_comparison.py` và `cvat_labels.json`. Có thể chuẩn bị khung viewer và quy ước màu TP/FP/FN trước. | Kiểm tra demo trên kết quả thật, xuất lưới đối chiếu, thiết lập project/job CVAT để kiểm định và ghi nhận kết quả review. | Chờ ảnh + GT của TV3, ảnh stylized của Lead 2/TV4 và dự đoán từ Lead 1. |

## Luồng bàn giao

1. TV3 bàn giao trước 2 ảnh và COCO GT để cả nhóm kiểm tra tên file, ID, kích thước và tọa độ bbox. Sau đó mở rộng lên 20–50 ảnh với cùng quy ước và manifest theo scene.
2. Lead 2 và TV4 sinh ảnh stylized theo cùng danh sách Sim, giữ nguyên tên và hệ tọa độ. Lead 1 dùng cùng checkpoint và cùng cấu hình trên ảnh gốc và từng đầu ra.
3. TV5 nhận ảnh gốc, ảnh stylized, GT và hai bộ dự đoán theo phương pháp để mở lưới so sánh và thực hiện kiểm định. Chỉ chốt kết quả review khi có số liệu hoặc link CVAT thực.

## Bằng chứng và điểm chưa xác nhận

- Pilot TV4 đo Clean-FID trên 50 ảnh Sim và 10 ảnh Real giữ riêng theo video. Kết quả lần lượt là 406,28 với ảnh gốc, 393,47 ở beta 0.005, 402,39 ở beta 0.01 và 439,28 ở beta 0.03. Đây là số liệu thăm dò. Chưa có GT chuẩn để kết luận bảo toàn vật thể nhỏ hoặc cải thiện pre-label.
- Chưa có số ảnh được nghiệm thu, tỷ lệ qua review, thống kê instance theo lớp hoặc link CVAT thật được xác nhận cho báo cáo này. Mức B mới có dấu hiệu triển khai kỹ thuật ở khâu bảo vệ vật thể nhỏ, chưa có số đo đối chứng. Chưa xác nhận rubric tính điểm tối đa.
- Runner Windows x64 `team-17-ducnguyen-ai`, nhãn `team-17`, đã đăng ký vào repo A-017. Lúc 12:04 ngày 07/12/2026, runner phiên bản 2.336.0 báo `Listening for Jobs`. Sau khi kết nối, GitHub tự cập nhật lên 2.338.2. Runner quay lại trạng thái `Listening for Jobs` lúc 12:06:40 giờ Việt Nam. Trang Settings chưa được xác minh vì GitHub API trả HTTP 404 với quyền hiện có.


## Cập nhật sau tích hợp TV4

Sau khi cập nhật các nhánh chính thức A-017, đã xác nhận gói demo40, COCO GT và split theo scene của TV3, cùng code bàn giao và cấu hình yolov8m.pt của Lead 1. TV4 đã xuất 120/120 ảnh FDA, đối chiếu tên và kích thước với GT, dựng overlay và chạy lại pre-label cùng evaluator của Lead 1. Kết quả và đường dẫn bàn giao có trong [báo cáo TV4](../N3-10B-sim2real-style-transfer/docs/07_tv4_fda_integration.md). TV5 còn bước duyệt các ảnh gắn cờ. Phần phía trên ghi nhận trạng thái trước khi đồng bộ các nhánh.
