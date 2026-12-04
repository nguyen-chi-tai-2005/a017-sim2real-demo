# Nhật ký tuần 04 · 30/11–06/12/2026

**Đội:** AI Phượng Hoàng · **Mã repo:** A-017

**Báo cáo:** Tiến độ giữa tuần · **Ngày cập nhật:** 04/12/2026

**Nhóm trưởng:** Nguyễn Chí Tài (@nguyen-chi-tai-2005)

## Báo cáo tiến độ giữa tuần 04

Trong tuần 04, nhóm tập trung tìm hiểu đề tài **Sim2Real Style Transfer & Pre-label Quality Evaluation** và bàn giao kế hoạch triển khai cho từng thành viên.

Nhóm tìm hiểu bài toán thu hẹp khoảng cách giữa ảnh mô phỏng và ảnh thực bằng chuyển phong cách ảnh (style transfer), từ đó đánh giá chất lượng nhãn tự động trước và sau khi chuyển đổi. Các nội dung tìm hiểu gồm dữ liệu **Virtual KITTI 2 / SHIFT**, dữ liệu ảnh thực **BDD100K**, các phương pháp **FDA, CycleGAN/CUT, ControlNet + Diffusion img2img** và cách đánh giá pre-label theo chuẩn **2D BBox, 10 lớp BDD100K**.

Nhóm đã chuẩn bị và bàn giao [kế hoạch triển khai 3 tuần](../N3-10B-sim2real-style-transfer/docs/02_week1_team_plan.md), trong đó xác định các đầu việc, thứ tự thực hiện và sản phẩm cần bàn giao. Hướng triển khai là hoàn thiện phần bắt buộc trước, sau đó cân nhắc một hướng cải tiến phù hợp với thời gian và nguồn lực.

## Nội dung đã thực hiện

| Nội dung | Kết quả giữa tuần |
|---|---|
| Tìm hiểu yêu cầu đề tài | Xác định mục tiêu chuyển ảnh mô phỏng sang phong cách ảnh thực và so sánh chất lượng pre-label trước/sau |
| Tìm hiểu dữ liệu | Nghiên cứu các nguồn Virtual KITTI 2, SHIFT và BDD100K; yêu cầu chuẩn hóa nhãn về cùng hệ lớp |
| Tìm hiểu phương pháp | Tổng hợp hướng FDA, CycleGAN/CUT và ControlNet + Diffusion img2img trong tài liệu nghiên cứu |
| Xây dựng kế hoạch | Chuẩn bị kế hoạch 3 tuần, chia công việc thành các phần dữ liệu, chuyển phong cách, pre-label, đánh giá và demo |
| Bàn giao kế hoạch | Bàn giao tài liệu và kế hoạch công việc cho 5 thành viên để nghiên cứu, chuẩn bị triển khai |

## Bàn giao kế hoạch cho thành viên

Kế hoạch được bàn giao cho **Nguyễn Chí Tài, Đặng Anh Tuyền, Phạm Thị Lương, Nguyễn Cao Ngọc Đức và Phạm Anh Tuấn**. Mỗi thành viên đọc tài liệu tổng quan, nắm yêu cầu đầu ra và tìm hiểu phần việc được giao theo kế hoạch chung.

Các phần việc trong kế hoạch gồm:

| Phần việc | Nội dung cần tìm hiểu và chuẩn bị | Sản phẩm dự kiến khi triển khai |
|---|---|---|
| Dữ liệu và nhãn | Nguồn dữ liệu, ánh xạ 10 lớp BDD100K, định dạng COCO 2D BBox và cách chia tập ảnh | Bộ ảnh mẫu, nhãn và danh sách ảnh cố định |
| Chuyển phong cách | Img2img pretrained, ControlNet và yêu cầu môi trường chạy | Ảnh chuyển phong cách cùng cấu hình chạy |
| FDA và tích hợp | Baseline FDA, quy ước tên file, kích thước ảnh và tọa độ BBox | Kết quả baseline và luồng xử lý thống nhất |
| Pre-label và đánh giá | Mô hình sinh nhãn, so sánh trước/sau bằng cùng checkpoint, mAP và retention | Prediction và bảng chỉ số đánh giá |
| Demo và kiểm định | Cách trình bày ảnh gốc, ảnh chuyển phong cách và nhãn; kiểm tra chất lượng trực quan | Bộ ảnh đối chiếu, demo và tài liệu báo cáo |

## Kế hoạch phần còn lại của tuần

- Tiếp tục đọc tài liệu và làm rõ yêu cầu của từng phần việc đã bàn giao.
- Trao đổi trong nhóm để thống nhất dữ liệu sử dụng, mô hình pretrained và môi trường chạy.
- Rà soát các phần việc phụ thuộc nhau, thống nhất định dạng đầu vào/đầu ra và cách phối hợp giữa các thành viên.
- Chuẩn bị ảnh mẫu và điều kiện cần thiết để bắt đầu triển khai theo kế hoạch.

## Tổng kết giữa tuần

Nhóm đã tập trung tìm hiểu đề tài Sim2Real, chuẩn bị tài liệu và bàn giao kế hoạch triển khai cho các thành viên. Tiến độ giữa tuần được ghi nhận ở giai đoạn nghiên cứu và chuẩn bị; kết quả chạy thực nghiệm sẽ được cập nhật khi triển khai.
