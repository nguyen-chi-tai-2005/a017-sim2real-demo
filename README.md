# AI Phượng Hoàng — Báo cáo gán nhãn

Repo A-017 của đội **AI Phượng Hoàng**, ghi nhận công việc gán nhãn trên CVAT.

## Kết quả cuối tuần 01 · 09–15/11/2026

Đội gán nhãn ảnh giao thông trên CVAT. Hạn nộp tuần 01 là **23:59 ngày 15/11/2026, giờ Việt Nam (UTC+7)**.

Theo xác nhận của đại diện đội ngày 15/11/2026, đội đã gán nhãn và review **200/200 ảnh**: 100 ảnh SEG và 100 ảnh BBox/Polygon/Polyline, chia thành 10 job. Không có ảnh bị trả lại hoặc cần sửa được báo cáo; không có công việc gán nhãn đang bị chặn. Đội không viết tool hỗ trợ.

Kết quả trên do đội cung cấp, chưa đối chiếu trực tiếp tài khoản CVAT hoặc file export. Hai lead kiểm tra chéo các job do người còn lại gán nhãn; bảng reviewer và lưu ý về vai trò lead được ghi tại [nhật ký tuần 01](nhat-ky-tuan/tuan-01.md#to-chuc-kiem-tra-cheo). Chưa có xác nhận riêng về Stage `acceptance` và State `completed` của từng job; vì vậy báo cáo không khẳng định đã nghiệm thu trên hệ thống.

### Thành viên

| Thành viên | GitHub | Vai trò được đội cung cấp |
|---|---|---|
| Nguyễn Chí Tài | @nguyen-chi-tai-2005 | Nhóm trưởng; gán nhãn cả hai task |
| Đặng Anh Tuyền | @tuyenda2011 | Thành viên; gán nhãn cả hai task |
| Phạm Thị Lương | @luw369 | Lead SEG; review SEG và job BBox #127 của Đức; gán nhãn cả hai task |
| Nguyễn Cao Ngọc Đức | @ducnguyen-ai | Lead BBox; review BBox và job SEG #830 của Lương; gán nhãn cả hai task |
| Phạm Anh Tuấn | @AnhTuan2003ml | Thành viên; gán nhãn cả hai task |

### Phạm vi bài làm

- **SEG:** [W1-SEG-G2-T1 — Task 196](https://cvat.edufun.ai/tasks/196), 100 ảnh, 5 job; mỗi thành viên 20 ảnh.
- **BBox:** [W1-BBOX-G2-T1 — Task 56](https://cvat.edufun.ai/tasks/56), 100 ảnh, 5 job; mỗi thành viên 20 ảnh. Theo guideline, bài này gồm Bounding Box cho object, Polygon cho drivable area và Polyline cho lane marking.
- Mỗi người được giao tổng cộng 40 ảnh thuộc hai task. Mục tiêu là hoàn thành gán nhãn đúng taxonomy, hình học và quy trình được BTC hướng dẫn.

### Nội dung báo cáo

- [Nhật ký tuần 01](nhat-ky-tuan/tuan-01.md): phân công 10 job, kết quả hoàn thành, tổ chức kiểm tra chéo và thông tin cần đối chiếu.
- [Problem backlog](problem-backlog.md): vấn đề vạch kẻ đường chồng nhau trong bài BBox.
- [Sổ quyết định](so-quyet-dinh.md): phương án đội thống nhất với mentor ngày 12/11/2026.
- [Hướng dẫn áp dụng](tai-lieu/huong-dan-ap-dung.md): taxonomy, tiêu chí kiểm tra và nguồn guideline.
- [Source tool](source-tool/README.md): xác nhận không phát triển công cụ trong tuần này.
- [Mẫu nhật ký tuần sau](nhat-ky-tuan/_mau-tuan.md).

## Báo cáo tiến độ giữa tuần 02 · 16–22/11/2026

### Kết quả giữa tuần

Đội đã gán nhãn **190/300 ảnh** và ghi nhận **72 ảnh đã review**. Trong **110 ảnh** còn cần gán nhãn, có 102 ảnh HumanFace và 8 ảnh HumanPose.

| Task | Đã gán nhãn | Chưa gán nhãn | Đã review |
|---|---:|---:|---:|
| HumanPose | 142/150 | 8 | 45 |
| HumanFace | 48/150 | 102 | 27 |

### Thành viên

| Thành viên | GitHub | Vai trò được đội cung cấp |
|---|---|---|
| Nguyễn Chí Tài | @nguyen-chi-tai-2005 | Nhóm trưởng, Annotator |
| Đặng Anh Tuyền | @tuyenda2011 | Lead HumanPose, review HumanPose, Annotator |
| Phạm Thị Lương | @luw369 | Annotator |
| Nguyễn Cao Ngọc Đức | @ducnguyen-ai | Annotator |
| Phạm Anh Tuấn | @AnhTuan2003ml | Lead HumanFace, review HumanFace, Annotator |

### Phạm vi bài làm

- **HumanPose** — 150 ảnh, 5 job. [W2-POSE-G2-T1 — Task 371](https://cvat.edufun.ai/tasks/371)
- **HumanFace** — 150 ảnh, 5 job. [W2-FACE-G2-T1 — Task 442](https://cvat.edufun.ai/tasks/442)
- Mỗi thành viên được giao 30 ảnh ở mỗi task, tổng cộng 60 ảnh.

### Nội dung báo cáo

[Nhật ký tuần 02](nhat-ky-tuan/tuan-02.md) ghi phân công, số ảnh đã gán nhãn và số ảnh đã review của từng job.

## Báo cáo tiến độ cuối tuần 02 · 22/11/2026

### Kết quả cuối tuần

Theo cập nhật của đội ngày **22/11/2026**, toàn bộ **10/10 job** đã hoàn thành. Đội đã gán nhãn và review **300/300 ảnh (100%)** thuộc hai task HumanPose và HumanFace.

| Task | Job hoàn thành | Đã gán nhãn | Chưa gán nhãn | Đã review |
|---|---:|---:|---:|---:|
| HumanPose | 5/5 | 150/150 | 0 | 150/150 |
| HumanFace | 5/5 | 150/150 | 0 | 150/150 |
| **Tổng** | **10/10** | **300/300** | **0** | **300/300** |

### Nội dung báo cáo

[Nhật ký tuần 02](nhat-ky-tuan/tuan-02.md#báo-cáo-tiến-độ-cuối-tuần-02--22112026) ghi kết quả cuối tuần của từng job và số liệu giữa tuần để đối chiếu.

## Báo cáo tiến độ giữa tuần 03 · 23–29/11/2026

Theo cập nhật của đội ngày **26/11/2026**, đội đã gán nhãn **37/200 frame (18,5%)**, còn **163 frame** đang làm và **0 frame đã review**.

| Task | Số job | Đã gán nhãn | Đang làm / còn lại | Đã review |
|---|---:|---:|---:|---:|
| [CUBOID3D — Task 620](https://cvat.edufun.ai/tasks/620) | 5 | 37/200 frame | 163 frame | 0/200 frame |

**Lead:** Nguyễn Chí Tài. **Người nộp báo cáo:** Đặng Anh Tuyền. Mỗi thành viên được giao 40 frame gồm 2 đoạn 20 frame liền mạch, gán nhãn cuboid theo track ID. Hạn nghiệm thu: **23:59 ngày 29/11/2026, giờ Việt Nam (UTC+7)**.

Đội hiện không có vướng mắc và chưa có câu hỏi cần trao đổi với mentor. [Nhật ký tuần 03](nhat-ky-tuan/tuan-03.md) ghi chi tiết phân công, tiến độ từng job và kế hoạch đề xuất cho phần còn lại của tuần.

## Cách ghi nhận và cập nhật

Gặp trường hợp guideline chưa rõ thì ghi `P-NNN`, kèm job/frame nếu có; khi thống nhất cách xử lý thì ghi `QĐ-NNN` và liên kết hai mục. Quyết định đã ban hành được giữ nguyên nội dung; nếu đổi cách xử lý thì tạo quyết định mới thay thế. Tuần này chưa có frame minh họa cho P-001; không dùng link hoặc số liệu giả để thay thế.

Repo gốc: https://github.com/AI20K-Build-Phase-Cohort-5/A-017
