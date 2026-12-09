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

Đội hiện không có vướng mắc và chưa có câu hỏi cần trao đổi với mentor tại thời điểm giữa tuần. [Nhật ký tuần 03](nhat-ky-tuan/tuan-03.md) ghi chi tiết phân công và tiến độ từng job.

## Báo cáo tiến độ cuối tuần 03 · 28–29/11/2026

### Kết quả rà soát cuối tuần

Theo đợt rà soát và cập nhật của đội ngày **28–29/11/2026**, đội đã gán nhãn ước tính **165–170/200 frame (82,5%–85,0%)**, còn **30–35 frame** đang hoàn thiện nốt trước hạn nghiệm thu (**23:59 ngày 29/11/2026**). Toàn bộ 5 job đều đã được kiểm tra tiến độ và chất lượng: **2/5 job (80 frame)** đã đạt yêu cầu và chuyển sang trạng thái **`acceptance`** trên CVAT; **3/5 job** đã có nhận xét cụ thể và đang hoàn thiện/khắc phục lỗi. Đội không phát triển tool riêng trong tuần 03.

| Job | Annotator | Đã gán | Còn lại | Trạng thái CVAT / Review | Tóm tắt nhận xét & xử lý |
|---|---|---:|---:|---|---|
| [#2592](https://cvat.edufun.ai/tasks/620/jobs/2592) | Nguyễn Cao Ngọc Đức | 25–30/40 | 10–15 | Đang hoàn thiện & sửa | Bổ sung vật thể thiếu; chỉnh quỹ đạo track và tránh lệch cuboid |
| [#2593](https://cvat.edufun.ai/tasks/620/jobs/2593) | Phạm Thị Lương | 20/40 | 20 | Đang làm & sửa | Đã xong một nửa; chỉnh lại hướng, gán lại `Barrier` và rà vật thể sót |
| [#2594](https://cvat.edufun.ai/tasks/620/jobs/2594) | Đặng Anh Tuyền | 40/40 | 0 | Đã `acceptance` | Hoàn thiện tốt |
| [#2595](https://cvat.edufun.ai/tasks/620/jobs/2595) | Phạm Anh Tuấn | 40/40 | 0 | Đang sửa sau review | Đã gán xong; đang lọc cuboid thừa, rà thuộc tính và sửa cuboid lệch/đè nhau |
| [#2596](https://cvat.edufun.ai/tasks/620/jobs/2596) | Nguyễn Chí Tài | 40/40 | 0 | Đã `acceptance` | Hoàn thiện tốt |
| **Tổng** | **5 thành viên** | **165–170/200** | **30–35** | **2/5 job `acceptance`** | **80/200 frame đã `acceptance`; 3 job đang hoàn tất & sửa lỗi** |

### Vướng mắc & Kế hoạch tuần 04

- **Câu hỏi cần trao đổi mentor ([P-002](problem-backlog.md#p-002)):** Đối với rào chắn (`Barrier`), cuboid có phương vuông góc với đường rào nhưng cần xác nhận chiều hướng chuẩn là **hướng ra lòng đường** hay **hướng vào phía trong** (một số trường hợp thực tế chưa rõ hướng).
- **Kế hoạch dự kiến tại cuối tuần 03:** Dành 5 ngày đầu tuần hoàn thành gán nhãn và 2 ngày cuối tuần review, sửa lỗi. Theo cập nhật giữa tuần 04 bên dưới, nhóm chuyển trọng tâm sang tìm hiểu đề tài Sim2Real và bàn giao kế hoạch triển khai.
- Chi tiết xem tại [Nhật ký tuần 03](nhat-ky-tuan/tuan-03.md#báo-cáo-tiến-độ-cuối-tuần-03--2829112026) và [Problem backlog](problem-backlog.md#p-002).

## Báo cáo tiến độ giữa tuần 04 · 30/11–06/12/2026

Theo cập nhật ngày **04/12/2026**, nhóm tập trung **tìm hiểu đề tài Sim2Real Style Transfer & Pre-label Quality Evaluation** và **bàn giao kế hoạch triển khai cho từng thành viên**.

- **Tìm hiểu đề tài:** Nghiên cứu bài toán chuyển phong cách ảnh mô phỏng sang ảnh thực, dữ liệu Virtual KITTI 2 / SHIFT và BDD100K, các hướng FDA, CycleGAN/CUT, ControlNet + Diffusion img2img và cách đánh giá chất lượng pre-label trước/sau.
- **Chuẩn bị kế hoạch:** Xây dựng kế hoạch 3 tuần, chia các phần việc dữ liệu, chuyển phong cách, FDA và tích hợp, pre-label và đánh giá, demo và kiểm định.
- **Bàn giao cho 5 thành viên:** Nguyễn Chí Tài, Đặng Anh Tuyền, Phạm Thị Lương, Nguyễn Cao Ngọc Đức và Phạm Anh Tuấn nhận tài liệu, tìm hiểu yêu cầu đầu ra và chuẩn bị phần việc được giao.

Tiến độ giữa tuần ở giai đoạn nghiên cứu và chuẩn bị triển khai. Phần còn lại của tuần tập trung làm rõ từng đầu việc, thống nhất dữ liệu, mô hình và môi trường chạy.

Chi tiết tại [Nhật ký tuần 04](nhat-ky-tuan/tuan-04.md) và [kế hoạch triển khai Sim2Real](N3-10B-sim2real-style-transfer/docs/02_week1_team_plan.md).

## Cập nhật Tích hợp MVP & Phân công Tuần 2 Đề tài Sim2Real · 08–09/12/2026

Tính đến ngày **09/12/2026**, toàn bộ 5 nhánh thành viên đã được tích hợp lên `main` cho đợt bàn giao MVP (`demo-v1`) và sẵn sàng hạ tầng code cho giai đoạn hoàn thiện Tuần 2 (`10/12 – 14/12/2026`):

- **Kết quả tích hợp Tuần 1 (MVP `demo40`):**
  - Chuẩn hóa pipeline đánh giá **2D BBox 10 lớp `BDD100K`**, khóa mã băm SHA-256 của checkpoint `yolov8m.pt`.
  - Hoàn thành đối sánh 2 nhánh Style Transfer trên bộ 40 ảnh `VKITTI2` (`24 train / 8 val / 8 test`) + 40 ảnh tham chiếu `BDD100K`: **`FDA (beta=0.01)`** đạt `ΔmAP@[50:95] = +0.28%`, `ΔmAP@50 = +1.20%`, giảm `Clean-FID` `-19.54` điểm (`beta=0.005`); **`SD1.5 + ControlNet Canny (s=0.40)`** giữ tốt nhóm vật thể lớn `AP_large` nhưng làm rõ hiện tượng *Realism–Faithfulness Trade-off* trên 242 vật thể nhỏ.
  - Hoàn thành Dashboard offline (`streamlit run app/demo.py`), lưới đối chiếu 3 cột `TP/FP/FN`, xuất gói Pre-label `COCO 1.0` nạp lên Project CVAT `TrafficDet-sim2real`.
- **Sẵn sàng kỹ thuật cho Tuần 2 (`10/12 – 14/12/2026`):** Đã vá xong toàn bộ cầu nối dữ liệu & mô hình trên `main` (`condition_matching.py` tìm/ghép cặp điều kiện Sim–Real & gộp `VKITTI2 + SHIFT`, `fda.py --pairs-manifest`, `diffusion_controlnet.py --raw-sim-dir` cho chuỗi Hybrid `FDA → ControlNet + --protect-small`, `measure_fid.py --extra-method`, và `sim2real_downstream.py` cho huấn luyện đối chứng Detector Luồng 2 trên `BDD100K val` thật).
- Kế hoạch phân việc chi tiết và lệnh chạy cho 5 thành viên xem tại **[Kế hoạch Tuần 2 & Sprint Hoàn thiện Đề tài](N3-10B-sim2real-style-transfer/docs/09_week2_mvp_and_completion_plan.md)**.

## Cách ghi nhận và cập nhật

Gặp trường hợp guideline chưa rõ thì ghi `P-NNN`, kèm job/frame nếu có; khi thống nhất cách xử lý thì ghi `QĐ-NNN` và liên kết hai mục. Quyết định đã ban hành được giữ nguyên nội dung; nếu đổi cách xử lý thì tạo quyết định mới thay thế. Các mục chưa có frame minh họa cụ thể (`P-001`, `P-002`) được ghi đúng theo thông tin đội cung cấp; không dùng link hoặc số liệu giả để thay thế.

Repo gốc: https://github.com/AI20K-Build-Phase-Cohort-5/A-017
