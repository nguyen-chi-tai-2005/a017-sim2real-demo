# Nhật ký tuần 01 · 09–15/11/2026

**Đội:** AI Phượng Hoàng · **Mã repo:** A-017

**Nhóm trưởng:** Nguyễn Chí Tài (@nguyen-chi-tai-2005)

**Lead SEG theo thông tin đội:** Phạm Thị Lương

**Lead BBox theo thông tin đội:** Nguyễn Cao Ngọc Đức (@ducnguyen-ai)

**Hạn nộp:** 23:59 ngày 15/11/2026 (UTC+7)

**Thời điểm cập nhật kết quả:** 15/11/2026

## Mục tiêu và dữ liệu

Gán nhãn 100 ảnh SEG trong [Task 196](https://cvat.edufun.ai/tasks/196) và 100 ảnh BBox/Polygon/Polyline trong [Task 56](https://cvat.edufun.ai/tasks/56), theo [guideline được BTC cung cấp](../tai-lieu/huong-dan-ap-dung.md). Mỗi task chia đều cho 5 thành viên, tương ứng 20 ảnh/job và 40 ảnh/người cho cả hai task.

## Thành viên và phân công

| Thành viên | GitHub | Vai trò | Job SEG | Job BBox |
|---|---|---|---|---|
| Nguyễn Cao Ngọc Đức | @ducnguyen-ai | Lead/review BBox; annotator | #829 | #127 |
| Phạm Thị Lương | Chưa cung cấp | Lead/review SEG; annotator | #830 | #128 |
| Đặng Anh Tuyền | @tuyenda2011 | Annotator | #831 | #129 |
| Phạm Anh Tuấn | @AnhTuan2003ml | Annotator | #832 | #130 |
| Nguyễn Chí Tài | @nguyen-chi-tai-2005 | Nhóm trưởng; annotator | #833 | #131 |

## Công việc và kết quả

Số lượng 20 ảnh/job được tính từ phân bổ đều 100 ảnh/task cho 5 thành viên. Đại diện đội xác nhận toàn bộ 200 ảnh đã gán và đã review, không có ảnh bị trả lại hoặc cần sửa. Bảng ghi nhận kết quả theo xác nhận đó, không phải dữ liệu truy xuất trực tiếp từ CVAT.

| Task | Job | Annotator | Người review được đội xác nhận | Được giao | Đã gán | Đã review |
|---|---|---|---|---|---|---|
| SEG | [#829](https://cvat.edufun.ai/tasks/196/jobs/829) | Nguyễn Cao Ngọc Đức | Phạm Thị Lương | 20 | 20 | 20 |
| SEG | [#830](https://cvat.edufun.ai/tasks/196/jobs/830) | Phạm Thị Lương | Phạm Thị Lương — tự review | 20 | 20 | 20 |
| SEG | [#831](https://cvat.edufun.ai/tasks/196/jobs/831) | Đặng Anh Tuyền | Phạm Thị Lương | 20 | 20 | 20 |
| SEG | [#832](https://cvat.edufun.ai/tasks/196/jobs/832) | Phạm Anh Tuấn | Phạm Thị Lương | 20 | 20 | 20 |
| SEG | [#833](https://cvat.edufun.ai/tasks/196/jobs/833) | Nguyễn Chí Tài | Phạm Thị Lương | 20 | 20 | 20 |
| BBox | [#127](https://cvat.edufun.ai/tasks/56/jobs/127) | Nguyễn Cao Ngọc Đức | Nguyễn Cao Ngọc Đức — tự review | 20 | 20 | 20 |
| BBox | [#128](https://cvat.edufun.ai/tasks/56/jobs/128) | Phạm Thị Lương | Nguyễn Cao Ngọc Đức | 20 | 20 | 20 |
| BBox | [#129](https://cvat.edufun.ai/tasks/56/jobs/129) | Đặng Anh Tuyền | Nguyễn Cao Ngọc Đức | 20 | 20 | 20 |
| BBox | [#130](https://cvat.edufun.ai/tasks/56/jobs/130) | Phạm Anh Tuấn | Nguyễn Cao Ngọc Đức | 20 | 20 | 20 |
| BBox | [#131](https://cvat.edufun.ai/tasks/56/jobs/131) | Nguyễn Chí Tài | Nguyễn Cao Ngọc Đức | 20 | 20 | 20 |
| **Tổng** | **10 job** | **5 thành viên** | | **200** | **200** | **200** |

Các thông báo nhắc việc “đã được gán 12 giờ nhưng chưa bắt đầu” là thông tin tại thời điểm trước đó. Kết quả cuối tuần sử dụng xác nhận hoàn thành mới nhất ngày 15/11/2026, không suy ra thời điểm bắt đầu/kết thúc cụ thể của từng job từ thông báo nhắc việc.

## Tổng kết

- Đã gán: **200/200 ảnh (100%)**, gồm 100 SEG và 100 BBox/Polygon/Polyline.
- Đã review theo xác nhận của đội: **200/200 ảnh**; có tự review tại hai job, xem ngoại lệ bên dưới.
- Ảnh bị trả lại hoặc cần sửa: **0 theo báo cáo của đội**. Chưa có log để tính tỷ lệ đạt review độc lập hoặc tỷ lệ chất lượng do BTC chấm.
- Vấn đề phát sinh được cung cấp: **1**, [P-001](../problem-backlog.md#p-001), đã thống nhất phương án với mentor ngày 12/11/2026 tại [QĐ-001](../so-quyet-dinh.md#qđ-001).
- Công việc gán nhãn còn lại/bị chặn: **không**, theo xác nhận của đội.
- Tool tự viết: **không có**.

## Ngoại lệ quy trình review

Đội xác nhận Phạm Thị Lương tự review SEG #830 và Nguyễn Cao Ngọc Đức tự review BBox #127, tương ứng 40 ảnh. Hai job này chưa có xác nhận kiểm tra chéo bởi người khác.

Hướng dẫn CVAT v2, mục 1 và mục 5, yêu cầu reviewer khác annotator và khác lead của task. Hai người phụ trách review hiện cũng được đội mô tả là lead của task tương ứng. Nếu đây là vai trò Assignee của task trên CVAT thì phân công review hiện tại chưa đáp ứng yêu cầu đó. Báo cáo ghi lại đúng thực tế được cung cấp, không coi tự review là kiểm tra độc lập và không ghi nhận mentor đã cho phép ngoại lệ này.

**Việc cần đối chiếu với lead/BTC:** xác minh Assignee của từng task; bố trí reviewer hợp lệ và thực hiện review theo hướng dẫn nếu chưa có. Đây là đề xuất khắc phục, chưa được báo cáo là đã thực hiện.

## Thông tin chưa có và việc bổ sung

- GitHub của Phạm Thị Lương: đội sẽ cung cấp sau.
- Job/frame minh họa P-001 và bản ghi trao đổi mentor: chưa được cung cấp; phương án được ghi từ tường thuật của đội.
- Stage/State cuối cùng: chưa có xác nhận từng job đã `acceptance/completed`. Lead cần kiểm tra trên CVAT trước mốc nghiệm thu; báo cáo không tự xác nhận trạng thái này.

## Hướng xử lý tiếp theo

Bổ sung các thông tin còn thiếu khi có, đối chiếu quy trình review và trạng thái nghiệm thu trên CVAT. Nếu có tuần tiếp theo, tạo nhật ký từ `_mau-tuan.md`; chưa có phân công tuần 02 được cung cấp.
