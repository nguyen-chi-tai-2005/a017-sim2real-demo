# Problem backlog

Đội AI Phượng Hoàng · Cập nhật đến Tuần 03 (28–29/11/2026). File ghi nhận các vấn đề và câu hỏi thực tế phát sinh trong quá trình gán nhãn do đội cung cấp.

## Danh sách

| Mã | Tóm tắt | Loại | Mục guideline / Task | Trạng thái | Kết quả |
|---|---|---|---|---|---|
| [P-001](#p-001) | Vạch kẻ đường chồng nhau trong bài BBox: các line có được chồng lên nhau? | Guideline chưa nói rõ trường hợp cụ thể | BBox/Polygon/Polyline — Quy tắc Polygon và Polyline, tiểu mục Polyline – Lane Marking | Đã chốt phương án | [QĐ-001](so-quyet-dinh.md#qđ-001) |
| [P-002](#p-002) | Hướng của cuboid lớp `Barrier` (rào chắn): vuông góc với đường rào nhưng hướng ra lòng đường hay hướng vào trong? | Guideline chưa rõ / Câu hỏi cần hỏi mentor | 3D Cuboid (`CUBOID3D` — Task 620), quy tắc xác định hướng (heading/orientation) của đối tượng `Barrier` | Đang chờ trao đổi mentor | Chưa có quyết định |

## P-001

**Vạch kẻ đường chồng nhau trong bài BBox**

- **Loại:** Guideline chưa nói rõ trường hợp cụ thể.
- **Mục guideline:** `BBox_Polygon_Polyline_Annotation_Guideline_V1.docx`, phần “Quy tắc Polygon và Polyline”, tiểu mục “Polyline – Lane Marking”. Guideline yêu cầu vẽ đúng tim vạch, không nối qua vùng không có bằng chứng thị giác; nội dung này không ghi riêng quy tắc cho trường hợp các line chồng nhau mà đội gặp.
- **Người phát hiện:** đội AI Phượng Hoàng; chưa xác định thành viên và ngày phát hiện cụ thể.
- **Phạm vi:** Task 56, W1-BBOX-G2-T1. Tên bài là BBox nhưng vạch kẻ đường được biểu diễn bằng **Polyline**, không phải Bounding Box.
- **Link CVAT:** chưa có job/frame minh họa được cung cấp. Không gán một trong các job hoặc frame bất kỳ làm bằng chứng.
- **Mô tả:** đội gặp vạch kẻ đường chồng nhau và cần thống nhất có cho phép vẽ các line đè lên nhau hay không.
- **Cách xử lý được đội cung cấp:** giữ các line riêng và cho phép chúng chồng lên nhau tại vị trí cần thiết theo trường hợp đã trao đổi với mentor.
- **Trao đổi:** theo đại diện đội, cả nhóm đã trao đổi với mentor và thống nhất phương án ngày **12/11/2026**; chưa có tên mentor hoặc bản ghi trao đổi kèm theo.
- **Xử lý tạm trước khi chốt:** chưa có thông tin, không suy diễn.
- **Kết quả:** [QĐ-001](so-quyet-dinh.md#qđ-001). Không mở rộng quy tắc này sang semantic segmentation.
- **Bổ sung khi có:** link đúng job/frame và bằng chứng trao đổi mentor để truy vết.

## P-002

**Xác định chiều hướng (orientation) của cuboid lớp `Barrier` trong bài 3D Cuboid**

- **Loại:** Guideline chưa nói rõ trường hợp cụ thể / Câu hỏi cần trao đổi với mentor.
- **Mục guideline liên quan:** Guideline gán nhãn 3D Cuboid (`CUBOID3D`), phần quy định phương và chiều hướng (heading/orientation) của hộp 3D đối với vật cản tĩnh / rào chắn (`Barrier`).
- **Người ghi nhận:** Đội AI Phượng Hoàng trong đợt rà soát cuối tuần 03 (28–29/11/2026).
- **Phạm vi:** [Task 620 — CUBOID3D](https://cvat.edufun.ai/tasks/620) (5 job `#2592`–`#2596`; phát sinh trực tiếp khi rà soát và yêu cầu chỉnh lại hướng `Barrier`, đặc biệt tại job [#2593](https://cvat.edufun.ai/tasks/620/jobs/2593)).
- **Link CVAT:** Liên quan Task 620 (đặc biệt job `#2593`); chưa tách riêng số thứ tự frame minh họa cụ thể.
- **Mô tả câu hỏi:** Đối với đối tượng rào chắn (`Barrier`), đội xác định phương của cuboid vuông góc với tuyến đường rào, nhưng cần làm rõ chiều hướng mũi tên chuẩn là **hướng ra phía lòng đường** hay **hướng vào phía trong**; ngoài ra có một số cụm rào chắn thực tế trên ảnh chưa rõ hướng đặt hộp.
- **Trạng thái xử lý:** Đang chờ trao đổi với mentor để thống nhất quy ước chuẩn; các trường hợp lệch hướng thấy rõ đang được rà soát chỉnh lại trong quá trình hoàn thiện job.
- **Kết quả:** Chưa ban hành quyết định mới trong [so-quyet-dinh.md](so-quyet-dinh.md). Sau khi có phản hồi chính thức từ mentor sẽ cập nhật `QĐ-002` và đồng bộ lại các job liên quan.

## Quy ước cho mục mới

Dùng mã `P-NNN` tăng dần, ghi người phát hiện, guideline liên quan, job/frame thực tế, mô tả và trạng thái xử lý. Chốt cách làm thì liên kết sang `QĐ-NNN`; vấn đề công cụ chỉ chuyển sang làm tool sau khi xác nhận nhu cầu lặp lại và lợi ích.
