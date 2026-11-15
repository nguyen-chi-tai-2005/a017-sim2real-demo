# Problem backlog

Đội AI Phượng Hoàng · Tuần 01, 09–15/11/2026. File ghi nhận vấn đề thực tế do đội cung cấp; các tình huống giả trong template đã được thay bằng nội dung tuần này.

## Danh sách

| Mã | Tóm tắt | Loại | Mục guideline | Trạng thái | Kết quả |
|---|---|---|---|---|---|
| [P-001](#p-001) | Vạch kẻ đường chồng nhau trong bài BBox: các line có được chồng lên nhau? | Guideline chưa nói rõ trường hợp cụ thể | BBox/Polygon/Polyline — Quy tắc Polygon và Polyline, tiểu mục Polyline – Lane Marking | Đã chốt phương án | [QĐ-001](so-quyet-dinh.md#qđ-001) |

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

## Quy ước cho mục mới

Dùng mã `P-NNN` tăng dần, ghi người phát hiện, guideline liên quan, job/frame thực tế, mô tả và trạng thái xử lý. Chốt cách làm thì liên kết sang `QĐ-NNN`; vấn đề công cụ chỉ chuyển sang làm tool sau khi xác nhận nhu cầu lặp lại và lợi ích.
