# Sổ quyết định

Đội AI Phượng Hoàng · Tuần 01, 09–15/11/2026. Quyết định dưới đây được ghi theo thông tin đại diện đội cung cấp. Không sửa nội dung quyết định đã ban hành; khi thay đổi, thêm quyết định mới và đánh dấu quyết định cũ bị thay thế.

## Danh sách

| Mã | Quyết định | Ngày | Xuất phát từ | Trạng thái |
|---|---|---|---|---|
| [QĐ-001](#qđ-001) | Cho phép các Polyline vạch kẻ đường chồng nhau trong trường hợp đội đã trao đổi với mentor | 12/11/2026 | [P-001](problem-backlog.md#p-001) | Hiệu lực trong phạm vi đã thống nhất |

## QĐ-001

**Cho phép các line vạch kẻ đường chồng nhau theo phương án đã thống nhất với mentor**

- **Ngày chốt:** 12/11/2026.
- **Người tham gia:** cả nhóm AI Phượng Hoàng; theo đại diện đội, đã trao đổi với mentor và được thống nhất phương án. Chưa có tên mentor hoặc bản ghi trao đổi được cung cấp.
- **Xuất phát từ:** [P-001](problem-backlog.md#p-001).
- **Bối cảnh:** khi làm bài BBox/Polygon/Polyline, đội gặp tình huống vạch kẻ đường chồng nhau và cần thống nhất cách vẽ.
- **Phương án được báo cáo là đã cân nhắc và chốt:** vẽ các line riêng và cho phép chúng chồng lên nhau. Không có thông tin về phương án bị loại, nên không bổ sung lịch sử thảo luận giả.
- **Quyết định:** các Polyline vạch kẻ đường được phép chồng lên nhau ở trường hợp đội đã trao đổi với mentor. Mỗi line vẫn phải theo đúng vạch quan sát được và đúng class trong guideline; không hiểu việc cho phép chồng nhau là cho phép tạo line trùng lặp cho cùng một vạch hoặc nối qua vùng không có bằng chứng.
- **Lý do:** thống nhất cách xử lý giữa các thành viên theo kết quả trao đổi với mentor.
- **Phạm vi:** Lane Marking trong Task 56, W1-BBOX-G2-T1. Đây là quyết định xử lý tình huống của đội, không phải quy tắc chồng lấn chung được trích từ guideline.
- **Giới hạn:** không áp dụng cho mask SEG của Task 196; guideline SEG yêu cầu hai class khác nhau không cùng chiếm một pixel. Trường hợp mới chưa rõ cần đưa mentor xem lại.
- **Việc phải làm theo:** áp dụng thống nhất trong phần lane marking; khi có job/frame minh họa hoặc bản ghi mentor thì bổ sung bằng chứng vào P-001. Báo cáo chưa có xác nhận kiểm tra riêng việc áp dụng quyết định trên từng ảnh.
- **Trạng thái:** hiệu lực trong phạm vi đã thống nhất, chưa có quyết định thay thế được cung cấp.
