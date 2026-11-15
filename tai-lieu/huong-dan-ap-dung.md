# Guideline áp dụng cho tuần 01

Đội AI Phượng Hoàng sử dụng ba tài liệu do người phụ trách đội cung cấp. Trang này tóm tắt phạm vi và tiêu chí để đối chiếu báo cáo; không thay thế bản gốc và không khẳng định đội đã đạt từng tiêu chí khi chưa có bằng chứng kiểm tra.

## Tài liệu nguồn

1. `BBox_Polygon_Polyline_Annotation_Guideline_V1.docx` — Annotation Guideline, Bounding Box, Polygon & Polyline.
2. `Semantic_Segmentation_Annotation_Guideline_V1.docx` — Annotation Guideline, Semantic Segmentation.
3. `huong-dan-annotate-cvat-v2.pdf` — Hướng dẫn quy trình gán nhãn trên CVAT, dành cho học viên cohort 5A.

Các bản gốc được cung cấp ngoài repo; repo lưu tên tài liệu và bản tóm tắt, không kèm ảnh minh họa hoặc toàn bộ tài liệu. Hướng dẫn trong các file nguồn là quy định bài gán nhãn, không phải bằng chứng rằng đội đã thực hiện đủ các bước.

## Task BBox Polygon Polyline

Áp dụng cho [Task 56](https://cvat.edufun.ai/tasks/56). Theo guideline, dữ liệu là ảnh giao thông JPG, 1280 × 720 pixel.

- **Rectangle/Bounding Box:** `pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign`.
- **Polygon — Drivable Area:** `area/direct`, `area/alternative`.
- **Polyline — Lane Marking:** `lane/crosswalk`, `lane/double white`, `lane/double yellow`, `lane/double other`, `lane/road curb`, `lane/single white`, `lane/single yellow`, `lane/single other`.

Giữ nguyên tên class. Mỗi object có BBox riêng, bám sát đối tượng; các BBox có thể chồng nhau khi các vật thể gần hoặc che khuất nhau. Đối tượng bị che/cắt không quá 80% kích thước ước tính phải được gán; trường hợp nhiều hơn vẫn được khuyến khích gán nếu đủ bằng chứng xác định vị trí và class. Kiểm tra `occluded` khi bị vật thể che, `truncated` khi bị cắt ở biên ảnh.

Polygon vùng đường phải bám biên và không tự giao cắt. Polyline đi theo tim lane marking, không nối tắt qua vùng không có vạch và kết thúc khi thiếu bằng chứng thị giác. `area/alternative` không phải phần đường ngược chiều. Không gán bóng đổ, phản chiếu hoặc hình trên biển quảng cáo thành vật thể thật nếu batch không có quy định khác.

Vấn đề các line chồng nhau được ghi riêng tại [P-001](../problem-backlog.md#p-001) và [QĐ-001](../so-quyet-dinh.md#qđ-001), theo trao đổi mentor do đội tường thuật.

## Task Semantic Segmentation

Áp dụng cho [Task 196](https://cvat.edufun.ai/tasks/196). Theo guideline, dữ liệu là ảnh giao thông JPG, 1280 × 720 pixel; phân vùng theo class semantic, không phân biệt identity của instance cùng class.

Chỉ sử dụng 19 class:

`road`, `sidewalk`, `building`, `wall`, `fence`, `pole`, `traffic_light`, `traffic_sign`, `vegetation`, `terrain`, `sky`, `person`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`.

Lưu ý tên class SEG khác bài BBox ở một số nhãn: `person` thay cho `pedestrian`, `traffic_light`/`traffic_sign` có dấu gạch dưới. Màu RGB phục vụ hiển thị; xác định class theo ngữ nghĩa, không đoán từ màu overlay.

Mask cần bám biên quan sát được, không tô phần bị che hoặc ngoài ảnh. Hai class khác nhau không được chiếm cùng pixel; không để hở pixel giữa các vùng có class đã xác định rõ và không tự lấp vùng chưa rõ bằng suy đoán. Kiểm tra kỹ object nhỏ/mảnh và các cặp dễ nhầm như person/rider, road/sidewalk, building/wall, wall/fence, vegetation/terrain. Quyết định chồng line của bài BBox không áp dụng sang SEG.

## Quy trình CVAT cần đối chiếu

Theo PDF, mục 1–2 và mục 4–7:

- Chọn Organization `cohort-5a`, chỉ làm task/job BTC tạo và dùng tài khoản theo MSSV; GitHub username trong repo không thay cho MSSV trên CVAT.
- Mỗi thành viên, kể cả lead, gán một job trong mỗi task. Reviewer phải khác lead của task và khác annotator của job.
- Annotator lưu nhãn và hoàn tất phần annotation. Lead chuyển job sang `validation`, gán reviewer hợp lệ. Reviewer kiểm tra từng ảnh và ghi lỗi bằng Issue trên đúng frame/đối tượng.
- Nếu không đạt, lead trả về `annotation/rejected` cho annotator sửa. Nếu đạt, lead chuyển sang `acceptance`, kiểm lại và đặt State `completed` trước mốc nghiệm thu.
- Không sử dụng ground truth có sẵn hoặc upload annotation có sẵn. Không tự tạo/xóa task/job hoặc gán người ngoài đội.

Hai guideline chuyên môn còn yêu cầu kiểm tra toàn bộ dữ liệu hai lần trước khi lưu; trường hợp chưa chắc chắn cần trao đổi nhóm và đưa mentor/reviewer xử lý. Báo cáo chưa có xác nhận riêng cho số lượt tự kiểm, log Stage/State hoặc các điều kiện tuân thủ khác.

## Tiêu chí đối chiếu chất lượng

Đúng taxonomy; đủ đối tượng/vùng thuộc phạm vi; hình học bám sát biên; attributes đúng ở bài BBox; không overlap sai hoặc bỏ sót pixel ở SEG; cách xử lý nhất quán và trường hợp chưa rõ được chuyển review. Số ảnh hoàn thành không thay cho điểm chất lượng độc lập do reviewer/BTC xác nhận.
