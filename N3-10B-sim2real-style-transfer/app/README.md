# Sim2Real Studio · demo offline cho TV5

Chạy từ thư mục `N3-10B-sim2real-style-transfer`:

```powershell
pip install -r app/requirements.txt
streamlit run app/demo.py --browser.gatherUsageStats false
```

Máy hiện tại dùng `.venv/Scripts/python.exe -m streamlit run app/demo.py`.
Mở `http://localhost:8501`. Không cần GPU, torch, trọng số model hoặc kết nối mạng
sau khi cài dependency. Giao diện dùng font hệ thống, không CDN.

## Nội dung

- Chọn đúng cặp ảnh theo frame, thực nghiệm và split; kéo đối chiếu hoặc xem song song.
- Bật bbox GT chuẩn hóa; tải ảnh đang xem và báo cáo JSON.
- Bảng mAP, AP small, recall, retention đọc từ báo cáo đã commit, tách train/val.
- QA dùng chung hàm ghép TP/FP/FN với tool batch, confidence 0.40 / IoU 0.50.
  Chỉ chấm lớp có GT trong split; dự đoán ngoài lớp được đếm riêng.
- Giữ trình xem các bộ QA JPG của nhóm. LoRA là thực nghiệm riêng vì prompt và
  pipeline khác Hybrid; KID chỉ hiển thị ở thực nghiệm LoRA đã đo.

## Dữ liệu chép riêng

Giữ nguyên cấu trúc đường dẫn:

```text
data/splits/manifest.json
outputs/local_tv3_demo40/
outputs/lead2_background_hybrid/
outputs/archives/lead2_hybrid_fda_s020.zip
outputs/archives/lead2_hybrid_geometry_diagnostics.zip
outputs/lead2_lora_pilot/comparison/                 # tùy chọn
```

Hai ZIP được đọc trực tiếp từng ảnh, không giải nén. Thư mục thí nghiệm đã giải
nén đúng tên cũng dùng được. Không tự thay ảnh FDA từ lượt khác dù trùng tên frame.
Các file điểm ở `outputs/metrics/lead2_week2/` đã có trong Git. Khi mới clone mà
chưa chép ảnh, app vẫn xem được báo cáo và QA mẫu, đồng thời báo thiếu dữ liệu.
Sau khi chép ảnh, bấm **Làm mới dữ liệu** để xóa cache.

## Quyết định trình bày và giới hạn

Mục tiêu: TV5 trình chiếu và kiểm tra bằng chứng, không vận hành inference trên web.
Đã cân nhắc gallery ảnh, dashboard so sánh, và trang inference trực tiếp. Chọn
dashboard Streamlit từ kết quả lưu sẵn vì dùng lại app của nhóm, chạy offline,
ghép đúng frame và giữ nguồn điểm kiểm tra được. Inference trực tiếp cần GPU và
luồng xử lý nhãn mới, nằm ngoài bản demo này.

Hybrid hiện bảo vệ toàn bộ bbox bằng pixel FDA, cần GT đầu vào. Hai thực nghiệm
chỉ có 24 train / 8 val, chưa có test mới. Val có một bbox nhỏ; không trình bày
chênh lệch nhỏ như bằng chứng tổng quát hóa. Giữ các kết quả âm: Hybrid chưa vượt
FDA về mAP val; LoRA chưa vượt pretrained về mAP/KID. Biểu đồ mAP có trục 0–100.
UI không tự tính Human Retention: TV5 cần rà CVAT và bàn giao audit thật.

Scientific-brainstorming và scientific-critical-thinking hỗ trợ lựa chọn phạm vi
và kiểm tra claim–evidence; không xác nhận hiệu quả mô hình. Tham chiếu phần mềm:
Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*.
[arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065), kiểm tra bản hiện hành
v2 ngày 09/12/2026.

## Trình diễn nhanh

Chạy python tools/run_demo.py từ thư mục dự án. Showcase mở ở Overview.
Chọn Live Demo để so sánh ảnh cùng khung hình và bật box YOLO nếu mẫu có dự đoán.
Hai nút Ca cải thiện và Ca hạn chế mở mẫu Klein TEST 8. Results đọc bảng điểm
Luồng 1 và Luồng 2 từ outputs/metrics.

Chế độ trình diễn ưu tiên ảnh mẫu đã tính sẵn. Suy luận trực tiếp xuất ảnh đã
chuyển phong cách sau khi cài checkpoint theo hướng dẫn demo portable. Mở
?view=legacy để xem giao diện kỹ thuật cũ.
