# Báo cáo cá nhân · Day 23

- MSSV: 2A202603235
- Họ và tên: Đào Duy Hiếu
- Tên nhóm: 2A202603235-DaoDuyHieu

## Phần việc và bằng chứng

- Hoàn thiện TODO-1 kiểm tra phiếu đồng ý: bỏ qua dữ liệu synthetic; kiểm mã phiếu, người tham gia, sáu ô tick, người tick và trạng thái phiếu.
- Hoàn thiện TODO-2 kiểm tra synthetic trong test, rò rỉ person_id giữa train/test và độ phủ ma trận phụ kiện × điều kiện sáng.
- Hoàn thiện TODO-3 đối chiếu hai chiều event/frame, giá trị nhãn, event chồng lấn và đoạn nhãn thiếu event.
- Hoàn thiện TODO-4 tính EAR theo từng mắt, lấy median mắt mở của từng clip và gắn cờ đoạn tối thiểu 5 frame dưới 45% median.
- Chạy trên `luyen/CAB-L01`, đối chiếu bằng `luyen/dap_an_CAB-L01.csv`: phiên bản sau tích hợp đạt precision và recall bắt buộc 100% (26/26 lỗi); phần điểm cộng có precision 55,6% và recall 100% (5/5).
- Report nhóm hiện có 71 cờ tại `ket-qua/report_CAB-B01.csv`. Các issue hồ sơ/DMS được cập nhật trong `ket-qua/issue_list.csv`; những issue thuộc phần mình rà được ghi trong `TEAM.md`. Sau tích hợp, mã issue đã thay đổi.
- Kiểm chéo TODO-5: lô luyện bắt được ba loại lỗi có đáp án gồm đảo trái/phải, trùng point ID và đồng thời occluded/outside. Bổ sung xử lý và kiểm thử trường hợp frame không có dòng landmark nào; nếu một trong nhiều group biến mất nhưng group khác vẫn còn, cần thêm thông tin đối chiếu để phát hiện.

## Điều rút ra

Cờ EAR cần được xem cùng ảnh/video và đặc điểm clip. Ở `cab_1003`, issue I-026 được nhóm xác minh có đốm lóa kính: giữ eye=open và kiểm lại các điểm mắt trái. Ở `cab_1004`, event eyes_closed và EAR đều chỉ ra đoạn 92–109 không khớp nhãn eye=open; issue I-024 yêu cầu kiểm và sửa nhãn/điểm cho nhất quán.

Một cờ hồ sơ cũng có thể là báo nhầm: phiên bản checker trước đó gắn cờ `cab_2019.mp4` vì ghi chú “GPS tắt khi thu”, dù không chứa tọa độ. Nhóm đã điều chỉnh bộ dò; không dẫn mã issue cũ vì danh sách issue đã được đánh số lại.
