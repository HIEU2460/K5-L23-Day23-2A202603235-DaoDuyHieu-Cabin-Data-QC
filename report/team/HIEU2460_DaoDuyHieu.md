# Báo cáo cá nhân · Day 23

- MSSV: HIEU2460
- Họ và tên: Đào Duy Hiếu
- Tên nhóm: 2A202603235-DaoDuyHieu

## Phần việc và bằng chứng

- Hoàn thiện TODO-1 kiểm tra phiếu đồng ý: bỏ qua dữ liệu synthetic; kiểm mã phiếu, người tham gia, sáu ô tick, người tick và trạng thái phiếu.
- Hoàn thiện TODO-2 kiểm tra synthetic trong test, rò rỉ person_id giữa train/test và độ phủ ma trận phụ kiện × điều kiện sáng.
- Hoàn thiện TODO-3 đối chiếu hai chiều event/frame, giá trị nhãn, event chồng lấn và đoạn nhãn thiếu event.
- Hoàn thiện TODO-4 tính EAR theo từng mắt, lấy median mắt mở của từng clip và gắn cờ đoạn tối thiểu 5 frame dưới 45% median.
- Chạy trên `luyen/CAB-L01`, đối chiếu bằng `luyen/dap_an_CAB-L01.csv`: precision bắt buộc 95,0%, recall bắt buộc 73,1% ở report tổng. Recall tổng còn gồm các mục landmark/OMS chưa hoàn tất ở phiên bản được chạy.
- Chạy trên `lo/CAB-B01`; report hiện có 44 cờ tại `ket-qua/report_CAB-B01.csv`. Các issue hồ sơ/DMS do phần mình rà được ghi ở `ket-qua/issue_list.csv` (I-001–I-024), kèm đường dẫn bảng, khóa dòng hoặc clip/frame.

## Điều rút ra

Cờ EAR cần được xem cùng ảnh/video và đặc điểm clip. Ở `cab_1003`, người tham gia đeo kính và EAR thấp ở một mắt, nên mình để issue I-024 ở trạng thái chờ xác minh thay vì kết luận nhãn mắt sai. Ở `cab_1004`, event eyes_closed và EAR đều chỉ ra đoạn 92–109 không khớp nhãn eye=open; issue I-022 yêu cầu kiểm và sửa nhãn/điểm cho nhất quán.

Một cờ hồ sơ cũng có thể là báo nhầm: `cab_2019.mp4` bị checker danh tính gắn cờ vì ghi chú “GPS tắt khi thu”, nhưng không chứa tọa độ. Mình ghi nhận là hợp lệ ở I-001 để nhóm điều chỉnh bộ dò.
