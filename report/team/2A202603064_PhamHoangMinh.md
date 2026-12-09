# Báo cáo cá nhân · Day 23

- MSSV: 2A202603064
- Họ và tên: Phạm Hoàng Minh
- Tên nhóm: 2A202603235-DaoDuyHieu

## Phần việc và bằng chứng

- Hoàn thiện TODO-5 – DMS Facial Landmark 50: kiểm tra Point ID trùng, skeleton/điểm bất thường, thứ tự trái/phải theo ảnh và gộp frame liên tiếp. Các quy tắc chính: `trung_point_id`, `occ_va_out`, `dao_trai_phai`.
- Hoàn thiện TODO-6 – OMS Seatbelt Mask: kiểm tra người có `belt=fastened` nhưng thiếu mask dây chéo tương ứng, mask dây chéo phủ cổ tay Visible và mức chồng lấn giữa hai mask vượt 30% diện tích mask nhỏ hơn. Các quy tắc chính: `thieu_mat_na`, `mat_na_phu_tay`.
- Hoàn thiện TODO-7 – OMS Pose 17 điểm: kiểm tra pose thiếu, điểm vừa occluded vừa outside, scope khi số điểm Visible thấp và thứ tự trái/phải theo ảnh. Các quy tắc: `pose_dao_lr`, `pose_thieu_scope`.
- Chạy kiểm thử `luyen/CAB-L01` và đối chiếu với `luyen/dap_an_CAB-L01.csv` bằng `src/cham_report.py`.
- Kết quả lần chạy cuối: 38 cờ, precision bắt buộc 96,3%, recall bắt buộc 100% (26/26), điểm script bắt buộc 40/40; không có cờ không khớp đáp án. Có 1 cờ nhầm thuộc phần hồ sơ, ngoài phạm vi Person 2.
- Bằng chứng kết quả: file `r_luyen.csv` và kết quả đối chiếu từ `python src/cham_report.py r_luyen.csv luyen/dap_an_CAB-L01.csv`.

## Điều rút ra

Một trường hợp cần kiểm tra kỹ là `CAB-L01-026`, OMS ảnh 13, ann=73: vùng ngực bị che nhưng thuộc tính vẫn ghi `belt=fastened`, trong khi đáp án yêu cầu `unknown`. Checker hiện chưa phát hiện trường hợp này vì các điểm hông không đủ điều kiện để suy luận vị trí ghế và kiểm tra mask. Qua đó, mình rút ra rằng khi vùng quan sát quyết định trạng thái dây an toàn bị che khuất, không nên suy luận `fastened` chỉ từ thông tin không đủ bằng chứng; cần kiểm tra ảnh và chuyển trạng thái phù hợp thành `unknown`.\n

## Kết quả kiểm thử trên CAB-B01

Đã chạy bộ kiểm tra Cabin QC trên dữ liệu CAB-B01 và xuất kết quả riêng tại `ket-qua/report_CAB-B01_person2.csv`.

- Tổng số cờ toàn bộ hệ thống: 56.
- Số cờ thuộc phạm vi Person 2: 12.
- DMS: 5 cờ.
- OMS: 7 cờ.
- Cả 10 quy tắc thuộc TODO-5, TODO-6 và TODO-7 đều có phát hiện.

### Chi tiết kết quả

| Phần | Đối tượng | Quy tắc | Phát hiện |
|---|---|---|---|
| DMS | cab_1002 | dao_trai_phai | Mắt trái/phải đảo |
| DMS | cab_1002 | dao_trai_phai | Lông mày trái/phải đảo |
| DMS | cab_1005 | trung_point_id | Trùng point ID 20 |
| DMS | cab_1006 | dms_skeleton_thieu | Thiếu longmayphai |
| DMS | cab_1006 | occ_va_out | Điểm 27 vừa occluded vừa outside |
| OMS | 17 | thieu_mat_na | Fastened nhưng thiếu mask diagonal |
| OMS | 21 | mat_na_phu_tay | Mask phủ cổ tay Visible |
| OMS | 31 | pose_thieu_skeleton | Person không có Pose skeleton |
| OMS | 23 | pose_dao_lr | Cặp điểm 7–6 sai thứ tự trái/phải |
| OMS | 23 | pose_dao_lr | Cặp điểm 13–12 sai thứ tự trái/phải |
| OMS | 26 | pose_occluded_outside | Điểm 14 vừa occluded vừa outside |
| OMS | 28 | pose_thieu_scope | Chỉ 5/17 điểm Visible nhưng thiếu scope hợp lệ |

### Đánh giá

Kết quả cho thấy các quy tắc thuộc TODO-5, TODO-6 và TODO-7 đã hoạt động trên dữ liệu CAB-B01 ngoài bộ luyện CAB-L01.

Các cờ là kết quả phát hiện tự động của script, chưa được xem là 12 lỗi thực tế đã xác nhận. Cần đối chiếu annotation và dữ liệu gốc trước khi kết luận về độ chính xác hoặc bổ sung vào issue list.
