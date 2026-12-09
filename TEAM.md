# Nhóm Day 23 · Cabin Data QC

- Tên nhóm: 2A202603235-DaoDuyHieu
- Level/lớp: K5 · L23
- URL fork public: https://github.com/HIEU2460/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC

## Thành viên và phân công

| Thứ tự | Thành viên | Phần việc chính | Bàn giao |
| --- | --- | --- | --- |
| 1 | Đào Duy Hiếu · `2A202603235` · GitHub `HIEU2460` | Hồ sơ và DMS: TODO-1 đến TODO-4; chạy và đánh giá phần mình trên lô luyện; ghi các issue hồ sơ/DMS tương ứng (`I-002`–`I-025`). | Hoàn thiện các hàm TODO-1–4 trong `src/kiem_cabin.py`; bàn giao báo cáo cá nhân `report/team/2A202603235_DaoDuyHieu.md`. |
| 2 | Phạm Hoàng Minh · `2A202603064` · `hoangminhk20hubt@gmail.com` | Nhãn landmark DMS và OMS: TODO-5 đến TODO-7; xác minh cờ bằng ảnh/video. | Phối hợp kiểm chéo phần TODO-5–7 (do chưa kịp đẩy commit lên nhánh chung, Người 3 đã tích hợp hoàn thiện TODO-5–7 và phần `+` khi tổng hợp lô). |
| 3 | Phạm Vũ Tùng Dương · `2A202603319` · `markettb89@gmail.com` | Tích hợp hoàn thiện script (`TODO-5–7` + 4 nhóm `+`), chạy lại toàn bộ lô luyện & lô chấm, xuất ảnh bằng chứng, tổng hợp 52 issue (`ket-qua/issue_list.csv`), prompt AI + unit test (`ket-qua/prompt_ai.md`, `tests/test_qc.py`), Ô 4 (`report/team/group_report.md`) và rà soát hồ sơ nộp. | `src/kiem_cabin.py`, `ket-qua/report_CAB-B01.csv`, `ket-qua/issue_list.csv`, `ket-qua/issue/`, `ket-qua/prompt_ai.md`, `report/team/group_report.md`, `report/team/2A202603319_PhamVuTungDuong.md`. |

> TODO-5 kiểm tra Facial Landmark 50 điểm trong DMS; TODO-6 kiểm tra mặt nạ dây an toàn trong OMS; TODO-7 kiểm tra pose 17 điểm trong OMS. Người 2 phụ trách cả ba mục này.

## Công việc theo thứ tự thực hiện

| Bước | Người phụ trách | Việc cần làm | Bằng chứng/đầu ra |
| --- | --- | --- | --- |
| 1. Thiết lập | Cả nhóm; Người 3 điều phối | Cài Python/dependencies, xác nhận repo và lô luyện đọc được. Không sửa dữ liệu gốc. | Lệnh setup chạy được. |
| 2. Hồ sơ · TODO-1 | Người 1 | Chỉ yêu cầu phiếu với `source=real`; kiểm mã phiếu tồn tại, đúng người, đủ 6 ô tick, người tick là người tham gia, trạng thái chưa rút. Synthetic không cần phiếu. | `thieu_phieu`, `phieu_khong_ton_tai`, `phieu_sai_nguoi`, `phieu_khong_hop_le` khi phù hợp. |
| 3. Hồ sơ · TODO-2 | Người 1 | Kiểm synthetic có lọt vào test không; một người có bị chia giữa train và test không; đếm ma trận theo phụ kiện × điều kiện sáng cho clip thật và so với mục tiêu. | `synth_trong_test`, `ro_ri_nguoi`, `o_thieu`. |
| 4. DMS · TODO-3 | Người 1 | Đối chiếu hai chiều giữa `events.csv` và nhãn frame; kiểm nhãn không hợp lệ và sự kiện chồng lấn theo quy tắc trong docstring/bảng mã QC. | Các cờ DMS với clip và khoảng frame cụ thể. |
| 5. DMS · TODO-4 | Người 1 | Tính EAR riêng từng mắt; lấy median EAR mắt mở theo từng clip; tìm đoạn tối thiểu 5 frame có nhãn `open` nhưng EAR dưới 45% mức mở. | `ear_vs_nhan`; ghi rõ clip/khoảng frame, không dùng ngưỡng EAR chung. |
| 6. DMS · TODO-5 | Người 2 | Kiểm tra cấu trúc landmark: ID trùng, skeleton thiếu, vừa occluded vừa outside, đảo trái/phải theo ảnh; gộp frame liền nhau. | Các cờ DMS và khoảng frame. |
| 7. OMS · TODO-6 | Người 2 | Kiểm tra người được gán belt fastened có mặt nạ dây chéo; mask có phủ cổ tay nhìn thấy không; mask có chồng nhau quá ngưỡng không. | Các cờ OMS theo `image_id` và `ann=<id>`. |
| 8. OMS · TODO-7 | Người 2 | Kiểm tra person thiếu pose, điểm vừa occluded vừa outside, thiếu `UNCERTAIN_SCOPE` khi visible dưới ngưỡng, đảo trái/phải ở vai/hông. Không kết luận sai chỉ vì cổ tay bắt chéo. | Các cờ OMS theo `image_id` và annotation. |
| 9. Chạy và đối chiếu lô luyện | Người 1 và Người 2; Người 3 hỗ trợ tích hợp | Chạy checker trên `luyen/CAB-L01`, sau đó dùng đáp án để xem loại lỗi bị bỏ sót và cờ nhầm; sửa quy tắc rồi chạy lại. | Report luyện, precision/recall bắt buộc; ghi lại cờ đúng/sai của phần phụ trách. |
| 10. Tích hợp và chạy lô chấm | Người 3, với Người 1–2 xử lý lỗi thuộc phần mình | Gộp thay đổi, chạy toàn bộ script trên `lo/CAB-B01`; kiểm tra report được sinh bởi đúng phiên bản code. | `ket-qua/report_CAB-B01.csv`. |
| 11. Xác minh issue | Cả nhóm; Người 3 tổng hợp | Mở cờ bằng `src/xem.py`, kiểm dữ liệu/bảng nguồn trước khi kết luận. Phân loại lỗi thật hay hợp lệ; ghi vị trí, bằng chứng, điều khoản, quyết định và việc cần làm. Đủ ít nhất 20 issue và bao gồm toàn bộ cờ OMS mức cao do script tạo. | `ket-qua/issue_list.csv` và ảnh/crop nếu cần. Người 1 xử lý issue hồ sơ/DMS; Người 2 xử lý DMS landmark/OMS; Người 3 kiểm đủ mẫu và định dạng. |
| 12. Báo cáo và quy tắc AI | Người 3 tổng hợp; cả nhóm góp nội dung | Điền Ô 4: phạm vi quét, cách lấy mẫu, kết quả kiểm tay, rủi ro bỏ lọt, quyết định Release/Hold/Rework kèm issue. Hoàn thành prompt theo mẫu và thử 5 ca sai + 5 ca đúng. | `report/team/group_report.md`, `ket-qua/prompt_ai.md`. |
| 13. Báo cáo cá nhân và rà soát nộp | Mỗi thành viên tự làm; Người 3 rà checklist chung | Mỗi người viết báo cáo cá nhân theo mẫu; kiểm `TEAM.md`, report, issue, prompt, đường dẫn bằng chứng và trạng thái Git trước khi nộp. | `report/team/<MSSV>_<HoTen>.md`; fork có đủ hồ sơ nộp. Mỗi người tự nộp URL fork và Ô 5 theo hướng dẫn LMS. |

## Lệnh kiểm tra chung

Chạy từ thư mục gốc repo:

```powershell
python src/kiem_cabin.py luyen/CAB-L01 --out r_luyen.csv
python src/cham_report.py r_luyen.csv luyen/dap_an_CAB-L01.csv
python src/kiem_cabin.py lo/CAB-B01 --out ket-qua/report_CAB-B01.csv
```

## Kiểm chéo

| Phần | Người làm | Người kiểm chéo |
| --- | --- | --- |
| TODO-1–2 · hồ sơ | Người 1 | Người 3 |
| TODO-3–4 · DMS event/EAR | Người 1 | Người 2 |
| TODO-5 · DMS landmark | Người 2 | Người 1 |
| TODO-6–7 · OMS mask/pose | Người 2 | Người 3 |
| Báo cáo và hồ sơ nộp | Người 3 | Cả nhóm |
