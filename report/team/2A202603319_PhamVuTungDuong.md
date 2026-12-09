# Báo cáo cá nhân · Day 23

- MSSV: 2A202603319
- Họ và tên: Phạm Vũ Tùng Dương
- Tên nhóm: 2A202603235-DaoDuyHieu

## Phần việc và bằng chứng

- Hoàn thiện tích hợp phần còn lại trong [kiem_cabin.py](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/src/kiem_cabin.py): `todo5_bai3_cau_truc`, `todo6_bai2_mat_na`, `todo7_bai4_pose`, cả 4 nhóm quy tắc nâng cao (`tuychon_danh_tinh_nang_cao`, `tuychon_dms_mar_kich_ban`, `tuychon_oms_nang_cao`, `tuychon_bai3_vi_tri`), và sửa cờ nhầm `"GPS tắt"` trong `hoso_danh_tinh_co_ban`.
- Kiểm thử trên lô luyện `luyen/CAB-L01`: phần bắt buộc đạt **precision 100,0%, recall 100,0% (26/26 — 40/40 điểm)**; phần điểm cộng đạt **recall 100,0% (5/5)**.
- Chạy lại toàn bộ lô chấm `lo/CAB-B01`, sinh [report_CAB-B01.csv](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/ket-qua/report_CAB-B01.csv) với **71 cờ** (`29` hồ sơ, `24` DMS, `18` OMS; `53` cờ mức cao).
- Dùng `src/xem.py` xuất **28 ảnh/biểu đồ bằng chứng** vào `ket-qua/issue/`, mở kiểm trực tiếp toàn bộ cờ OMS + landmark DMS + biểu đồ EAR/MAR và kiểm tay **5 ảnh OMS ngoài cờ** (`oms_0001, 0007, 0014, 0022, 0029` — 0 lỗi lọt).
- Hoàn thiện [issue_list.csv](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/ket-qua/issue_list.csv) gồm **52 issue** (đủ 11/11 cờ OMS mức cao + 7 cờ OMS nâng cao + toàn bộ cờ DMS/Hồ sơ), chốt `I-026` (`cab_1003` frame 154–171) sau khi soi ảnh `dms_cab_1003_f162.png`.
- Hoàn thiện quy tắc nhờ AI viết, bộ thử **5 sai / 5 đúng** trong [test_qc.py](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/tests/test_qc.py) (11/11 test PASS), [prompt_ai.md](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/ket-qua/prompt_ai.md), Ô 4 trong [group_report.md](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/report/team/group_report.md), và rà soát [TEAM.md](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/TEAM.md).

## Điều rút ra

Cờ tự động chỉ là câu hỏi, bắt buộc phải mở ảnh/biểu đồ kiểm chứng trước khi chốt phương án sửa. Ở `cab_1003` (frame 154–171, `I-026`), cờ `ear_vs_nhan` cảnh báo EAR mắt trái tụt còn `0.040`; khi mở `dms_cab_1003_f162.png` và `ear_cab_1003.png` mới thấy có đốm lóa trắng trên tròng kính trái làm sụp 8 điểm `mattrai`, còn mắt phải EAR vẫn ~`0.22` — nên cách xử lý đúng là giữ `eye=open` và chỉnh lại điểm landmark chứ không sửa nhãn mắt thành nhắm. Tương tự ở `ghe_tre_khong_tre` (Bài 1 OMS), `oms_36` sót nhãn trẻ thật (`I-048`) nhưng 4 ảnh còn lại (`oms_10, 18, 37, 39`) đều là ghế trẻ em trống hợp lệ (`I-049`–`I-052`).
