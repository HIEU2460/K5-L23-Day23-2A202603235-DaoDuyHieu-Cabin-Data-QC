# Hồ sơ gói dữ liệu cabin GĐ2 — Ô 4: QC tự động (lô CAB-B01)

Người lập: Phạm Vũ Tùng Dương (tổng hợp cùng Đào Duy Hiếu)   Ngày: 2026-12-09   Guideline: Day21-DMS Gán nhãn và kiểm tra · Day22-OMS và kiểm tra

## 1. Máy quét gì

Script [kiem_cabin.py](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/src/kiem_cabin.py) quét toàn bộ lô `lo/CAB-B01` và xuất 71 cờ tại [report_CAB-B01.csv](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/ket-qua/report_CAB-B01.csv):

| Phần | Số mục quét | Số cờ | Cờ mức cao |
|---|---|---|---|
| Hồ sơ (manifest, phiếu, chia tập, ma trận) | 354 dòng manifest / 56 phiếu / 354 dòng chia tập | 29 | 26 |
| DMS (frame, sự kiện, Bài 3) | 8 clip / 2.880 frame / 11 event / 143.695 điểm | 24 | 16 |
| OMS (Bài 1, 2, 4) | 40 ảnh / 264 annotation / 1.632 điểm pose | 18 | 11 |
| **Tổng** | **354 mục hồ sơ · 8 clip DMS · 40 ảnh OMS** | **71** | **53** |

- **Kiểm thử chuẩn trên lô luyện (`luyen/CAB-L01`)**: phần bắt buộc đạt **precision 100,0%, recall 100,0% (26/26 — 40/40 điểm)**; phần điểm cộng đạt **recall 100,0% (5/5)**.

## 2. Người xem gì

- **Đã xác minh trực tiếp (bảng/ảnh/biểu đồ)**: **52 cờ** trong [issue_list.csv](file:///Users/poseidon/K5-L23-Day23-2A202603235-DaoDuyHieu-Cabin-Data-QC/ket-qua/issue_list.csv) (`18` hồ sơ từ bảng CSV nguồn, `16` DMS bằng frame/EAR từ `src/xem.py` + CSV, và **toàn bộ `18/18` cờ OMS** gồm **đủ `11/11` cờ OMS mức cao** + `7` cờ OMS nâng cao bằng ảnh chú thích trong `ket-qua/issue/`).
- **Trong số 52 mục đã xác minh**: **48 lỗi thật** (`loi_that`), **4 ca hợp lệ** (`hop_le` — bốn ghế trẻ em thực sự trống ở `oms_10, 18, 37, 39`) -> **precision ước lượng = 92,3% (48/52)**; riêng toàn bộ 53 cờ mức cao không có cờ nhầm sau khi loại bỏ bẫy `"GPS tắt"`.
- **Mẫu kiểm tay ngoài cờ (mục KHÔNG bị cờ)**: đã mở kiểm tra **5 ảnh OMS** (`oms_0001.jpg`, `oms_0007.jpg`, `oms_0014.jpg`, `oms_0022.jpg`, `oms_0029.jpg`, bao gồm các ca biên: người lớn bế trẻ ở S3, trẻ trong `child_seat` ở S4, người khoanh tay ở S2, người bị che dưới cổ có `UNCERTAIN_SCOPE` ở S5), thấy **0 lỗi lọt** -> ước lượng tỷ lệ lỗi lọt trên mẫu kiểm ngoài cờ ≈ **0% (0/5)** (lưu ý cỡ mẫu 5 ảnh vẫn chưa phủ hết các lỗi hình học tinh vi).

## 3. Rủi ro đã biết (nói thật phần còn lọt)

- **Loại lỗi script không thấy được**:
  - Box `person` / `child_seat` / `item` bị lỏng nhẹ hoặc lệch biên mà vẫn đúng `seat`, hoặc bỏ sót hẳn `item` nhỏ trên sàn/ghế không có neo liên kết.
  - Landmark 50 điểm (Bài 3) lệch nhỏ dưới ngưỡng 10% bề rộng mặt nhưng vẫn nằm trong hộp mặt; mặt nạ dây an toàn cắt thiếu hoặc thừa nhẹ nhưng không chạm cổ tay pose `10/11`.
  - Nhãn `head`, `gaze` (ngoài `phone`) và mức `eye=half` không khớp nhẹ với trạng thái mắt thực tế trên video.
- **Quy tắc còn báo nhầm nhiều (và cách xử lý)**:
  - `ghe_tre_khong_tre` (cờ mức `thap`, 4/5 cờ trên `CAB-B01` là ghế trẻ em thực sự trống như `I-049`–`I-052`): do script không suy đoán bên trong `child_seat` có em bé hay không. Giải pháp: giữ mức `thap`, bắt buộc mở ảnh xác nhận thay vì tạo `person` tự động (nhờ đó vẫn bắt được ca sót thật `I-048` ở `oms_0036`).
  - `ear_vs_nhan` (`I-026`, `cab_1003` frame 154–171): khi có đốm lóa kính làm sụp 8 điểm `mattrai`, EAR mắt trái giảm còn `0.040` dù mắt vẫn mở (`matphai ~0.22`). Không được tự động đổi `eye=open` sang `closed` mà phải mở ảnh/EAR để chốt sửa điểm landmark.
  - `lech_kich_ban` (3 cờ cấp clip): báo lại các clip đã có lỗi event ở `su_kien_qua_ngan`/`frame_thieu_su_kien` (`cab_1003`, `cab_1005`, `cab_1007`), cần đối chiếu cùng nhóm cờ event để tránh sửa trùng.

## 4. Quy tắc nâng cao (+) và mẫu đối chứng

- **Danh tính nâng cao (`tuychon_danh_tinh_nang_cao`)**: bắt được tên thật chữ thường nối dấu chấm (`I-017`: `tran.thi.binh_dms03.mp4`), tọa độ không kèm chữ GPS (`I-001`: `cab_2078.mp4`), biển số xe (`I-018`: `cab_2276.mp4` `30A-512.34`), đồng thời sửa regex để **không cờ nhầm** `cab_2019.mp4` (`"GPS tắt khi thu"`).
- **MAR và kịch bản (`tuychon_dms_mar_kich_ban`)**: phát hiện đoạn ngáp bỏ sót 51 frame (`I-033`: `cab_1008` frame 125–175, MAR ~0.96 nhưng gán `talk`/`closed`) và lệch số sự kiện theo `kich_ban.csv` (`I-034`).
- **OMS nâng cao (`tuychon_oms_nang_cao`)**: bắt đúng `ghe_tre_lech` (`I-038`: ảnh 15), `belt_khong_can_cu` (`I-046`: ảnh 33), `seat_theo_hong` (`I-047`: ảnh 38), `ghe_tre_khong_tre` (`I-048`: ảnh 36), đồng thời đối chứng hợp lệ trên 4 ghế trống (`I-049`–`I-052`) và ca che chân nhưng thấy dây trên `luyen/CAB-L01` (ảnh 14).
- **Vị trí Bài 3 (`tuychon_bai3_vi_tri`)**: bắt `nhay_diem` (`I-031`: `cab_1001` 180–181), `diem_ngoai_hop` (`I-032`: `cab_1007` frame 90), và **không cờ nhầm** `thu_tu_doc` khi người ngửa đầu `head=up` ở camera táp-lô (`cab_1006` frame 122–188).

## 5. Quyết định lô: Release / Hold / Rework

- **Quyết định**: **Hold / Rework** (tạm giữ lô, **KHÔNG Release**, trả sửa toàn bộ lỗi đã xác minh trước khi chạy QC lại).
- **Lý do (dẫn mã issue)**:
  - **Vi phạm dữ liệu cá nhân & đồng ý người tham gia (Hold bắt buộc)**: 5 clip gắn phiếu đã rút `C021` (`I-006`), 2 clip real thiếu phiếu (`I-004`, `I-005`), 9 clip phiếu thiếu tick/nhân viên tick hộ (`I-007`, `I-008`), 1 clip sai người (`I-009`), và 5 ca lộ danh tính/GPS/biển số (`I-001`–`I-003`, `I-017`, `I-018`).
  - **Rò rỉ chia tập & thiếu phủ ma trận**: 3 mẫu synthetic lọt vào `test` (`I-010`–`I-012`), rò rỉ `P002` giữa train/test (`I-013`), và 3 ô `khau_trang × {dem_ir, nang_gat, ham}` thiếu so với mục tiêu (`I-014`–`I-016`, riêng `nang_gat` có 0 clip).
  - **Lỗi nhãn DMS & Bài 3 nghiêm trọng**: 15 lỗi thật từ đảo start/end, event ngắn, lệch frame-event, thiếu gaze, chồng lấn event tới đảo trái/phải, trùng `point_id`, thiếu skeleton, `occ_va_out`, nhảy điểm, điểm ngoài hộp và bỏ sót ngáp (`I-019`–`I-034`).
  - **Lỗi nhãn OMS (Bài 1, 2, 4)**: 14 lỗi thật gồm trùng ghế, trẻ ở ghế lái, thiếu thuộc tính `belt`, trẻ lệch ghế, thiếu/trùng/phủ tay ở mặt nạ dây an toàn, thiếu pose, đảo L/R pose, `occ+out`, thiếu `UNCERTAIN_SCOPE`, đoán `belt` khi che vai, lệch `seat` theo hông và sót nhãn trẻ (`I-035`–`I-048`).
- **Việc phải xong trước khi gửi khách**:
  1. Cách ly/xóa ngay 5 clip thuộc phiếu đã rút `C021` (`I-006`); tạm giữ hoặc bổ sung phiếu hợp lệ cho `I-004`, `I-005`, `I-007`–`I-009`; ẩn danh toàn bộ file/metadata ở `I-001`–`I-003`, `I-017`, `I-018`.
  2. Sửa `chia_tap.csv` để loại synthetic khỏi `test` và tách riêng `P002` (`I-010`–`I-013`); thu bổ sung hoặc thống nhất phạm vi thiếu phủ ma trận `khau_trang` (`I-014`–`I-016`).
  3. Gán/sửa lại toàn bộ nhãn DMS, landmark 50 điểm, mặt nạ dây an toàn và pose 17 điểm ở `I-019`–`I-048`.
  4. Chạy lại `python src/kiem_cabin.py lo/CAB-B01 --out ket-qua/report_CAB-B01.csv` và kiểm tra lại mẫu trước khi ra quyết định `Release`.
