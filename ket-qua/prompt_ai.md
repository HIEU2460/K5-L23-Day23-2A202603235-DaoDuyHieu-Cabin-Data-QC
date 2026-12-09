# Quy tắc QC nhờ trợ lý AI viết — Bài 4: Human Pose 17 điểm (TODO-7) & Rà soát biên độ lỗi

## Prompt 4 phần gửi trợ lý AI

> Lưu ý bảo mật: chỉ cung cấp schema, hằng số guideline và vài dòng tọa độ giả danh hóa; **không dán ảnh mặt người hay video** vào trợ lý AI.

### 1. Dữ liệu vào
- `oms/instances_default.json` (COCO 1.0): các annotation `category = "person"` theo từng `image_id` (`id`, `attributes.seat`, `attributes.belt`).
- `oms/pose_points.csv`: nối theo `person_ann_id`, các cột `image_id, person_ann_id, point, x, y, occluded, outside, scope` (`point` đánh số `1..17`; `x, y` là tọa độ pixel trên ảnh; `occluded` và `outside` nhận `"0"` hoặc `"1"`; `scope` rỗng hoặc `"UNCERTAIN_SCOPE"`).
- Hằng số từ `src/cabin_chuan.py`: `MOC_DAU = [1, 2, 3, 4, 5]`, `NGUONG_POSE_VISIBLE = 6`; điểm Visible là điểm có `x != ""`, `occluded == "0"` và `outside == "0"`.

### 2. Quy tắc (bám sát guideline Day 22 · Bài 4)
Với mỗi `person` trong `instances_default.json`:
1. **`thieu_pose`**: `person` không có bất kỳ dòng nào trong `pose_points.csv` → gắn cờ mức `cao`.
2. **`pose_occ_out`**: có điểm nào đó vừa `occluded == "1"` vừa `outside == "1"` → gắn cờ mức `cao`.
3. **`pose_thieu_scope`**: số điểm Visible `< 6`, **vẫn còn ít nhất một mốc đầu (`1..5`) có tọa độ hợp lệ (`x != ""` và `outside == "0"`)**, và `scope != "UNCERTAIN_SCOPE"` → gắn cờ mức `cao`.
4. **`pose_dao_lr`**: L = trái ảnh = số lẻ (`7` vai trái, `13` hông trái); R = phải ảnh = số chẵn (`6` vai phải, `12` hông phải). Khi cả hai điểm của cặp đều có `x != ""` và `outside == "0"`, phải thỏa `x(7) < x(6)` và `x(13) < x(12)`. **Không kiểm tra cổ tay (`10, 11`)** vì người ngồi khoanh tay là hợp lệ.

### 3. Kết quả ra
Ghi vào danh sách cờ để xuất ra `ket-qua/report_CAB-B01.csv` với 7 cột:
`phan="oms"`, `doi_tuong=str(image_id)`, `vi_tri=f"ann={person_id}"`, `quy_tac`, `muc="cao"`, `bai="Bài 4"`, `chi_tiet`.

### 4. Ràng buộc
- Chỉ dùng thư viện chuẩn Python (`csv`, `json`, `collections`), giữ hàm chính ngắn gọn rõ ràng, không đọc ảnh hay video.
- Chạy kiểm chứng bằng `unittest` trên bộ 5 ca sai cố ý và 5 ca đúng trước khi tích hợp.

---

## Thử trước khi tin (`tests/test_qc.py` · `RulesAndAIPromptTest`)

### Bộ thử 1 — 5 ca SAI cố ý (kỳ vọng 5 cờ, thực tế 5 cờ)

| STT | Mô tả ca sai giả danh (`ann`) | Mã quy tắc kỳ vọng | Kết quả thực tế |
| --- | --- | --- | --- |
| 1 | `ann=101`: `person` không có dòng pose nào | `thieu_pose` | Ra cờ `thieu_pose` |
| 2 | `ann=102`: đủ 6 điểm Visible nhưng điểm `14` có `occluded=1, outside=1` | `pose_occ_out` | Ra cờ `pose_occ_out` |
| 3 | `ann=103`: chỉ 5 điểm Visible, có mốc đầu `1`, `scope=""` | `pose_thieu_scope` | Ra cờ `pose_thieu_scope` |
| 4 | `ann=104`: vai bị đảo theo ảnh `x(7)=550 >= x(6)=450` | `pose_dao_lr` | Ra cờ `pose_dao_lr` |
| 5 | `ann=105`: hông bị đảo theo ảnh `x(13)=540 >= x(12)=460` | `pose_dao_lr` | Ra cờ `pose_dao_lr` |

### Bộ thử 2 — 5 ca ĐÚNG đối chứng (kỳ vọng 0 cờ, thực tế 0 cờ)

| STT | Mô tả ca đúng giả danh (`ann`) | Kỳ vọng | Kết quả thực tế |
| --- | --- | --- | --- |
| 1 | `ann=201`: pose đầy đủ hợp lệ, `x(7)<x(6)` và `x(13)<x(12)` | 0 cờ | 0 cờ |
| 2 | `ann=202`: người khoanh tay (`x(11)=570 > x(10)=430`), vai & hông đúng L/R | 0 cờ | 0 cờ |
| 3 | `ann=203`: chỉ 3 điểm Visible có mốc đầu nhưng đã gán `scope="UNCERTAIN_SCOPE"` | 0 cờ | 0 cờ |
| 4 | `ann=204`: 4 điểm Visible nhưng không còn mốc đầu `1..5` (chỉ còn thân dưới) | 0 cờ | 0 cờ |
| 5 | `ann=205`: cổ chân `16, 17` có `outside=1, occluded=0` và `x=""` | 0 cờ | 0 cờ |

- **Lệnh kiểm chứng**: `python3 -m unittest discover -s tests -v` (`test_ai_pose_rule_five_bad_cases_produce_five_flags` và `test_ai_pose_rule_five_valid_cases_produce_zero_flags` đều **PASS**; toàn bộ 11/11 test PASS).
- **Đối chứng trên lô luyện (`luyen/CAB-L01`)**: bắt trọn 2/2 lỗi pose (`CAB-L01-023`, `CAB-L01-025`) và **0 cờ nhầm** ở ca khoanh tay hợp lệ (`CAB-L01-024`) cũng như ca có `UNCERTAIN_SCOPE` trên `lo/CAB-B01` (ảnh 29, `ann=198`).

---

## Những chỗ đã rà soát và sửa lại từ code AI gợi ý

1. **Điều kiện `pose_thieu_scope`**: code gợi ý ban đầu chỉ kiểm `vis < 6 and scope != "UNCERTAIN_SCOPE"`, dễ cờ nhầm khi cả phần đầu đã khuất (`MOC_DAU` đều `outside=1` hoặc rỗng). Đã sửa thêm điều kiện `has_head` đúng theo docstring `TODO-7`.
2. **Tránh trùng lặp lỗi giữa `TODO-6` (`thieu_mat_na`) và OMS nâng cao**: khi kiểm `thieu_mat_na`, AI mặc định cờ mọi `person` có `belt=fastened` mà ghế đó không có mặt nạ `diagonal`. Khi ghép với bộ kiểm nâng cao, đã loại trừ 2 ca thuộc quy tắc riêng: (a) hai vai `6, 7` đều không Visible (`belt_khong_can_cu`, ảnh 33 `ann=219`), và (b) người ngồi lệch sang ghế khác nơi đã có mặt nạ `diagonal` theo vị trí hông (`seat_theo_hong`, ảnh 38 `ann=246`).
3. **Sửa cờ nhầm `"GPS tắt"` ở Hồ sơ và `thu_tu_doc` khi `head=up` ở Bài 3**:
   - Đổi regex `GPS|gps` thành kiểm tra từ khóa `gps` kèm chuỗi số tọa độ (`danh_tinh_gps`), giúp loại bỏ cờ nhầm ở `cab_2019.mp4` (`"GPS tắt khi thu"` — đã kiểm chứng qua `test_identity_rules_skip_gps_off_and_catch_advanced_patterns`).
   - Bỏ qua kiểm tra `thu_tu_doc` (mắt < mũi < miệng) ở các frame `head="up"` vì camera táp-lô khi người ngửa đầu làm mắt có thể thấp hơn mũi một cách hợp lệ (`cab_1006` frame 122–188).
