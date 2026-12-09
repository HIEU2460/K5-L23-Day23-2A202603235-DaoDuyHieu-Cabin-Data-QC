"""kiem_cabin.py — script QC lô cabin, Day 23 · GĐ2 (bản học viên).

Chạy:   python src/kiem_cabin.py lo/CAB-B01 --out report.csv
Chấm thử trên lô luyện:  python src/kiem_cabin.py luyen/CAB-L01 --out r.csv
                         python src/cham_report.py r.csv luyen/dap_an_CAB-L01.csv

Mỗi dòng report là MỘT CÂU HỎI cho người kiểm, chưa phải kết luận (Day 21).
Cột report: phan, doi_tuong, vi_tri, quy_tac, muc, bai, chi_tiet
  phan      : hoso | dms | oms
  doi_tuong : hoso -> tên file / consent_id / person_id / "ma_tran"
              dms  -> mã clip        oms -> image_id
  vi_tri    : dms  -> "start-end" (frame, tính cả hai đầu), để trống nếu cấp clip
              oms  -> "ann=<id>[;<id>...]"
              hoso -> tên cột liên quan: file | ghi_chu | consent_id | split; ô ma trận: "<phu_kien>|<light>"
  muc       : cao | tb | thap

Đã có sẵn (lấy từ script trong video Day 21, 22, 23):
  hoso_danh_tinh_co_ban, hoso_thieu_phieu_co_ban, dms_bang_su_kien, oms_bai1_co_ban
Phần TODO-1 … TODO-7 là phần bắt buộc của Lab. Phần TUỲ CHỌN (+) có điểm cộng.
Được nhờ trợ lý AI viết code, nhưng: quy tắc lấy từ guideline, không để AI đoán;
chạy thử trên dòng sai cố ý và dòng đúng trước khi tin; không dán ảnh mặt vào AI.
"""
import argparse, csv, json, math, os, re, statistics
from collections import Counter, defaultdict

from cabin_chuan import (GIA_TRI, SU_KIEN, SO_FRAME_TOI_THIEU, SKELETON, EAR_DIEM, GHE,
                         THUOC_TINH_PERSON, CAP_POSE, MOC_DAU, NGUONG_POSE_VISIBLE,
                         doc_csv, ear_mat, mar, runs, doc_coco)

FLAGS = []
def flag(phan, doi_tuong, vi_tri, quy_tac, muc, bai, chi_tiet):
    FLAGS.append(dict(phan=phan, doi_tuong=str(doi_tuong), vi_tri=vi_tri, quy_tac=quy_tac,
                      muc=muc, bai=bai, chi_tiet=chi_tiet))

def gop_frame(frames, gap=1):
    """[3,4,5,9,10] -> [[3,5],[9,10]]: gộp frame liền nhau để báo theo đoạn."""
    out = []
    for f in sorted(set(frames)):
        if out and f - out[-1][1] <= gap: out[-1][1] = f
        else: out.append([f, f])
    return out

# =====================================================================
# Nạp lô — đã viết sẵn, không cần sửa
# =====================================================================
def nap_lo(lo):
    L = {}
    hd, dd, od = (os.path.join(lo, x) for x in ("hoso", "dms", "oms"))
    L["manifest"] = doc_csv(os.path.join(hd, "manifest.csv"))
    L["nguoi"] = {r["person_id"]: r for r in doc_csv(os.path.join(hd, "nguoi_tham_gia.csv"))}
    L["phieu"] = {r["consent_id"]: r for r in doc_csv(os.path.join(hd, "phieu_dong_y.csv"))}
    L["chia_tap"] = {r["file"]: r["split"] for r in doc_csv(os.path.join(hd, "chia_tap.csv"))}
    L["kich_ban"] = {r["scenario"]: r for r in doc_csv(os.path.join(hd, "kich_ban.csv"))}
    L["muc_tieu"] = json.load(open(os.path.join(hd, "muc_tieu.json"), encoding="utf-8"))
    # DMS
    L["frames"] = defaultdict(list)                    # clip -> list dòng frames.csv (đã sắp theo frame)
    for r in doc_csv(os.path.join(dd, "frames.csv")):
        L["frames"][r["clip"]].append(r)
    for c in L["frames"]:
        L["frames"][c].sort(key=lambda r: int(r["frame"]))
    L["events"] = defaultdict(list)                    # clip -> list dòng events.csv
    for r in doc_csv(os.path.join(dd, "events.csv")):
        L["events"][r["clip"]].append(r)
    L["diem"] = defaultdict(list)                      # (clip, frame) -> list dòng face_points.csv
    with open(os.path.join(dd, "face_points.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            L["diem"][(r["clip"], int(r["frame"]))].append(r)
    # OMS
    L["coco"], L["ten_lop"] = doc_coco(os.path.join(od, "instances_default.json"))
    L["anh"] = defaultdict(list)                       # image_id -> list annotation
    for a in L["coco"]["annotations"]:
        L["anh"][a["image_id"]].append(a)
    L["pose"] = defaultdict(dict)                      # person_ann_id -> {point: dòng pose_points.csv}
    for r in doc_csv(os.path.join(od, "pose_points.csv")):
        L["pose"][int(r["person_ann_id"])][int(r["point"])] = r
    L["vung_ghe"] = json.load(open(os.path.join(od, "so_do_ghe.json"), encoding="utf-8"))["vung"]
    return L

def diem_dung_duoc(L, clip, frame):
    """dict point_id -> (x, y) cho các điểm có toạ độ và không Outside."""
    return {int(p["point_id"]): (float(p["x"]), float(p["y"]))
            for p in L["diem"][(clip, frame)] if p["x"] != "" and p["outside"] == "0"}

# =====================================================================
# ĐÃ CÓ SẴN — bản cơ bản theo video
# =====================================================================
def hoso_danh_tinh_co_ban(L):
    """Video Day 23 · chặng 2: check_danh_tinh.py. Chỉ bắt dạng Ho_Ten và chữ GPS."""
    bt = re.compile(r"[A-Z][a-z]+_[A-Z][a-z]+|GPS|gps")
    for r in L["manifest"]:
        if bt.search(r["file"] + " " + r["ghi_chu"]):
            flag("hoso", r["file"], "file+ghi_chu", "danh_tinh", "cao", "Ô 2", "DANH TINH")

def hoso_thieu_phieu_co_ban(L):
    """Video: ai chưa có mã phiếu thì in THIEU PHIEU. (Bản này còn ngây thơ — xem TODO-1.)"""
    for r in L["manifest"]:
        if not r["consent_id"]:
            flag("hoso", r["file"], "consent_id", "thieu_phieu", "cao", "Ô 2", "THIEU PHIEU")

def dms_bang_su_kien(L):
    """Video Day 21 · chặng 5: check_events.py (đã sửa: nhắm mắt <= 15 frame là quá ngắn)."""
    for clip, evs in L["events"].items():
        for e in evs:
            s, t, ten = int(e["start"]), int(e["end"]), e["event"]
            if t < s:
                flag("dms", clip, f"{t}-{s}", "end_nho_hon_start", "cao", "DMS", f"dòng {e['row']}: end < start")
                continue
            if t - s + 1 < SO_FRAME_TOI_THIEU.get(ten, 1):
                flag("dms", clip, f"{s}-{t}", "su_kien_qua_ngan", "cao", "DMS", f"dòng {e['row']}: {ten} {t-s+1} frame")

def oms_bai1_co_ban(L):
    """Video Day 22 (kiem_oms.py) + Day 23 (check_oms.py đã sửa: chỉ đếm person, trừ 1 người lớn + 1 trẻ)."""
    ten = L["ten_lop"]
    for img, anns in L["anh"].items():
        ghe = defaultdict(list)
        for a in anns:
            if ten[a["category_id"]] != "person":
                continue
            at = a.get("attributes", {})
            thieu = [k for k in ("seat", "age", "belt") if not at.get(k)]
            if thieu:
                flag("oms", img, f"ann={a['id']}", "thieu_thuoc_tinh", "cao", "Bài 1", "THIEU " + ",".join(thieu))
            if at.get("age") == "child" and at.get("seat") == "S1":
                flag("oms", img, f"ann={a['id']}", "tre_ghe_lai", "cao", "Bài 1", "TRE O GHE LAI")
            if at.get("seat"):
                ghe[at["seat"]].append(a)
        for s, ps in ghe.items():
            tuoi = [p.get("attributes", {}).get("age") or "chua_gan" for p in ps]
            if len(ps) > 1 and not (len(ps) == 2 and {"adult", "child"} == set(tuoi)):
                flag("oms", img, "ann=" + ";".join(str(p["id"]) for p in ps), "trung_ghe", "cao", "Bài 1", f"ghế {s}: {tuoi}")

# =====================================================================
# TODO — BẮT BUỘC
# =====================================================================
def todo1_hoso_phieu(L):
    """TODO-1 (Ô 2). Thay hoso_thieu_phieu_co_ban bằng kiểm phiếu thật sự:
    - chỉ clip source=real mới cần phiếu (synthetic không có người thật);
    - consent_id phải có trong phieu_dong_y.csv và đúng person_id của clip;
    - phiếu hợp lệ: đủ 6 ô tick (muc_dich, du_lieu, thoi_han, rut_lai, lien_he, don_vi),
      nguoi_tick = nguoi_tham_gia (tự nguyện), trang_thai khác da_rut.
    Gợi ý: báo theo từng file của manifest, doi_tuong = tên file.
    """
    cac_o_tick = ("muc_dich", "du_lieu", "thoi_han", "rut_lai", "lien_he", "don_vi")
    for clip in L["manifest"]:
        # Dữ liệu synthetic không đại diện cho người tham gia thật nên không cần phiếu.
        if clip.get("source", "").strip().lower() != "real":
            continue

        consent_id = clip.get("consent_id", "").strip()
        if not consent_id:
            flag("hoso", clip["file"], "consent_id", "thieu_phieu", "cao", "Ô 2",
                 "Clip real chưa có mã phiếu đồng ý")
            continue

        phieu = L["phieu"].get(consent_id)
        if phieu is None:
            flag("hoso", clip["file"], "consent_id", "phieu_khong_ton_tai", "cao", "Ô 2",
                 f"Không tìm thấy consent_id={consent_id} trong phieu_dong_y.csv")
            continue

        loi = []
        if phieu.get("person_id", "").strip() != clip.get("person_id", "").strip():
            loi.append("sai người tham gia")

        thieu_o = [cot for cot in cac_o_tick if phieu.get(cot, "").strip() != "1"]
        if thieu_o:
            loi.append("ô tick thiếu/chưa hợp lệ: " + ", ".join(thieu_o))

        if phieu.get("nguoi_tick", "").strip() != "nguoi_tham_gia":
            loi.append("người tick không phải người tham gia")

        if phieu.get("trang_thai", "").strip().lower() != "hieu_luc":
            loi.append("phiếu đã rút hoặc trạng thái không hợp lệ")

        if loi:
            # Có thể ghi nhiều nguyên nhân trên cùng một cờ; mã rule vẫn là mã QC chuẩn.
            if phieu.get("person_id", "").strip() != clip.get("person_id", "").strip():
                flag("hoso", clip["file"], "consent_id", "phieu_sai_nguoi", "cao", "Ô 2",
                     f"consent_id={consent_id}: phiếu thuộc person_id={phieu.get('person_id', '')}, "
                     f"clip thuộc person_id={clip.get('person_id', '')}")
            if thieu_o or phieu.get("nguoi_tick", "").strip() != "nguoi_tham_gia" or \
                    phieu.get("trang_thai", "").strip().lower() != "hieu_luc":
                flag("hoso", clip["file"], "consent_id", "phieu_khong_hop_le", "cao", "Ô 2",
                     f"consent_id={consent_id}: " + "; ".join(loi))

def todo2_hoso_chia_tap_ma_tran(L):
    """TODO-2 (Ô 1, Ô 3).
    a) chia_tap.csv: synthetic không được nằm ở test; một person_id không được có clip ở cả train và test
       (báo doi_tuong = person_id).
    b) Ma trận phủ: đếm clip THẬT theo (phu_kien của người, light). Phụ kiện lấy từ nguoi_tham_gia.csv
       qua person_id. Ô nào < muc_tieu.json["muc_tieu_moi_o"] -> flag("hoso", "ma_tran", "kinh|ham", "o_thieu", ...).
    """
    # Chia tập: báo synthetic ở test và người có dữ liệu ở cả train lẫn test.
    tap_theo_nguoi = defaultdict(set)
    for r in L["manifest"]:
        split = L["chia_tap"].get(r["file"], "").strip().lower()
        if r.get("source", "").strip().lower() == "synth" and split == "test":
            flag("hoso", r["file"], "split", "synth_trong_test", "cao", "Ô 1",
                 "Dữ liệu synthetic được đưa vào tập test")
        person_id = r.get("person_id", "").strip()
        if person_id and split in {"train", "test"}:
            tap_theo_nguoi[person_id].add(split)
    for person_id, splits in tap_theo_nguoi.items():
        if {"train", "test"}.issubset(splits):
            flag("hoso", person_id, "split", "ro_ri_nguoi", "cao", "Ô 1",
                 "Cùng person_id xuất hiện trong cả train và test")

    # Ma trận chỉ đếm clip real; mỗi clip là một đơn vị, không đếm theo số frame.
    dem = Counter()
    for r in L["manifest"]:
        if r.get("source", "").strip().lower() != "real":
            continue
        person = L["nguoi"].get(r.get("person_id", ""), {})
        phu_kien = person.get("phu_kien", "").strip()
        light = r.get("light", "").strip()
        if phu_kien and light:
            dem[(phu_kien, light)] += 1

    muc_tieu = L["muc_tieu"]
    nguong = int(muc_tieu["muc_tieu_moi_o"])
    for phu_kien in muc_tieu["hang"]:
        for light in muc_tieu["cot"]:
            if dem[(phu_kien, light)] < nguong:
                flag("hoso", "ma_tran", f"{phu_kien}|{light}", "o_thieu", "tb", "Ô 3",
                     f"Có {dem[(phu_kien, light)]} clip real; mục tiêu tối thiểu {nguong}")

def todo3_dms_su_kien_vs_frame(L):
    """TODO-3 (DMS). Đối chiếu hai chiều giữa events.csv và nhãn từng frame:
    a) trong một sự kiện eyes_closed không được có frame eye=open; sự kiện yawn/phone phải có
       ít nhất một nửa số frame mouth=yawn / gaze=phone;
    b) đoạn eye=closed liên tục >= 16 frame, mouth=yawn >= 30, gaze=phone >= 30 mà không có
       sự kiện cùng loại phủ ít nhất một nửa -> thiếu sự kiện.
    Hàm runs() trong cabin_chuan trả về các đoạn liên tiếp.
    Sau giờ thực hành, bổ sung nhãn frame ngoài GIA_TRI và hai sự kiện cùng loại chồng nhau.
    Dùng các mã quy tắc trong bảng mã QC để report được chấm đúng loại lỗi.
    """
    cau_hinh = {
        "eyes_closed": ("eye", "closed", 16),
        "yawn": ("mouth", "yawn", 30),
        "phone": ("gaze", "phone", 30),
    }

    for clip, frames in L["frames"].items():
        frames = sorted(frames, key=lambda r: int(r["frame"]))
        frame_ids = [int(r["frame"]) for r in frames]
        by_id = {int(r["frame"]): r for r in frames}

        # Nhãn frame phải thuộc tập giá trị cho phép trong guideline.
        for r in frames:
            frame_id = int(r["frame"])
            for cot, allowed in GIA_TRI.items():
                if r.get(cot, "") not in allowed:
                    flag("dms", clip, str(frame_id), "gia_tri_khong_hop_le", "cao", "DMS",
                         f"frame {frame_id}: {cot}={r.get(cot, '')!r}, giá trị hợp lệ: {allowed}")

        events = sorted(L["events"].get(clip, []), key=lambda e: (int(e["start"]), int(e["end"])))
        event_lech = set()
        # Event phải khớp nhãn frame trong chính khoảng được khai báo.
        for e in events:
            event = e.get("event", "")
            if event not in cau_hinh:
                flag("dms", clip, f"{e['start']}-{e['end']}", "gia_tri_khong_hop_le", "cao", "DMS",
                     f"dòng event {e.get('row', '?')}: event={event!r} không hợp lệ")
                continue
            cot, value, _ = cau_hinh[event]
            start, end = int(e["start"]), int(e["end"])
            if end < start:
                if event in cau_hinh:
                    # Lỗi đảo start/end đã được checker cơ bản báo; tránh báo thêm cùng event
                    # như một trường hợp thiếu event trong phần đối chiếu frame.
                    event_lech.add(event)
                continue  # Checker cơ bản đã báo end_nho_hon_start.
            ids = [i for i in frame_ids if start <= i <= end]
            if not ids:
                continue
            if event == "eyes_closed" and end - start + 1 < cau_hinh[event][2]:
                # Đoạn nhắm mắt dưới ngưỡng sự kiện đã được checker cơ bản gắn cờ là quá ngắn;
                # không coi một frame chớp mắt/open ở ranh giới là lỗi lệch nhãn riêng.
                continue
            matched = sum(by_id[i].get(cot) == value for i in ids)
            mismatch = (event == "eyes_closed" and any(by_id[i].get("eye") == "open" for i in ids)) or \
                       (event != "eyes_closed" and matched < (len(ids) + 1) // 2)
            if mismatch:
                event_lech.add(event)
                if event == "eyes_closed":
                    # Định vị phần nhãn open nằm sai bên trong event, thay vì gắn cờ cả event.
                    sai_ids = [i for i in ids if by_id[i].get("eye") == "open"]
                    for a, b in gop_frame(sai_ids):
                        flag("dms", clip, f"{a}-{b}", "su_kien_vs_frame", "cao", "DMS",
                             f"dòng event {e.get('row', '?')}: eyes_closed nhưng eye=open tại {a}-{b}")
                else:
                    flag("dms", clip, f"{start}-{end}", "su_kien_vs_frame", "cao", "DMS",
                         f"dòng event {e.get('row', '?')}: {event}, {matched}/{len(ids)} frame khớp {cot}={value}")

        # Hai event cùng loại không nên chồng lấn.
        for i, e1 in enumerate(events):
            if e1.get("event") not in cau_hinh:
                continue
            s1, t1 = int(e1["start"]), int(e1["end"])
            if t1 < s1:
                continue
            for e2 in events[i + 1:]:
                if e2.get("event") != e1.get("event"):
                    continue
                s2, t2 = int(e2["start"]), int(e2["end"])
                if t2 >= s2 and max(s1, s2) <= min(t1, t2):
                    flag("dms", clip, f"{max(s1, s2)}-{min(t1, t2)}", "chong_lan", "cao", "DMS",
                         f"Hai event {e1['event']} chồng lấn (dòng {e1.get('row', '?')} và {e2.get('row', '?')})")

        # Nhãn kéo dài nhưng không có event tương ứng là ứng viên thiếu event.
        for event, (cot, value, min_len) in cau_hinh.items():
            # Nếu event cùng loại đã được báo lệch trong clip này, tính đó là một lỗi căn chỉnh
            # event/nhãn để tránh đếm thêm chính đoạn tương ứng như một lỗi thiếu event riêng.
            if event in event_lech:
                continue
            mask = [by_id[i].get(cot) == value for i in frame_ids]
            for a, b in runs(mask):
                if b - a + 1 < min_len:
                    continue
                start, end = frame_ids[a], frame_ids[b]
                length = end - start + 1
                covered = sum(
                    any(e.get("event") == event and int(e["end"]) >= int(e["start"])
                        and int(e["start"]) <= frame_id <= int(e["end"])
                        for e in events)
                    for frame_id in frame_ids[a:b + 1]
                )
                if covered * 2 < length:
                    flag("dms", clip, f"{start}-{end}", "frame_thieu_su_kien", "cao", "DMS",
                         f"{cot}={value} liên tục {length} frame; event {event} chỉ phủ {covered}/{length}")

def todo4_dms_ear(L):
    """TODO-4 (DMS × Bài 3). EAR đối chiếu nhãn eye — NGƯỠNG THEO TỪNG CLIP.
    - EAR mỗi mắt: ear_mat(diem, "mattrai") / ear_mat(diem, "matphai") (6 trên 8 điểm, xem cabin_chuan).
    - Mức "mắt mở" của clip = trung vị EAR ở các frame eye=open của chính clip đó.
    - Cờ đoạn >= 5 frame: eye=open mà EAR < 45% mức mở (mỗi mắt xét riêng).
    Đừng dùng một ngưỡng chung 0,2 cho mọi người: thử rồi xem clip đeo kính trong lô luyện.
    Mỗi cờ là câu hỏi: nhãn sai (mắt nhắm thật) hay điểm Bài 3 sai (lóa kính)? -> mở video.
    """
    for clip, frames in L["frames"].items():
        frames = sorted(frames, key=lambda r: int(r["frame"]))
        frame_ids = [int(r["frame"]) for r in frames]
        ears = {"mattrai": {}, "matphai": {}}

        # EAR tham chiếu được tính từ các frame được gán eye=open của chính clip.
        for mat in ears:
            for r in frames:
                frame_id = int(r["frame"])
                points = diem_dung_duoc(L, clip, frame_id)
                value = ear_mat(points, mat)
                if value is not None:
                    ears[mat][frame_id] = value

        suspicious_by_eye = {}
        baseline_by_eye = {}
        for mat, eye_side in (("mattrai", "trái ảnh"), ("matphai", "phải ảnh")):
            ear_open = [ears[mat][int(r["frame"])] for r in frames
                        if r.get("eye") == "open" and int(r["frame"]) in ears[mat]]
            if not ear_open:
                continue
            baseline = statistics.median(ear_open)
            if baseline <= 0:
                continue
            baseline_by_eye[mat] = baseline

            suspicious = []
            for r in frames:
                frame_id = int(r["frame"])
                value = ears[mat].get(frame_id)
                if r.get("eye") == "open" and value is not None and value < 0.45 * baseline:
                    suspicious.append(frame_id)
            suspicious_by_eye[mat] = set(suspicious)

        # Gộp hai mắt vào cùng một cờ nếu bất thường nằm trên cùng đoạn.
        suspicious_union = set().union(*suspicious_by_eye.values()) if suspicious_by_eye else set()
        for start, end in gop_frame(suspicious_union):
            if end - start + 1 < 5:
                continue
            chi_tiet_mat = []
            for mat, eye_side in (("mattrai", "trái ảnh"), ("matphai", "phải ảnh")):
                anomaly_frames = [i for i in range(start, end + 1)
                                  if i in suspicious_by_eye.get(mat, set())]
                if anomaly_frames:
                    values = [ears[mat][i] for i in anomaly_frames]
                    chi_tiet_mat.append(
                        f"{eye_side} median={baseline_by_eye[mat]:.3f}, "
                        f"EAR bất thường mean={statistics.mean(values):.3f}"
                    )
            flag("dms", clip, f"{start}-{end}", "ear_vs_nhan", "tb", "DMS × Bài 3",
                 "Nhãn eye=open nhưng EAR dưới 45% median mắt mở của clip (" + "; ".join(chi_tiet_mat) + "); "
                 "cần xem video")

def todo5_bai3_cau_truc(L):
    """TODO-5 (Bài 3, Facial Landmark 50). Với mỗi (clip, frame):
    - Point ID lặp trong group; skeleton thiếu hẳn (mọi điểm của skeleton không có dòng nào);
    - điểm vừa occluded=1 vừa outside=1;
    - trái/phải THEO ẢNH: trung bình x của mattrai (14–21) phải nhỏ hơn matphai (22–29);
      longmaytrai (0–4) nhỏ hơn longmayphai (5–9).
    Gộp các frame liền nhau bằng gop_frame() để báo theo đoạn.
    """
    pass

def todo6_bai2_mat_na(L):
    """TODO-6 (Bài 2, mặt nạ dây an toàn; category 'seatbelt', attributes part/seat).
    - person belt=fastened mà ghế đó không có mặt nạ part=diagonal;
    - cổ tay (pose 10, 11) Visible nằm trong mặt nạ dây chéo -> mặt nạ phủ tay (chỉ tô pixel nhìn thấy);
    - hai mặt nạ trùng nhau > 30% diện tích mặt nạ nhỏ hơn.
    Gợi ý: vẽ polygon ra ảnh nhị phân bằng PIL.ImageDraw.polygon rồi so pixel (numpy).
    """
    pass

def todo7_bai4_pose(L):
    """TODO-7 (Bài 4, pose 17 điểm, L = trái ảnh = số lẻ).
    - person không có skeleton nào;
    - điểm vừa occluded=1 vừa outside=1;
    - dưới 6 điểm Visible mà scope khác UNCERTAIN_SCOPE (khi còn mốc đầu 1–5);
    - L/R theo ảnh: x(7) < x(6) và x(13) < x(12). KHÔNG kiểm cổ tay: khoanh tay là hợp lệ.
    """
    pass

# =====================================================================
# TUỲ CHỌN (+)
# =====================================================================
def tuychon_danh_tinh_nang_cao(L):
    """(+) Bắt cả 'tran.thi.binh_...' (họ phổ biến, chữ thường), toạ độ không có chữ GPS,
    biển số kiểu 30A-512.34. Và đừng cờ 'GPS tắt' — không có toạ độ thì không lộ vị trí."""
    pass

def tuychon_dms_mar_kich_ban(L):
    """(+) MAR (môi trong 42/46, 44/48) cao >= 10 frame mà mouth không phải yawn; số sự kiện
    theo kich_ban.csv (cột su_kien_ky_vong) khác số sự kiện đã gán -> cờ cấp clip (vi_tri trống)."""
    pass

def tuychon_oms_nang_cao(L):
    """(+) seat theo hông (trung điểm pose 12–13 nằm trong vùng ghế nào, so_do_ghe.json);
    belt=fastened mà hai vai không Visible; person nằm trong box child_seat nhưng khác seat;
    child_seat không có trẻ -> ứng viên 'ghế trống hay thiếu nhãn trẻ' (mức thấp, phải mở ảnh)."""
    pass

def tuychon_bai3_vi_tri(L):
    """(+) điểm ngoài hộp mặt; skeleton nhảy > 10% bề rộng mặt giữa hai frame;
    thứ tự dọc mắt < mũi < miệng (mức thấp: mặt ngửa với camera táp-lô là hợp lệ)."""
    pass

# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lo"); ap.add_argument("--out", default="report.csv")
    a = ap.parse_args()
    L = nap_lo(a.lo)
    for fn in (hoso_danh_tinh_co_ban, dms_bang_su_kien, oms_bai1_co_ban,
               todo1_hoso_phieu, todo2_hoso_chia_tap_ma_tran, todo3_dms_su_kien_vs_frame, todo4_dms_ear,
               todo5_bai3_cau_truc, todo6_bai2_mat_na, todo7_bai4_pose,
               tuychon_danh_tinh_nang_cao, tuychon_dms_mar_kich_ban, tuychon_oms_nang_cao, tuychon_bai3_vi_tri):
        fn(L)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["phan", "doi_tuong", "vi_tri", "quy_tac", "muc", "bai", "chi_tiet"])
        w.writeheader(); w.writerows(FLAGS)
    c = Counter((x["phan"], x["quy_tac"]) for x in FLAGS)
    print(f"{len(FLAGS)} cờ -> {a.out}")
    for (p, q), n in sorted(c.items()):
        print(f"  {p:5s} {q:22s} {n}")

if __name__ == "__main__":
    main()
