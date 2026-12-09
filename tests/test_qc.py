"""Tests for the Day 23 grading and viewer regressions."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cham_report as grade
import kiem_cabin as qc
import xem


class GradingTest(unittest.TestCase):
    def setUp(self):
        self.truth = [
            {"ma": "a", "phan": "dms", "doi_tuong": "test", "vi_tri": "12-16",
             "loai": "nhan_mat_sai", "la_loi": "1", "mo_ta": "test"},
            {"ma": "b", "phan": "dms", "doi_tuong": "test", "vi_tri": "13-18",
             "loai": "trung_point_id", "la_loi": "1", "mo_ta": "test"},
        ]

    def flag(self, rule, position="14"):
        return {"phan": "dms", "doi_tuong": "test", "vi_tri": position, "quy_tac": rule}

    def test_overlapping_location_does_not_match_other_type(self):
        result = grade.cham([self.flag("unknown")], self.truth)
        self.assertFalse(result[2])
        self.assertEqual(result[5][grade.BAT_BUOC], 1)
        result = grade.cham([self.flag("ear_vs_nhan")], self.truth)
        self.assertEqual(result[4][grade.BAT_BUOC], 1)

    def test_duplicate_and_clip_warning_do_not_increase_recall(self):
        result = grade.cham([self.flag("ear_vs_nhan"), self.flag("ear_vs_nhan"), self.flag("ear_vs_nhan", "")],
                            self.truth)
        self.assertEqual(result[4][grade.BAT_BUOC], 1)
        self.assertEqual(result[5][grade.BAT_BUOC], 1)
        self.assertEqual(result[-1], 1)

    def test_optional_false_positive_does_not_lower_required_precision(self):
        result = grade.cham([self.flag("ear_vs_nhan"), {"phan": "oms", "doi_tuong": "99", "vi_tri": "ann=99", "quy_tac": "ghe_tre_khong_tre"},
                             self.flag("mar_vs_nhan", "99")], self.truth)
        self.assertEqual(result[5][grade.BAT_BUOC], 0)
        self.assertEqual(result[5][grade.DIEM_CONG], 2)

    def test_csv_bom_and_invalid_position(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "report.csv"
            with file.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(grade.COT_REPORT))
                writer.writeheader()
                writer.writerow(self.flag("ear_vs_nhan"))
            self.assertEqual(grade.doc_bang(file, grade.COT_REPORT), [self.flag("ear_vs_nhan")])
            file.write_text("phan,doi_tuong,vi_tri,quy_tac\ndms,test,bad,ear_vs_nhan\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "khoảng a-b"):
                grade.doc_bang(file, grade.COT_REPORT)

    def test_report_comparison_ignores_order_and_preserves_counts_and_evidence(self):
        a = {**self.flag("ear_vs_nhan"), "muc": "cao", "bai": "Day 23", "chi_tiet": "a"}
        b = {**a, "vi_tri": "16"}
        self.assertEqual(grade.doi_chieu_report([a, b], [b, a]), (0, 0))
        self.assertEqual(grade.doi_chieu_report([a, b], [a, a]), (1, 1))
        self.assertEqual(grade.doi_chieu_report([a], [{**a, "muc": "tb"}]), (1, 1))

    def test_thresholds_are_closed_at_lower_bound(self):
        for recall, precision, points in ((.85, .75, 40), (.7, .6, 28), (.5, .4, 15), (.499, .399, 0)):
            self.assertEqual(grade.diem_script(recall, precision), points)


class StudentToolsTest(unittest.TestCase):
    def test_missing_all_landmarks_flags_skeleton_for_frame(self):
        from collections import defaultdict
        L = {"frames": {"clip": [{"frame": "7"}]}, "diem": defaultdict(list)}
        with patch.object(qc, "FLAGS", []):
            qc.todo5_bai3_cau_truc(L)
            self.assertEqual([(f["quy_tac"], f["vi_tri"]) for f in qc.FLAGS],
                             [("thieu_skeleton", "7-7")])

    def test_missing_age_can_be_reported_alongside_duplicate_seat(self):
        with patch.object(qc, "FLAGS", []):
            qc.oms_bai1_co_ban({"ten_lop": {1: "person"}, "anh": {1: [
                {"id": 1, "category_id": 1, "attributes": {"seat": "S1", "belt": "fastened"}},
                {"id": 2, "category_id": 1, "attributes": {"seat": "S1", "age": "adult", "belt": "fastened"}},
            ]}})
            self.assertEqual({flag["quy_tac"] for flag in qc.FLAGS}, {"thieu_thuoc_tinh", "trung_ghe"})

    def test_ffmpeg_no_output_is_an_error(self):
        with patch.dict(sys.modules, {"cv2": None}), patch.object(
            xem.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        ):
            with self.assertRaisesRegex(ValueError, "Không đọc được frame 9999"):
                xem.doc_frame("test.mp4", 9999)


def _make_pose(points, scope=""):
    return {
        pt: {
            "point": str(pt),
            "x": "" if x is None else str(x),
            "y": "" if y is None else str(y),
            "occluded": str(occ),
            "outside": str(out),
            "scope": scope,
        }
        for pt, (x, y, occ, out) in points.items()
    }


class RulesAndAIPromptTest(unittest.TestCase):
    def test_ai_pose_rule_five_bad_cases_produce_five_flags(self):
        # 5 ca SAI cố ý cho todo7_bai4_pose:
        # 1) person không có pose skeleton
        # 2) điểm vừa occluded=1 vừa outside=1
        # 3) dưới 6 điểm Visible (có mốc đầu) nhưng thiếu UNCERTAIN_SCOPE
        # 4) đảo L/R vai theo ảnh: x(7) >= x(6)
        # 5) đảo L/R hông theo ảnh: x(13) >= x(12)
        L = {
            "ten_lop": {1: "person"},
            "anh": {
                1: [{"id": 101, "category_id": 1, "attributes": {"seat": "S1"}}],
                2: [{"id": 102, "category_id": 1, "attributes": {"seat": "S1"}}],
                3: [{"id": 103, "category_id": 1, "attributes": {"seat": "S1"}}],
                4: [{"id": 104, "category_id": 1, "attributes": {"seat": "S1"}}],
                5: [{"id": 105, "category_id": 1, "attributes": {"seat": "S1"}}],
            },
            "pose": {
                102: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0),
                                 12: (540, 400, 0, 0), 13: (460, 400, 0, 0), 14: (540, 500, 1, 1), 15: (460, 500, 0, 0)}),
                103: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0),
                                 12: (540, 400, 0, 0), 13: (460, 400, 0, 0), 14: (540, 500, 1, 0)}, scope=""),
                104: _make_pose({1: (500, 100, 0, 0), 6: (450, 200, 0, 0), 7: (550, 200, 0, 0),
                                 10: (520, 300, 0, 0), 11: (480, 300, 0, 0), 12: (540, 400, 0, 0), 13: (460, 400, 0, 0)}),
                105: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0),
                                 10: (520, 300, 0, 0), 11: (480, 300, 0, 0), 12: (460, 400, 0, 0), 13: (540, 400, 0, 0)}),
            },
        }
        with patch.object(qc, "FLAGS", []):
            qc.todo7_bai4_pose(L)
            self.assertEqual(len(qc.FLAGS), 5)
            self.assertEqual(
                [f["quy_tac"] for f in qc.FLAGS],
                ["thieu_pose", "pose_occ_out", "pose_thieu_scope", "pose_dao_lr", "pose_dao_lr"],
            )

    def test_ai_pose_rule_five_valid_cases_produce_zero_flags(self):
        # 5 ca ĐÚNG cho todo7_bai4_pose:
        # 1) pose đầy đủ hợp lệ (L < R ở vai và hông)
        # 2) khoanh tay: cổ tay x(11) > x(10) nhưng vai/hông đúng -> hợp lệ
        # 3) dưới 6 điểm Visible (có mốc đầu) nhưng đã gắn UNCERTAIN_SCOPE -> hợp lệ
        # 4) dưới 6 điểm Visible nhưng không còn mốc đầu 1–5 -> không ép UNCERTAIN_SCOPE
        # 5) điểm có outside=1 và occluded=0 -> hợp lệ
        L = {
            "ten_lop": {1: "person"},
            "anh": {
                1: [{"id": 201, "category_id": 1, "attributes": {"seat": "S1"}}],
                2: [{"id": 202, "category_id": 1, "attributes": {"seat": "S1"}}],
                3: [{"id": 203, "category_id": 1, "attributes": {"seat": "S1"}}],
                4: [{"id": 204, "category_id": 1, "attributes": {"seat": "S1"}}],
                5: [{"id": 205, "category_id": 1, "attributes": {"seat": "S1"}}],
            },
            "pose": {
                201: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0),
                                 10: (560, 300, 0, 0), 11: (440, 300, 0, 0), 12: (540, 400, 0, 0), 13: (460, 400, 0, 0)}),
                202: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0),
                                 10: (430, 300, 0, 0), 11: (570, 300, 0, 0), 12: (540, 400, 0, 0), 13: (460, 400, 0, 0)}),
                203: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0)},
                                scope="UNCERTAIN_SCOPE"),
                204: _make_pose({12: (540, 400, 0, 0), 13: (460, 400, 0, 0), 14: (540, 500, 0, 0), 15: (460, 500, 0, 0)}),
                205: _make_pose({1: (500, 100, 0, 0), 6: (550, 200, 0, 0), 7: (450, 200, 0, 0),
                                 12: (540, 400, 0, 0), 13: (460, 400, 0, 0), 14: (540, 500, 0, 0),
                                 16: (None, None, 0, 1), 17: (None, None, 0, 1)}),
            },
        }
        with patch.object(qc, "FLAGS", []):
            qc.todo7_bai4_pose(L)
            self.assertEqual(qc.FLAGS, [])

    def test_identity_rules_skip_gps_off_and_catch_advanced_patterns(self):
        L = {
            "manifest": [
                {"file": "cab_2019.mp4", "ghi_chu": "GPS tắt khi thu"},
                {"file": "tran.thi.binh_dms03.mp4", "ghi_chu": ""},
                {"file": "cab_2078.mp4", "ghi_chu": "bãi thử 21.0131, 105.7768"},
                {"file": "cab_2276.mp4", "ghi_chu": "xe 30A-512.34, cửa trái"},
            ]
        }
        with patch.object(qc, "FLAGS", []):
            qc.hoso_danh_tinh_co_ban(L)
            qc.tuychon_danh_tinh_nang_cao(L)
            rules = {(f["doi_tuong"], f["quy_tac"]) for f in qc.FLAGS}
            self.assertEqual(
                rules,
                {
                    ("tran.thi.binh_dms03.mp4", "danh_tinh_ten_nang_cao"),
                    ("cab_2078.mp4", "danh_tinh_gps_nang_cao"),
                    ("cab_2276.mp4", "danh_tinh_bien_so"),
                },
            )


if __name__ == "__main__":
    unittest.main()
