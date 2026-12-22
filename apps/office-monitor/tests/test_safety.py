"""Unit tests for visual safety alerts, Bark/Webhook notifier, pose fall logic, and DB layer."""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _ensure_stub_modules() -> None:
    """Stub heavy Docker-only runtime packages so pure logic tests run on host Python."""
    if "pydantic" not in sys.modules:
        pyd = types.ModuleType("pydantic")
        pyd.Field = lambda default=None, **_kw: default  # type: ignore[attr-defined]
        sys.modules["pydantic"] = pyd
    if "pydantic_settings" not in sys.modules:
        ps = types.ModuleType("pydantic_settings")

        class _BaseSettings:
            def __init__(self, **kwargs):
                for cls in reversed(type(self).__mro__):
                    for k, v in cls.__dict__.items():
                        if not k.startswith("_") and not callable(v) and not isinstance(v, property):
                            setattr(self, k, v)
                for k, v in kwargs.items():
                    setattr(self, k, v)

        ps.BaseSettings = _BaseSettings  # type: ignore[attr-defined]
        ps.SettingsConfigDict = dict  # type: ignore[attr-defined]
        sys.modules["pydantic_settings"] = ps
    if "httpx" not in sys.modules:
        sys.modules["httpx"] = types.ModuleType("httpx")
    if "numpy" not in sys.modules:
        sys.modules["numpy"] = types.ModuleType("numpy")
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = types.ModuleType("cv2")
    if "onnxruntime" not in sys.modules:
        sys.modules["onnxruntime"] = types.ModuleType("onnxruntime")
    if "app.ffmpeg_hw" not in sys.modules:
        ff = types.ModuleType("app.ffmpeg_hw")
        ff.hw_decode_input_args = lambda: []  # type: ignore[attr-defined]
        sys.modules["app.ffmpeg_hw"] = ff
    if "app.nvr" not in sys.modules:
        nvr = types.ModuleType("app.nvr")

        class _NVRClient:
            pass

        nvr.NVRClient = _NVRClient  # type: ignore[attr-defined]
        sys.modules["app.nvr"] = nvr


_ensure_stub_modules()

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.notifier import (  # noqa: E402
    build_bark_payload,
    make_alert_image_token,
    parse_bark_target,
    verify_alert_image_token,
)
from app.safety import (  # noqa: E402
    DeskDropWatcher,
    FireSmokeTemporalFilter,
    PersonFallTracker,
    point_in_polygon,
)
from app.safety_models import analyze_pose_fall  # noqa: E402
from app.summarizer import (  # noqa: E402
    _select_relevant,
    _split_chunks,
    _transcript_lines,
)


class TestBarkNotifier(unittest.TestCase):
    def test_parse_bark_target_variants(self) -> None:
        base, keys = parse_bark_target("https://api.day.app", "testkey1234567890")
        self.assertEqual(base, "https://api.day.app")
        self.assertEqual(keys, ["testkey1234567890"])

        base, keys = parse_bark_target("https://api.day.app/embeddedkey123456/", "")
        self.assertEqual(base, "https://api.day.app")
        self.assertEqual(keys, ["embeddedkey123456"])

        base, keys = parse_bark_target("https://bark.example.com/push", "keyA, keyB;keyA")
        self.assertEqual(base, "https://bark.example.com")
        self.assertEqual(keys, ["keyA", "keyB"])

    def test_build_bark_payload_levels_and_signed_image(self) -> None:
        alert_fire = {
            "id": 42,
            "alert_type": "fire",
            "severity": "critical",
            "title": "检测到疑似明火",
            "summary": "连续 4 帧检测到明火特征",
            "channel_id": 2,
            "channel_name": "D2 大厅",
            "zone_name": "",
            "confidence": 0.87,
            "event_time": "2026-12-21T15:30:00+08:00",
            "snapshot_path": "alerts/2026-12-21/d2_fire.jpg",
        }
        cfg = {
            "bark_server_url": "https://api.day.app",
            "bark_device_key": "fakekey01",
            "bark_group": "智慧办公室预警",
            "bark_ttl": 600,
            "bark_critical_for_fire_fall": True,
            "public_base_url": "https://office.example.com",
        }
        url, body = build_bark_payload(alert_fire, cfg, session_secret="unit-test-secret")
        self.assertEqual(url, "https://api.day.app/push")
        self.assertEqual(body["device_key"], "fakekey01")
        self.assertEqual(body["level"], "critical")
        self.assertEqual(body["ttl"], 600)
        self.assertEqual(body["isArchive"], "1")
        self.assertEqual(body["url"], "https://office.example.com/?section=safety&alert=42")
        self.assertIn("/api/safety/alerts/42/image.jpg?exp=", body["image"])
        self.assertIn("&token=", body["image"])

        alert_drop = dict(alert_fire, alert_type="trophy_drop", severity="warning")
        cfg_multi = dict(cfg, bark_device_key="fakekey01,fakekey02")
        _, body2 = build_bark_payload(alert_drop, cfg_multi, session_secret="unit-test-secret")
        self.assertEqual(body2["device_keys"], ["fakekey01", "fakekey02"])
        self.assertNotIn("device_key", body2)
        self.assertEqual(body2["level"], "timeSensitive")

    def test_hmac_image_token_verification(self) -> None:
        secret = "unit-test-secret-xyz"
        future = int(time.time()) + 300
        tok = make_alert_image_token(7, future, secret)
        self.assertTrue(verify_alert_image_token(7, future, tok, secret))
        self.assertFalse(verify_alert_image_token(8, future, tok, secret))
        self.assertFalse(verify_alert_image_token(7, future, tok + "a", secret))
        past = int(time.time()) - 10
        tok_exp = make_alert_image_token(7, past, secret)
        self.assertFalse(verify_alert_image_token(7, past, tok_exp, secret))


class TestPoseAndSafetyTrackers(unittest.TestCase):
    @staticmethod
    def _empty_kps() -> list[tuple[float, float, float]]:
        return [(0.0, 0.0, 0.0) for _ in range(17)]

    def test_pose_fall_distinguishes_seated_vs_fallen(self) -> None:
        # Seated office worker: upright torso, slightly wider box
        kps_seated = self._empty_kps()
        kps_seated[0] = (0.50, 0.30, 0.9)  # nose
        kps_seated[5] = (0.46, 0.36, 0.9)
        kps_seated[6] = (0.54, 0.36, 0.9)
        kps_seated[11] = (0.47, 0.56, 0.9)
        kps_seated[12] = (0.53, 0.56, 0.9)
        seated = analyze_pose_fall({"x1": 0.40, "y1": 0.25, "x2": 0.62, "y2": 0.65, "keypoints": kps_seated})
        self.assertFalse(seated["is_fallen_pose"])

        # Fallen person: horizontal torso & wide bbox
        kps_fall = self._empty_kps()
        kps_fall[0] = (0.30, 0.72, 0.9)
        kps_fall[5] = (0.36, 0.72, 0.9)
        kps_fall[6] = (0.36, 0.74, 0.9)
        kps_fall[11] = (0.58, 0.73, 0.9)
        kps_fall[12] = (0.58, 0.75, 0.9)
        fallen = analyze_pose_fall({"x1": 0.25, "y1": 0.66, "x2": 0.78, "y2": 0.84, "keypoints": kps_fall})
        self.assertTrue(fallen["is_fallen_pose"])

    @staticmethod
    def _run_fire(filt: FireSmokeTemporalFilter, det: dict, times: list[float], ignore: list | None = None) -> list[float]:
        return [
            t for t in times if filt.update([det], now_ts=t, fire_ignore_zones=ignore or [], confirm_frames=3)
        ]

    def test_fire_filter_needs_repeated_hits_outside_ignore_zones(self) -> None:
        ignore = [[[0.0, 0.0], [0.3, 0.0], [0.3, 0.3], [0.0, 0.3]]]
        ignored = {"x1": 0.05, "y1": 0.05, "x2": 0.15, "y2": 0.15, "conf": 0.92, "label": "fire"}
        fire = {"x1": 0.50, "y1": 0.50, "x2": 0.60, "y2": 0.60, "conf": 0.62, "label": "fire"}
        self.assertEqual(self._run_fire(FireSmokeTemporalFilter(), ignored, [0, 1, 2, 3, 4], ignore), [])
        self.assertEqual(self._run_fire(FireSmokeTemporalFilter(), fire, [0, 1]), [])
        self.assertEqual(self._run_fire(FireSmokeTemporalFilter(), fire, [0, 20, 40, 60]), [])
        self.assertEqual(self._run_fire(FireSmokeTemporalFilter(), fire, [0, 1, 2]), [2])

    def test_fire_filter_alerts_once_per_event(self) -> None:
        fire = {"x1": 0.50, "y1": 0.50, "x2": 0.60, "y2": 0.60, "conf": 0.62, "label": "fire"}
        filt = FireSmokeTemporalFilter()
        # A steady fire alerts at once and reminds every ten minutes
        self.assertEqual(self._run_fire(filt, fire, list(range(0, 1200))), [2, 602])
        # A new fire after a quiet period is a new event
        self.assertEqual(self._run_fire(filt, fire, [1400, 1401, 1402]), [1402])
        # Rapid growth alerts again without waiting for the reminder
        grown = dict(fire, x1=0.45, y1=0.45, x2=0.65, y2=0.65)
        self.assertEqual(self._run_fire(filt, grown, [1410, 1438, 1439, 1440]), [1440])

    def test_person_fall_tracker_requires_sustained_posture(self) -> None:
        tracker = PersonFallTracker()
        upright = {"x1": 0.4, "y1": 0.2, "x2": 0.52, "y2": 0.7, "conf": 0.9, "is_fallen_pose": False, "aspect_ratio": 0.24, "head_y": 0.25}
        tilting = {"x1": 0.38, "y1": 0.42, "x2": 0.62, "y2": 0.76, "conf": 0.9, "is_fallen_pose": False, "aspect_ratio": 0.71, "head_y": 0.45}
        fallen = {"x1": 0.35, "y1": 0.6, "x2": 0.72, "y2": 0.78, "conf": 0.9, "is_fallen_pose": True, "aspect_ratio": 2.05, "head_y": 0.66}

        self.assertEqual(tracker.update([upright], now_ts=0.0, confirm_sec=3.0), [])
        self.assertEqual(tracker.update([tilting], now_ts=0.5, confirm_sec=3.0), [])
        self.assertEqual(tracker.update([fallen], now_ts=1.0, confirm_sec=3.0), [])
        self.assertEqual(tracker.update([fallen], now_ts=3.0, confirm_sec=3.0), [])
        ev = tracker.update([fallen], now_ts=4.2, confirm_sec=3.0)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["alert_type"], "person_fall")
        # Already alerted -> no duplicate while still on floor
        self.assertEqual(tracker.update([fallen], now_ts=5.0, confirm_sec=3.0), [])

    def test_point_in_polygon(self) -> None:
        sq = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
        self.assertTrue(point_in_polygon(0.5, 0.5, sq))
        self.assertFalse(point_in_polygon(0.1, 0.5, sq))

    def test_fall_kinematics(self) -> None:
        def track(dy: float, dt: float, dx: float = 0.01, power: float = 2.0, n: int = 5):
            box = {"x1": 0.4, "y1": 0.4, "x2": 0.44, "y2": 0.44}
            return [
                (dt * i / (n - 1), 0.4 + dx * i / (n - 1), 0.4 + dy * (i / (n - 1)) ** power, box) for i in range(n)
            ]

        def falls(points, sensitivity: float = 0.5) -> bool:
            return DeskDropWatcher.evaluate_fall(points, sensitivity)[0]

        self.assertTrue(falls(track(0.18, 0.40)))
        self.assertTrue(falls(track(0.10, 0.35, dx=0.11)))  # slanted by the ceiling camera
        self.assertFalse(falls(track(0.18, 0.40, power=1.0)))  # constant speed: a hand or a walker
        self.assertFalse(falls(track(0.15, 1.0)))  # too slow
        self.assertFalse(falls(track(0.206, 0.13)))  # faster than gravity: unrelated movements joined
        self.assertFalse(falls(track(0.02, 0.10)))  # too short
        self.assertFalse(falls(track(0.05, 0.20, dx=0.12)))  # sideways
        self.assertFalse(falls(track(-0.10, 0.30)))  # upwards
        self.assertFalse(falls(track(0.18, 0.40)[:2]))


class TestTranscriptPrompt(unittest.TestCase):
    @staticmethod
    def _row(minute: int, text: str, confidence: float | None = 0.8, channel: str = "D3") -> dict:
        start = f"2026-12-21T10:{minute:02d}:00+08:00"
        return {
            "channel_name": channel,
            "start_time": start,
            "end_time": start.replace(":00+", ":05+"),
            "text": text,
            "confidence": confidence,
        }

    def test_untrusted_lines_are_dropped_or_marked(self) -> None:
        lines = _transcript_lines(
            [self._row(0, "可靠"), self._row(5, "编造", 0.05), self._row(10, "含糊", 0.25), self._row(15, "旧数据", None)]
        )
        self.assertEqual(lines, ["[10:00][D3] 可靠", "[10:10][D3] （存疑）含糊", "[10:15][D3] 旧数据"])

    def test_consecutive_turns_of_a_channel_are_joined(self) -> None:
        rows = [self._row(0, "甲"), self._row(1, "乙"), self._row(1, "丙", channel="D7"), self._row(2, "丁")]
        self.assertEqual(_transcript_lines(rows), ["[10:00][D3] 甲 乙", "[10:01][D7] 丙", "[10:02][D3] 丁"])

    def test_chunks_cover_everything_and_stay_stable_as_the_day_grows(self) -> None:
        lines = [f"{i:04d}" * 5 for i in range(50)]
        chunks = _split_chunks(lines, max_chars=200)
        self.assertEqual("\n".join(chunks).split("\n"), lines)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        self.assertEqual(_split_chunks(lines + ["新增"], max_chars=200)[: len(chunks) - 1], chunks[:-1])

    def test_question_selects_matching_lines_from_a_long_day(self) -> None:
        lines = [f"[09:{i:02d}][D3] 闲聊内容第{i}句" for i in range(60)]
        lines[5] = "[09:05][D3] 合同部说九月三十号付款"
        picked = _select_relevant(lines, "合同什么时候付款？", max_chars=200).split("\n")
        self.assertEqual(picked[0], lines[5])
        self.assertEqual(picked[-1], lines[-1])


class TestSafetyDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="office_safety_test_"))
        self.db = Database(self.tmp / "test.db", ZoneInfo("Asia/Shanghai"))
        self.db.seed_channels([1, 2, 3, 4, 5, 6, 7, 8])

    def tearDown(self) -> None:
        self.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_default_safety_config_has_d2_trophy_and_fire_ignores(self) -> None:
        cfg = self.db.get_safety_config()
        d2 = cfg["channel_zones"]["2"]
        self.assertTrue(any(z["kind"] == "trophy" for z in d2["watch_zones"]))
        self.assertGreaterEqual(len(d2["fire_ignore_zones"]), 2)
        self.assertGreaterEqual(len(cfg["channel_zones"]["4"]["fire_ignore_zones"]), 1)
        self.assertGreaterEqual(len(cfg["channel_zones"]["5"]["fire_ignore_zones"]), 2)

        saved = self.db.save_safety_config({"fire_conf": 0.99, "cooldown_sec": 2, "channels": [2, 2, 3]})
        self.assertEqual(saved["fire_conf"], 0.95)
        self.assertEqual(saved["cooldown_sec"], 5)
        self.assertEqual(saved["channels"], [2, 3])
        self.assertEqual(self.db.get_safety_config()["fire_conf"], 0.95)

    def test_thresholds_of_older_detectors_are_dropped(self) -> None:
        self.db.set_kv(
            "safety_config",
            {"fire_conf": 0.85, "smoke_conf": 0.85, "desk_drop_sensitivity": 0.15, "cooldown_sec": 170, "channels": [4]},
        )
        cfg = self.db.get_safety_config()
        defaults = Database.DEFAULT_SAFETY_CONFIG
        for key in ("fire_conf", "smoke_conf", "desk_drop_sensitivity"):
            self.assertEqual(cfg[key], defaults[key])
        self.assertEqual((cfg["cooldown_sec"], cfg["channels"]), (170, [4]))

    def test_tightened_desk_polygons_exclude_observed_walkway_fps(self) -> None:
        cfg = self.db.get_safety_config()
        zones = cfg["channel_zones"]
        checks = {
            "3": [(0.406, 0.353), (0.540, 0.729), (0.484, 0.852)],
            # The last three are where the 3D printer's head was seen starting to "fall"
            "6": [(0.587, 0.578), (0.646, 0.632), (0.652, 0.641), (0.646, 0.649)],
            "7": [(0.792, 0.909), (0.479, 0.885)],
        }
        for ch, pts in checks.items():
            desk_polys = [z["points"] for z in zones[ch]["watch_zones"] if z["kind"] == "desk"]
            self.assertTrue(desk_polys)
            for x, y in pts:
                for poly in desk_polys:
                    for edge_y in (y, y - DeskDropWatcher.EDGE_MARGIN):
                        self.assertFalse(point_in_polygon(x, edge_y, poly), f"D{ch} FP ({x}, {y}) should be outside desk ROI")

    def test_safety_alerts_crud_and_prune(self) -> None:
        old_dir = self.tmp / "recordings" / "2020-01-01"
        old_alert_dir = self.tmp / "alerts" / "2020-01-01"
        old_dir.mkdir(parents=True)
        old_alert_dir.mkdir(parents=True)
        (old_alert_dir / "old.jpg").write_bytes(b"old")

        a_old = self.db.insert_safety_alert(
            date_str="2020-01-01",
            event_time="2020-01-01T10:00:00+08:00",
            channel_id=2,
            channel_name="D2",
            alert_type="trophy_drop",
            severity="warning",
            title="旧告警",
            snapshot_path="alerts/2020-01-01/old.jpg",
        )
        a_new = self.db.insert_safety_alert(
            date_str="2026-12-21",
            event_time="2026-12-21T15:00:00+08:00",
            channel_id=2,
            channel_name="D2",
            alert_type="fire",
            severity="critical",
            title="新告警",
            snapshot_path="alerts/2026-12-21/new.jpg",
        )
        self.assertEqual(self.db.count_safety_alerts("2026-12-21", only_open=True), 1)
        upd = self.db.update_safety_alert_push(a_new["id"], "sent", "Bark 已送达")
        self.assertEqual(upd["push_status"], "sent")
        ack = self.db.update_safety_alert_status(a_new["id"], "acknowledged")
        self.assertEqual(ack["status"], "acknowledged")
        self.assertEqual(self.db.count_safety_alerts("2026-12-21", only_open=True), 0)

        self.db.prune_old_records(30, recordings_root=self.tmp / "recordings")
        self.assertIsNone(self.db.get_safety_alert(a_old["id"]))
        self.assertFalse(old_alert_dir.exists())
        self.assertIsNotNone(self.db.get_safety_alert(a_new["id"]))

        snap = self.db.delete_safety_alert(a_new["id"])
        self.assertEqual(snap, "alerts/2026-12-21/new.jpg")
        self.assertEqual(self.db.count_safety_alerts("2026-12-21"), 0)

    def test_settings_alerts_path(self) -> None:
        s = Settings(data_dir=str(self.tmp))
        self.assertTrue(s.alerts_path.exists())
        self.assertEqual(s.alerts_path.name, "alerts")


if __name__ == "__main__":
    unittest.main()
