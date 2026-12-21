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

    def test_fire_temporal_filter_ignores_zone_and_single_frame(self) -> None:
        filt = FireSmokeTemporalFilter()
        ignore = [[[0.0, 0.0], [0.3, 0.0], [0.3, 0.3], [0.0, 0.3]]]

        # Inside ignore zone -> never triggers
        box_ignored = {"x1": 0.05, "y1": 0.05, "x2": 0.15, "y2": 0.15, "conf": 0.92, "label": "fire"}
        for i in range(6):
            self.assertEqual(
                filt.update([box_ignored], now_ts=float(i), fire_ignore_zones=ignore, confirm_frames=3),
                [],
            )

        # Static low-conf object outside ignore zone -> no dynamic change -> suppressed
        static_box = {"x1": 0.50, "y1": 0.50, "x2": 0.60, "y2": 0.60, "conf": 0.55, "label": "fire"}
        for i in range(5):
            self.assertEqual(
                filt.update(
                    [static_box],
                    now_ts=10.0 + i,
                    fire_ignore_zones=ignore,
                    confirm_frames=3,
                    frame_diff_fn=lambda _b: 0.5,
                ),
                [],
            )

        # Dynamic flickering fire -> triggers on 3rd hit
        filt.reset()
        hits = []
        for i in range(3):
            b = {"x1": 0.50, "y1": 0.50, "x2": 0.60 + i * 0.01, "y2": 0.60 + i * 0.01, "conf": 0.62, "label": "fire"}
            hits.extend(
                filt.update(
                    [b],
                    now_ts=20.0 + i,
                    fire_ignore_zones=ignore,
                    confirm_frames=3,
                    frame_diff_fn=lambda _b: 8.0,
                )
            )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["alert_type"], "fire")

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

    def test_desk_drop_shadow_and_reflection_filter(self) -> None:
        # Soft cast shadow / low-edge reflection -> rejected
        self.assertTrue(DeskDropWatcher.is_shadow_or_reflection(luma_ratio=0.72, delta_chroma=4.5, edge_gain=18.0))
        self.assertTrue(DeskDropWatcher.is_shadow_or_reflection(luma_ratio=0.80, delta_chroma=9.0, edge_gain=30.0))
        # Solid textured / colored object -> kept
        self.assertFalse(DeskDropWatcher.is_shadow_or_reflection(luma_ratio=0.65, delta_chroma=18.0, edge_gain=48.0))
        self.assertFalse(DeskDropWatcher.is_shadow_or_reflection(luma_ratio=1.15, delta_chroma=6.0, edge_gain=42.0))

    def test_desk_drop_kinematics_rejects_slow_fp_and_accepts_free_fall(self) -> None:
        def _pts(dy: float, dt: float, dx: float = 0.01, edge: float = 55.0):
            b0 = {"x1": 0.4, "y1": 0.4, "x2": 0.44, "y2": 0.44}
            b1 = {"x1": 0.4 + dx * 0.5, "y1": 0.4 + dy * 0.5, "x2": 0.44 + dx * 0.5, "y2": 0.44 + dy * 0.5}
            b2 = {"x1": 0.4 + dx, "y1": 0.4 + dy, "x2": 0.44 + dx, "y2": 0.44 + dy}
            return [
                (0.0, 0.42, 0.42, b0, 0.002, edge),
                (dt * 0.5, 0.42 + dx * 0.5, 0.42 + dy * 0.5, b1, 0.002, edge),
                (dt, 0.42 + dx, 0.42 + dy, b2, 0.002, edge),
            ]

        # Observed production false positives (slow walking/shadow drift 0.097-0.196/s, 0.60-1.59s)
        for dy, dt, dx in (
            (0.1041, 0.60, 0.0436),
            (0.2304, 1.59, 0.1426),
            (0.1447, 1.00, 0.0684),
            (0.1169, 1.21, 0.0170),
            (0.1111, 0.96, 0.0443),
            (0.0649, 0.60, 0.0332),
            (0.2362, 1.21, 0.0071),
        ):
            ok, _ = DeskDropWatcher.evaluate_drop_track(
                points=_pts(dy, dt, dx, edge=55.0),
                down_streak=2,
                sensitivity=0.50,
                near_person_corridor=False,
            )
            self.assertFalse(ok, f"Should reject slow FP dy={dy}, dt={dt}, dx={dx}")

        # Corridor-adjacent low-edge motion -> rejected even if fast enough
        ok_corr, _ = DeskDropWatcher.evaluate_drop_track(
            points=_pts(0.18, 0.40, 0.01, edge=30.0),
            down_streak=2,
            sensitivity=0.50,
            near_person_corridor=True,
        )
        self.assertFalse(ok_corr)

        # Realistic free-fall drop -> accepted
        ok_real, meta = DeskDropWatcher.evaluate_drop_track(
            points=_pts(0.18, 0.40, 0.01, edge=55.0),
            down_streak=2,
            sensitivity=0.50,
            near_person_corridor=False,
        )
        self.assertTrue(ok_real)
        self.assertGreaterEqual(meta["velocity"], 0.44)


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

    def test_tightened_desk_polygons_exclude_observed_walkway_fps(self) -> None:
        cfg = self.db.get_safety_config()
        zones = cfg["channel_zones"]
        checks = {
            "3": [(0.406, 0.353), (0.540, 0.729), (0.484, 0.852)],
            "6": [(0.587, 0.578)],
            "7": [(0.792, 0.909), (0.479, 0.885)],
        }
        for ch, pts in checks.items():
            desk_polys = [z["points"] for z in zones[ch]["watch_zones"] if z["kind"] == "desk"]
            self.assertTrue(desk_polys)
            for x, y in pts:
                for poly in desk_polys:
                    self.assertFalse(point_in_polygon(x, y, poly), f"D{ch} FP ({x}, {y}) should be outside desk ROI")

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
