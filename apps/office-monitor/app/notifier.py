"""Bark & generic JSON Webhook alert notifier with HMAC-signed snapshot URLs."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import time
import urllib.parse
from typing import Any

from .config import Settings

logger = logging.getLogger(__name__)

_KEY_SPLIT_RE = re.compile(r"[,;\s]+")

ALERT_TYPE_LABELS: dict[str, str] = {
    "fire": "明火预警",
    "smoke": "烟雾预警",
    "person_fall": "人员跌倒预警",
    "trophy_drop": "D2 奖杯/展架异常",
    "desk_drop": "物品跌落预警",
    "test": "测试推送",
}

ALERT_SEVERITY_LABELS: dict[str, str] = {
    "critical": "紧急",
    "warning": "警告",
    "info": "提示",
}


def make_alert_image_token(alert_id: int, exp: int, secret: str) -> str:
    """Compute a short HMAC-SHA256 signature bound to alert_id and expiry timestamp."""
    msg = f"safety_alert:{int(alert_id)}:{int(exp)}".encode("utf-8")
    key = (secret or "").encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()[:32]


def verify_alert_image_token(alert_id: int, exp: int, token: str, secret: str) -> bool:
    """Verify HMAC signature and expiry for public Bark image preview URLs."""
    if not token or not secret:
        return False
    try:
        exp_int = int(exp)
    except (TypeError, ValueError):
        return False
    if int(time.time()) > exp_int:
        return False
    expected = make_alert_image_token(int(alert_id), exp_int, secret)
    return hmac.compare_digest(expected, str(token).strip())


def build_signed_alert_image_url(
    public_base_url: str,
    alert_id: int,
    secret: str,
    ttl_sec: int = 86400,
) -> str:
    """Build an externally fetchable signed URL so iOS Bark can render the alert frame."""
    base = (public_base_url or "").strip().rstrip("/")
    if not base or not secret:
        return ""
    exp = int(time.time()) + max(60, int(ttl_sec))
    token = make_alert_image_token(int(alert_id), exp, secret)
    return f"{base}/api/safety/alerts/{int(alert_id)}/image.jpg?exp={exp}&token={token}"


def parse_bark_target(server_url: str, device_key: str) -> tuple[str, list[str]]:
    """Normalize Bark server base URL and device keys.

    Users commonly paste a full Bark URL like ``https://api.day.app/KEY`` or
    ``https://api.day.app/KEY/`` into the server field. Extract the embedded key
    and always return ``(base_server_url, [keys...])`` without trailing ``/push``.
    """
    raw_server = (server_url or "").strip() or "https://api.day.app"
    if not raw_server.startswith(("http://", "https://")):
        raw_server = "https://" + raw_server

    parsed = urllib.parse.urlsplit(raw_server)
    path_parts = [p for p in parsed.path.split("/") if p]
    extracted_keys: list[str] = []

    if path_parts and path_parts[-1].lower() == "push":
        path_parts = path_parts[:-1]

    # For official Bark host (or single path segment that isn't a reverse-proxy prefix like /bark),
    # treat a trailing long alphanumeric segment as a device key when pasted in full URL form.
    if path_parts:
        last = path_parts[-1]
        is_official = (parsed.hostname or "").lower() == "api.day.app"
        looks_like_key = bool(re.fullmatch(r"[A-Za-z0-9_-]{16,}", last))
        if is_official or (len(path_parts) == 1 and looks_like_key):
            extracted_keys.append(last)
            path_parts = path_parts[:-1]

    clean_path = ("/" + "/".join(path_parts)) if path_parts else ""
    base_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, clean_path, "", "")).rstrip("/")

    keys_seen: set[str] = set()
    keys_out: list[str] = []
    for raw in _KEY_SPLIT_RE.split(device_key or ""):
        k = raw.strip()
        if k and k not in keys_seen:
            keys_seen.add(k)
            keys_out.append(k)
    for k in extracted_keys:
        if k and k not in keys_seen:
            keys_seen.add(k)
            keys_out.append(k)
    return base_url, keys_out


def resolve_notify_config(settings: Settings, safety_cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge DB-persisted safety notification settings over environment variable defaults."""
    bark_server = str(safety_cfg.get("bark_server_url") or "").strip() or settings.bark_server_url
    bark_key = str(safety_cfg.get("bark_device_key") or "").strip() or settings.bark_device_key
    bark_group = str(safety_cfg.get("bark_group") or "").strip() or settings.bark_group
    bark_ttl = int(safety_cfg.get("bark_ttl") or settings.bark_ttl or 600)
    webhook_url = str(safety_cfg.get("webhook_url") or "").strip() or settings.webhook_url
    webhook_secret = str(safety_cfg.get("webhook_secret") or "").strip() or settings.webhook_secret
    public_base_url = (
        str(safety_cfg.get("public_base_url") or "").strip() or settings.public_base_url
    ).rstrip("/")
    return {
        "bark_enabled": bool(safety_cfg.get("bark_enabled", True)),
        "bark_server_url": bark_server,
        "bark_device_key": bark_key,
        "bark_group": bark_group,
        "bark_ttl": max(60, min(86400, bark_ttl)),
        "bark_critical_for_fire_fall": bool(safety_cfg.get("bark_critical_for_fire_fall", True)),
        "webhook_enabled": bool(safety_cfg.get("webhook_enabled", False)),
        "webhook_url": webhook_url,
        "webhook_secret": webhook_secret,
        "public_base_url": public_base_url,
    }


def _short_time(iso_str: str) -> str:
    m = re.search(r"T(\d{2}:\d{2}:\d{2})", str(iso_str or ""))
    return m.group(1) if m else str(iso_str or "")


def build_bark_payload(
    alert: dict[str, Any],
    notify_cfg: dict[str, Any],
    *,
    session_secret: str,
) -> tuple[str, dict[str, Any]]:
    """Build ``(endpoint_url, json_body)`` for Bark API V2 ``POST /push``."""
    base_url, keys = parse_bark_target(
        notify_cfg.get("bark_server_url", ""),
        notify_cfg.get("bark_device_key", ""),
    )
    endpoint = f"{base_url}/push"

    alert_type = str(alert.get("alert_type") or "")
    ch_id = alert.get("channel_id")
    ch_name = str(alert.get("channel_name") or (f"D{ch_id}" if ch_id else ""))
    type_label = ALERT_TYPE_LABELS.get(alert_type, alert_type or "安全预警")
    title = str(alert.get("title") or type_label)
    zone_name = str(alert.get("zone_name") or "").strip()
    subtitle = " · ".join(x for x in (f"D{ch_id}" if ch_id else "", ch_name if ch_name != f"D{ch_id}" else "", zone_name) if x)

    time_txt = _short_time(str(alert.get("event_time") or ""))
    conf = float(alert.get("confidence") or 0.0)
    summary = str(alert.get("summary") or "").strip()
    body_lines = []
    if summary:
        body_lines.append(summary)
    meta_parts = []
    if time_txt:
        meta_parts.append(f"时间 {time_txt}")
    if conf > 0:
        meta_parts.append(f"置信度 {int(round(conf * 100))}%")
    if meta_parts:
        body_lines.append(" · ".join(meta_parts))
    body = "\n".join(body_lines) or type_label

    payload: dict[str, Any] = {
        "title": title,
        "body": body,
        "group": notify_cfg.get("bark_group") or "智慧办公室预警",
        "ttl": int(notify_cfg.get("bark_ttl") or 600),
        "isArchive": "1",
    }
    if subtitle:
        payload["subtitle"] = subtitle

    if len(keys) == 1:
        payload["device_key"] = keys[0]
    elif len(keys) > 1:
        payload["device_keys"] = keys

    if alert_type in ("fire", "smoke", "person_fall"):
        if notify_cfg.get("bark_critical_for_fire_fall", True):
            payload["level"] = "critical"
            payload["volume"] = 6
        else:
            payload["level"] = "timeSensitive"
        payload["sound"] = "alarm"
    elif alert_type in ("trophy_drop", "desk_drop"):
        payload["level"] = "timeSensitive"
        payload["sound"] = "minuet"
    else:
        payload["level"] = "active"

    public_base = str(notify_cfg.get("public_base_url") or "").strip().rstrip("/")
    alert_id = alert.get("id")
    if public_base and alert_id:
        payload["url"] = f"{public_base}/?section=safety&alert={int(alert_id)}"
        if alert.get("snapshot_path") and session_secret:
            img_url = build_signed_alert_image_url(public_base, int(alert_id), session_secret)
            if img_url:
                payload["image"] = img_url

    return endpoint, payload


def build_webhook_payload(
    alert: dict[str, Any],
    notify_cfg: dict[str, Any],
    *,
    session_secret: str,
) -> dict[str, Any]:
    """Build structured JSON payload for generic webhook receivers."""
    alert_id = alert.get("id")
    public_base = str(notify_cfg.get("public_base_url") or "").strip().rstrip("/")
    image_url = ""
    detail_url = ""
    if public_base and alert_id:
        detail_url = f"{public_base}/?section=safety&alert={int(alert_id)}"
        if alert.get("snapshot_path") and session_secret:
            image_url = build_signed_alert_image_url(public_base, int(alert_id), session_secret)
    return {
        "event": "safety_alert",
        "id": alert_id,
        "alert_type": alert.get("alert_type"),
        "alert_type_label": ALERT_TYPE_LABELS.get(str(alert.get("alert_type") or ""), ""),
        "severity": alert.get("severity"),
        "severity_label": ALERT_SEVERITY_LABELS.get(str(alert.get("severity") or ""), ""),
        "title": alert.get("title"),
        "summary": alert.get("summary"),
        "channel_id": alert.get("channel_id"),
        "channel_name": alert.get("channel_name"),
        "zone_name": alert.get("zone_name"),
        "confidence": alert.get("confidence"),
        "event_time": alert.get("event_time"),
        "bbox": alert.get("bbox") or [],
        "meta": alert.get("meta") or {},
        "image_url": image_url,
        "detail_url": detail_url,
    }


def _sign_webhook_body(raw_body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()


class AlertNotifier:
    """Delivers safety alerts via Bark API V2 and optional generic JSON Webhook."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._session_secret = ""

    def _get_secret(self) -> str:
        if not self._session_secret:
            try:
                self._session_secret = self.settings.resolve_session_secret()
            except Exception:
                self._session_secret = ""
        return self._session_secret

    @staticmethod
    def _post_json_with_retry(
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, str]:
        import httpx

        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = {"Content-Type": "application/json; charset=utf-8"}
        if headers:
            req_headers.update(headers)

        last_err = ""
        for attempt in range(2):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, content=raw_body, headers=req_headers)
                if resp.status_code >= 500 and attempt == 0:
                    time.sleep(0.8)
                    continue
                return resp.status_code, (resp.text or "")[:300]
            except Exception as exc:
                last_err = str(exc)
                if attempt == 0:
                    time.sleep(0.8)
        raise RuntimeError(last_err or "请求失败")

    def _send_bark(self, alert: dict[str, Any], notify_cfg: dict[str, Any]) -> tuple[bool, str]:
        endpoint, payload = build_bark_payload(alert, notify_cfg, session_secret=self._get_secret())
        if "device_key" not in payload and "device_keys" not in payload:
            return False, "未配置 Bark device_key"
        try:
            code, text = self._post_json_with_retry(endpoint, payload)
        except Exception as exc:
            return False, f"Bark 网络错误: {exc}"
        if code != 200:
            return False, f"Bark HTTP {code}: {text[:120]}"
        try:
            data = json.loads(text) if text else {}
        except json.JSONDecodeError:
            return True, "Bark HTTP 200"
        bark_code = data.get("code")
        if bark_code not in (None, 200):
            return False, f"Bark code={bark_code}: {data.get('message', '')}"
        return True, "Bark 已送达"

    def _send_webhook(self, alert: dict[str, Any], notify_cfg: dict[str, Any]) -> tuple[bool, str]:
        url = str(notify_cfg.get("webhook_url") or "").strip()
        if not url:
            return False, "未配置 Webhook URL"
        payload = build_webhook_payload(alert, notify_cfg, session_secret=self._get_secret())
        headers: dict[str, str] = {}
        secret = str(notify_cfg.get("webhook_secret") or "").strip()
        if secret:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["X-Signature-256"] = _sign_webhook_body(raw, secret)
        try:
            code, text = self._post_json_with_retry(url, payload, headers=headers)
        except Exception as exc:
            return False, f"Webhook 网络错误: {exc}"
        if 200 <= code < 300:
            return True, f"Webhook HTTP {code}"
        return False, f"Webhook HTTP {code}: {text[:120]}"

    def send_alert(self, alert: dict[str, Any], safety_cfg: dict[str, Any]) -> tuple[str, str]:
        """Deliver alert to enabled channels; returns ``(push_status, push_detail)``."""
        cfg = resolve_notify_config(self.settings, safety_cfg)
        attempted = 0
        succeeded = 0
        details: list[str] = []

        _, bark_keys = parse_bark_target(cfg["bark_server_url"], cfg["bark_device_key"])
        if cfg["bark_enabled"] and bark_keys:
            attempted += 1
            ok, msg = self._send_bark(alert, cfg)
            if ok:
                succeeded += 1
            details.append(msg)

        if cfg["webhook_enabled"] and cfg["webhook_url"]:
            attempted += 1
            ok, msg = self._send_webhook(alert, cfg)
            if ok:
                succeeded += 1
            details.append(msg)

        if attempted == 0:
            return "skipped", "未启用或未配置 Bark / Webhook"
        status = "sent" if succeeded > 0 else "failed"
        if 0 < succeeded < attempted:
            status = "sent"
        return status, "；".join(details)

    def send_test(self, safety_cfg: dict[str, Any]) -> dict[str, Any]:
        """Send a test push using the provided (possibly unsaved) notification config."""
        cfg = resolve_notify_config(self.settings, safety_cfg)
        sample_alert = {
            "id": 0,
            "alert_type": "test",
            "severity": "info",
            "title": "智慧办公室安全预警 · 测试推送",
            "summary": "Bark / Webhook 通道连通性正常，后续明火、烟雾、人员跌倒、D2 奖杯架与物品跌落告警将通过此通道推送。",
            "channel_id": 2,
            "channel_name": "测试通道",
            "zone_name": "连通性测试",
            "confidence": 1.0,
            "event_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "snapshot_path": "",
        }
        bark_res = {"attempted": False, "ok": False, "detail": "未启用"}
        _, bark_keys = parse_bark_target(cfg["bark_server_url"], cfg["bark_device_key"])
        if cfg["bark_enabled"]:
            if bark_keys:
                ok, msg = self._send_bark(sample_alert, cfg)
                bark_res = {"attempted": True, "ok": ok, "detail": msg}
            else:
                bark_res = {"attempted": False, "ok": False, "detail": "请填写 Bark Device Key"}

        webhook_res = {"attempted": False, "ok": False, "detail": "未启用"}
        if cfg["webhook_enabled"]:
            if cfg["webhook_url"]:
                ok, msg = self._send_webhook(sample_alert, cfg)
                webhook_res = {"attempted": True, "ok": ok, "detail": msg}
            else:
                webhook_res = {"attempted": False, "ok": False, "detail": "请填写 Webhook URL"}

        any_attempted = bark_res["attempted"] or webhook_res["attempted"]
        any_ok = (bark_res["attempted"] and bark_res["ok"]) or (webhook_res["attempted"] and webhook_res["ok"])
        return {
            "ok": bool(any_attempted and any_ok),
            "bark": bark_res,
            "webhook": webhook_res,
        }
