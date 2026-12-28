"""Home Assistant publishers: Supervisor REST API (zero-YAML states + events) and optional MQTT Discovery."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from typing import Any

from .model import Detection

DEVICE_CLASSES: dict[str, str] = {
    "person": "occupancy",
    "cat": "occupancy",
    "dog": "occupancy",
    "car": "motion",
}

CLASS_ICONS: dict[str, str] = {
    "person": "mdi:walk",
    "cat": "mdi:cat",
    "dog": "mdi:dog",
    "bird": "mdi:bird",
    "car": "mdi:car",
    "bicycle": "mdi:bicycle",
    "motorcycle": "mdi:motorbike",
}


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "camera"


class HomeAssistantPublisher:
    """Publishes detections to Home Assistant via Supervisor API (events and/or auto-created states)."""

    def __init__(
        self,
        *,
        supervisor_url: str = "http://supervisor/core/api",
        token: str | None = None,
        publish_events: bool = True,
        publish_states: bool = True,
        event_name: str = "camera_detector",
        off_delay_seconds: int = 15,
    ) -> None:
        self.supervisor_url = supervisor_url.rstrip("/")
        self.token = token if token is not None else os.environ.get("SUPERVISOR_TOKEN", "")
        self.publish_events = publish_events
        self.publish_states = publish_states
        self.event_name = event_name
        self.off_delay_seconds = off_delay_seconds
        self._active_until: dict[tuple[str, str], float] = {}

    def _post(self, path: str, payload: dict[str, Any]) -> None:
        if not self.token:
            return
        req = urllib.request.Request(
            f"{self.supervisor_url}{path}",
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            urllib.request.urlopen(req, timeout=5).read()
        except OSError as err:
            print(f"Home Assistant API error ({path}): {err}")

    def publish_detection(self, camera_name: str, label: str, det: Detection, now: float) -> None:
        cam_slug = slugify(camera_name)
        score = round(det.score, 2)
        if self.publish_events:
            self._post(
                f"/events/{self.event_name}",
                {
                    "camera": cam_slug,
                    "type": label,
                    "score": score,
                    "box": list(det.box),
                },
            )
        if self.publish_states:
            self._active_until[(cam_slug, label)] = now + self.off_delay_seconds
            entity_id = f"binary_sensor.camera_detector_{cam_slug}_{slugify(label)}"
            self._post(
                f"/states/{entity_id}",
                {
                    "state": "on",
                    "attributes": {
                        "friendly_name": f"{camera_name}: {label}",
                        "device_class": DEVICE_CLASSES.get(label, "motion"),
                        "icon": CLASS_ICONS.get(label, "mdi:eye"),
                        "score": score,
                        "camera": cam_slug,
                    },
                },
            )
        print(time.strftime("%H:%M:%S"), f"[{cam_slug}]", label, f"score={score}", f"box={list(det.box)}")

    def publish_status(
        self,
        camera_name: str,
        *,
        video: bool,
        ms: int,
        checks: int,
        labels: list[str],
        now: float,
    ) -> None:
        cam_slug = slugify(camera_name)
        if self.publish_events:
            self._post(
                f"/events/{self.event_name}",
                {"camera": cam_slug, "type": "status", "video": video, "ms": ms, "checks": checks},
            )
        if self.publish_states:
            self._post(
                f"/states/binary_sensor.camera_detector_{cam_slug}_video",
                {
                    "state": "on" if video else "off",
                    "attributes": {
                        "friendly_name": f"{camera_name}: video",
                        "device_class": "connectivity",
                        "checks": checks,
                    },
                },
            )
            self._post(
                f"/states/sensor.camera_detector_{cam_slug}_inference_ms",
                {
                    "state": str(ms),
                    "attributes": {
                        "friendly_name": f"{camera_name}: inference time",
                        "unit_of_measurement": "ms",
                        "state_class": "measurement",
                        "icon": "mdi:timer-outline",
                    },
                },
            )
            # Ensure all configured class binary sensors exist in HA (initially 'off')
            for label in labels:
                key = (cam_slug, label)
                if key not in self._active_until:
                    self._active_until[key] = 0.0
                    self._set_class_off(camera_name, cam_slug, label)

    def expire_states(self, camera_names: dict[str, str], now: float) -> None:
        """Reset occupancy binary_sensors back to 'off' after off_delay_seconds without detections."""
        if not self.publish_states:
            return
        for (cam_slug, label), until in list(self._active_until.items()):
            if until > 0.0 and now >= until:
                self._active_until[(cam_slug, label)] = 0.0
                self._set_class_off(camera_names.get(cam_slug, cam_slug), cam_slug, label)

    def _set_class_off(self, camera_name: str, cam_slug: str, label: str) -> None:
        entity_id = f"binary_sensor.camera_detector_{cam_slug}_{slugify(label)}"
        self._post(
            f"/states/{entity_id}",
            {
                "state": "off",
                "attributes": {
                    "friendly_name": f"{camera_name}: {label}",
                    "device_class": DEVICE_CLASSES.get(label, "motion"),
                    "icon": CLASS_ICONS.get(label, "mdi:eye"),
                    "camera": cam_slug,
                },
            },
        )


def build_mqtt_discovery_payload(camera_name: str, label: str, base_topic: str = "camera_detector") -> tuple[str, dict[str, Any]]:
    """Build Home Assistant MQTT Discovery topic and payload for a camera+class binary sensor."""
    cam_slug = slugify(camera_name)
    cls_slug = slugify(label)
    topic = f"homeassistant/binary_sensor/camera_detector_{cam_slug}/{cls_slug}/config"
    payload = {
        "name": label.capitalize(),
        "unique_id": f"camera_detector_{cam_slug}_{cls_slug}",
        "state_topic": f"{base_topic}/{cam_slug}/{cls_slug}/state",
        "json_attributes_topic": f"{base_topic}/{cam_slug}/{cls_slug}/attributes",
        "payload_on": "ON",
        "payload_off": "OFF",
        "device_class": DEVICE_CLASSES.get(label, "motion"),
        "icon": CLASS_ICONS.get(label, "mdi:eye"),
        "device": {
            "identifiers": [f"camera_detector_{cam_slug}"],
            "name": f"Camera Detector ({camera_name})",
            "manufacturer": "ha-camera-detector",
            "model": "YOLOX ONNX",
        },
    }
    return topic, payload


class MqttPublisher:
    """Optional MQTT Discovery publisher using Home Assistant Supervisor's MQTT service."""

    def __init__(self, base_topic: str = "camera_detector", off_delay_seconds: int = 15) -> None:
        self.base_topic = base_topic
        self.off_delay_seconds = off_delay_seconds
        self._client: Any = None
        self._discovered: set[tuple[str, str]] = set()
        self._active_until: dict[tuple[str, str], float] = {}

    def connect_from_supervisor(self, token: str | None = None) -> bool:
        tok = token if token is not None else os.environ.get("SUPERVISOR_TOKEN", "")
        if not tok:
            return False
        try:
            import paho.mqtt.client as mqtt  # type: ignore[import-untyped]

            req = urllib.request.Request(
                "http://supervisor/services/mqtt",
                headers={"Authorization": f"Bearer {tok}"},
            )
            info = json.loads(urllib.request.urlopen(req, timeout=5).read()).get("data", {})
            host = info.get("host")
            if not host:
                return False
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            if info.get("username"):
                client.username_pw_set(info["username"], info.get("password") or "")
            client.connect(host, int(info.get("port", 1883)), keepalive=60)
            client.loop_start()
            self._client = client
            print(f"Connected to MQTT broker {host}:{info.get('port', 1883)} for HA Discovery")
            return True
        except Exception as err:
            print(f"MQTT Discovery unavailable ({err}); falling back to HA Supervisor API only")
            return False

    def ensure_discovered(self, camera_name: str, labels: list[str]) -> None:
        if self._client is None:
            return
        cam_slug = slugify(camera_name)
        for label in labels:
            key = (cam_slug, label)
            if key in self._discovered:
                continue
            topic, payload = build_mqtt_discovery_payload(camera_name, label, self.base_topic)
            self._client.publish(topic, json.dumps(payload), retain=True)
            self._client.publish(f"{self.base_topic}/{cam_slug}/{slugify(label)}/state", "OFF", retain=True)
            self._discovered.add(key)

    def publish_detection(self, camera_name: str, label: str, det: Detection, now: float) -> None:
        if self._client is None:
            return
        cam_slug = slugify(camera_name)
        cls_slug = slugify(label)
        self.ensure_discovered(camera_name, [label])
        self._active_until[(cam_slug, label)] = now + self.off_delay_seconds
        self._client.publish(f"{self.base_topic}/{cam_slug}/{cls_slug}/state", "ON", retain=True)
        self._client.publish(
            f"{self.base_topic}/{cam_slug}/{cls_slug}/attributes",
            json.dumps({"score": round(det.score, 2), "box": list(det.box)}),
            retain=True,
        )

    def expire_states(self, now: float) -> None:
        if self._client is None:
            return
        for (cam_slug, label), until in list(self._active_until.items()):
            if until > 0.0 and now >= until:
                self._active_until[(cam_slug, label)] = 0.0
                self._client.publish(f"{self.base_topic}/{cam_slug}/{slugify(label)}/state", "OFF", retain=True)

