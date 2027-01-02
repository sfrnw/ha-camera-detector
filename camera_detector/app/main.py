"""Entrypoint for the Local Camera Detector Home Assistant add-on."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import cv2
import numpy as np

from .filters import FilterConfig, parse_zones
from .ha_client import HomeAssistantPublisher, MqttPublisher, slugify
from .model import Detection, YoloxModel, resolve_model_path
from .pipeline import CameraConfig, FrameDetector, RtspReader, inject_rtsp_credentials

STATUS_INTERVAL = 30.0


def load_camera_configs(options: dict[str, Any]) -> list[CameraConfig]:
    """Parse either multi-camera 'cameras' list or legacy single-camera options."""
    raw_cameras = options.get("cameras")
    if not raw_cameras and options.get("url"):
        # Backwards-compatible v1 single-camera options
        raw_cameras = [
            {
                "name": options.get("name", "camera"),
                "url": options["url"],
                "username": options.get("username", ""),
                "password": options.get("password", ""),
                "classes": ["person", "cat"],
                "thresholds": {
                    "person": options.get("person_score", 0.55),
                    "cat": options.get("cat_score", 0.45),
                },
                "class_aliases": options.get("class_aliases", {}),
            }
        ]

    cameras: list[CameraConfig] = []
    for idx, entry in enumerate(raw_cameras or []):
        url = (entry.get("url") or "").strip()
        if not url:
            continue
        name = (entry.get("name") or f"camera_{idx + 1}").strip()
        classes = [c.strip().lower() for c in (entry.get("classes") or ["person"]) if c.strip()]
        thresholds = {k.lower(): float(v) for k, v in (entry.get("thresholds") or {}).items() if v is not None}
        aliases = {k.lower(): str(v).strip().lower() for k, v in (entry.get("class_aliases") or {}).items() if v}
        filters = FilterConfig(
            min_area_ratio=float(entry.get("min_area_ratio", 0.002)),
            min_person_height_ratio=float(entry.get("min_person_height_ratio", 0.0)),
            max_person_area_ratio=float(entry.get("max_person_area_ratio", 0.55)),
            filter_edge_blobs=bool(entry.get("filter_edge_blobs", True)),
            pet_person_disambiguation=bool(entry.get("pet_person_disambiguation", True)),
            include_zones=parse_zones(entry.get("include_zones")),
            exclude_zones=parse_zones(entry.get("exclude_zones")),
        )
        cameras.append(
            CameraConfig(
                name=name,
                url=url,
                username=entry.get("username") or "",
                password=entry.get("password") or "",
                classes=classes,
                thresholds=thresholds,
                class_aliases=aliases,
                filters=filters,
            )
        )
    return cameras


def save_snapshot(snapshot_dir: str, camera_name: str, label: str, frame: np.ndarray, det: Detection, multi: bool) -> None:
    os.makedirs(snapshot_dir, exist_ok=True)
    picture = frame.copy()
    cv2.rectangle(picture, det.box[:2], det.box[2:], (0, 200, 255), 2)
    cv2.putText(
        picture,
        f"{label} {int(round(det.score * 100))}%",
        (det.box[0], max(16, det.box[1] - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 200, 255),
        2,
    )
    prefix = f"{slugify(camera_name)}_" if multi else ""
    filename = f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{prefix}{label}_{round(det.score * 100)}.jpg"
    cv2.imwrite(os.path.join(snapshot_dir, filename), picture)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Camera Detector for Home Assistant")
    parser.add_argument("--config", default="/data/options.json", help="Path to add-on options JSON")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        options = json.load(handle)

    cameras = load_camera_configs(options)
    if not cameras:
        raise SystemExit("No cameras configured. Set at least one camera URL in the add-on options.")

    model_name = options.get("model", "yolox_tiny")
    threads = int(options.get("threads", 2))
    model_path = resolve_model_path(model_name)
    model = YoloxModel(model_path, threads=threads)

    publisher = HomeAssistantPublisher(
        publish_events=bool(options.get("publish_events", True)),
        publish_states=bool(options.get("publish_states", True)),
        event_name=str(options.get("event_name", "camera_detector")),
        off_delay_seconds=int(options.get("off_delay_seconds", 15)),
    )
    mqtt_pub = MqttPublisher(off_delay_seconds=int(options.get("off_delay_seconds", 15)))
    if options.get("mqtt_discovery"):
        mqtt_pub.connect_from_supervisor()
    save_shots = bool(options.get("save_snapshots", True))
    snapshot_dir = str(options.get("snapshot_dir", "/media/camera/detector"))
    multi = len(cameras) > 1

    runners: list[tuple[CameraConfig, RtspReader, FrameDetector]] = []
    camera_names: dict[str, str] = {}
    for cam in cameras:
        cam_slug = slugify(cam.name)
        camera_names[cam_slug] = cam.name
        reader = RtspReader(inject_rtsp_credentials(cam.url, cam.username, cam.password))
        reader.start()

        def make_callback(c: CameraConfig):
            def _on_det(label: str, det: Detection, frame: np.ndarray, is_first: bool) -> None:
                now_ts = time.monotonic()
                publisher.publish_detection(c.name, label, det, now_ts)
                mqtt_pub.publish_detection(c.name, label, det, now_ts)
                if is_first and save_shots:
                    save_snapshot(snapshot_dir, c.name, label, frame, det, multi=multi)

            return _on_det

        detector = FrameDetector(model, cam, make_callback(cam))
        mqtt_pub.ensure_discovered(cam.name, detector.labels)
        runners.append((cam, reader, detector))

    print(f"Local Camera Detector started with model={model_name} threads={threads} cameras={[c.name for c in cameras]}")
    state = {slugify(c.name): {"last_number": 0, "last_status": -1e9, "had_video": None} for c in cameras}

    while True:
        now = time.monotonic()
        for cam, reader, detector in runners:
            st = state[slugify(cam.name)]
            video = reader.number > 0 and (now - reader.stamp) < 15.0
            if (now - st["last_status"]) >= STATUS_INTERVAL or video != st["had_video"]:
                if video != st["had_video"]:
                    print(time.strftime("%H:%M:%S"), f"[{cam.name}]", "video" if video else "no video")
                st["last_status"] = now
                st["had_video"] = video
                publisher.publish_status(
                    cam.name,
                    video=video,
                    ms=detector.average_ms(),
                    checks=detector.checks,
                    labels=detector.labels,
                    now=now,
                )
            if reader.number != st["last_number"] and reader.frame is not None:
                st["last_number"] = reader.number
                detector.step(reader.frame, now)

        publisher.expire_states(camera_names, now)
        mqtt_pub.expire_states(now)
        time.sleep(0.05)


if __name__ == "__main__":
    main()
