"""Unit tests for Local Camera Detector (mount-agnostic filters, NMS, motion gate, HA publishers)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "camera_detector"))

from app.coco import build_class_map  # noqa: E402
from app.filters import FilterConfig, filter_detections, is_valid_person_geometry, parse_zones  # noqa: E402
from app.ha_client import HomeAssistantPublisher, build_mqtt_discovery_payload, slugify  # noqa: E402
from app.main import load_camera_configs  # noqa: E402
from app.model import Detection, iou, nms  # noqa: E402
from app.motion import MotionGate, box_is_moving  # noqa: E402
from app.pipeline import CameraConfig, FrameDetector, inject_rtsp_credentials  # noqa: E402


def test_coco_class_map_and_optional_aliases():
    assert build_class_map(["person", "cat"]) == {0: "person", 15: "cat"}
    assert build_class_map(["person", "cat"], {"dog": "cat"}) == {0: "person", 15: "cat", 16: "cat"}
    # Alias targeting a class not in target_classes is ignored
    assert build_class_map(["person"], {"dog": "cat"}) == {0: "person"}
    with pytest.raises(ValueError):
        build_class_map(["unicorn"])


def test_nms_removes_overlapping_duplicates():
    dets = [
        Detection("person", 0.85, (100, 10, 200, 300)),
        Detection("person", 0.82, (102, 12, 198, 298)),
        Detection("person", 0.70, (400, 50, 480, 280)),
    ]
    kept = nms(dets, iou_threshold=0.45)
    assert len(kept) == 2
    assert kept[0].score == 0.85
    assert kept[1].score == 0.70
    assert iou(dets[0].box, dets[1].box) > 0.8


def test_mount_agnostic_person_geometry():
    cfg = FilterConfig()
    # Real walking person (mid-room, shelf camera)
    assert is_valid_person_geometry((291, 1, 367, 199), 640, 360, cfg)
    # Real person walking close to camera (37% area, tall aspect 1.43)
    assert is_valid_person_geometry((53, 1, 296, 349), 640, 360, cfg)
    # Real person viewed from a high ceiling camera far down in the frame (y2=320, height=90 -> h/y2=0.28!)
    # Old low-camera person_height rule rejected this; new mount-agnostic filter MUST accept it!
    assert is_valid_person_geometry((300, 230, 345, 320), 640, 360, cfg)
    # False alarm 19:10: cat's back peeking up at very bottom edge (small, wide, touches bottom)
    assert not is_valid_person_geometry((352, 301, 450, 358), 640, 360, cfg)
    # False alarm 20:28: cat sniffing lens in dark (65% of entire frame, wide aspect 0.83)
    assert not is_valid_person_geometry((208, 1, 635, 354), 640, 360, cfg)
    # Optional min_person_height_ratio rejects distant cats and hanging coats (~96-122px)
    cfg_h = FilterConfig(min_person_height_ratio=0.34)
    assert not is_valid_person_geometry((295, 1, 339, 97), 640, 360, cfg_h)
    assert not is_valid_person_geometry((193, 85, 233, 183), 640, 360, cfg_h)
    assert is_valid_person_geometry((372, 0, 418, 127), 640, 360, cfg_h)


def test_pet_person_disambiguation_works_at_any_height():
    cfg = FilterConfig(pet_person_disambiguation=True)
    # False alarm 18:33: cat box overlaps person box with comparable area and cat score >= 0.45 * person
    found = {
        "person": [Detection("person", 0.71, (211, 200, 346, 339))],
        "cat": [Detection("cat", 0.50, (215, 202, 347, 335))],
    }
    res = filter_detections(found, {"person": 0.55, "cat": 0.45}, (360, 640, 3), cfg)
    assert res["person"] == []
    assert len(res["cat"]) >= 1

    # Small cat right next to a tall person's legs must NOT hide the person
    found2 = {
        "person": [Detection("person", 0.85, (200, 20, 310, 340))],
        "cat": [Detection("cat", 0.65, (210, 270, 280, 335))],
    }
    res2 = filter_detections(found2, {"person": 0.55, "cat": 0.45}, (360, 640, 3), cfg)
    assert len(res2["person"]) == 1
    assert len(res2["cat"]) == 1


def test_zones_filtering():
    cfg = FilterConfig(
        include_zones=parse_zones(["0.1,0.0,0.9,1.0"]),
        exclude_zones=parse_zones(["0.7,0.0,0.9,0.5"]),
    )
    found = {
        "person": [
            Detection("person", 0.85, (200, 50, 280, 250)),  # inside include, outside exclude -> kept
            Detection("person", 0.85, (5, 50, 40, 250)),     # outside include -> dropped
            Detection("person", 0.85, (480, 20, 540, 150)),  # inside exclude -> dropped
        ]
    }
    res = filter_detections(found, {"person": 0.55}, (360, 640, 3), cfg)
    assert len(res["person"]) == 1
    assert res["person"][0].box == (200, 50, 280, 250)


def test_motion_gate_detects_local_vs_global_change():
    gate = MotionGate()
    base = np.full((360, 640, 3), 50, dtype=np.uint8)
    assert gate.update(base).changed_ratio == 0.0

    # Local motion in one patch
    moved = base.copy()
    moved[100:220, 200:260] = 200
    res = gate.update(moved)
    assert not res.is_global_change
    assert res.changed_ratio > 0.01
    assert box_is_moving(res.mask, (200, 100, 260, 220), moved.shape)
    assert not box_is_moving(res.mask, (10, 10, 80, 80), moved.shape)

    # Global lighting flip / PTZ pan
    bright = np.full((360, 640, 3), 220, dtype=np.uint8)
    res_global = gate.update(bright)
    assert res_global.is_global_change


def test_frame_detector_confirmation_and_cooldown():
    class FakeModel:
        def __init__(self):
            self.calls = 0

        def detect(self, image, class_map, thresholds):
            self.calls += 1
            return {"person": [Detection("person", 0.88, (200, 40, 280, 240))]}

    hits = []
    cfg = CameraConfig(name="front", url="", classes=["person"], thresholds={"person": 0.55})
    det = FrameDetector(FakeModel(), cfg, lambda label, d, frame, first: hits.append((label, d.score, first)))

    base = np.full((360, 640, 3), 40, dtype=np.uint8)
    det.step(base, 0.0)
    # 3 consecutive moving frames spaced by 0.4s -> should fire on 3rd check
    for i in range(1, 5):
        f = base.copy()
        f[40:240, 200 + i * 5 : 280 + i * 5] = 200
        det.step(f, i * 0.4)

    assert len(hits) == 1
    assert hits[0] == ("person", 0.88, True)


def test_ha_publisher_states_events_and_mqtt_discovery():
    posted: list[tuple[str, dict]] = []
    pub = HomeAssistantPublisher(token="test", publish_events=True, publish_states=True, off_delay_seconds=10)
    pub._post = lambda path, payload: posted.append((path, payload))  # type: ignore[method-assign]

    pub.publish_detection("Living Room", "person", Detection("person", 0.87, (10, 20, 30, 40)), now=100.0)
    assert posted[0][0] == "/events/camera_detector"
    assert posted[0][1]["type"] == "person"
    assert posted[1][0] == "/states/binary_sensor.camera_detector_living_room_person"
    assert posted[1][1]["state"] == "on"

    pub.expire_states({"living_room": "Living Room"}, now=111.0)
    assert posted[-1][0] == "/states/binary_sensor.camera_detector_living_room_person"
    assert posted[-1][1]["state"] == "off"

    topic, payload = build_mqtt_discovery_payload("Living Room", "cat")
    assert topic == "homeassistant/binary_sensor/camera_detector_living_room/cat/config"
    assert payload["device_class"] == "occupancy"
    assert slugify("Living Room #1!") == "living_room_1"


def test_load_camera_configs_supports_v1_and_v2():
    v1 = load_camera_configs({"url": "rtsp://1.2.3.4/ch3", "username": "u", "password": "p", "person_score": 0.6})
    assert len(v1) == 1
    assert v1[0].thresholds["person"] == 0.6
    assert inject_rtsp_credentials("rtsp://1.2.3.4/ch3", "u", "p@s") == "rtsp://u:p%40s@1.2.3.4/ch3"

    v2 = load_camera_configs(
        {
            "cameras": [
                {"name": "entry", "url": "rtsp://1.2.3.4/ch3", "classes": ["person", "dog"]},
                {"name": "yard", "url": "rtsp://1.2.3.5/ch2", "classes": ["person", "car"]},
            ]
        }
    )
    assert [c.name for c in v2] == ["entry", "yard"]
