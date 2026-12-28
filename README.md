# Local Camera Detector — Home Assistant Add-on

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Ultra-lightweight **local person, pet, and object detection** for RTSP cameras in Home Assistant — running purely on CPU (e.g., Raspberry Pi 5 at **~2% idle CPU** and **~150 ms/check**) with **no NVR, no cloud, no GPU/Coral, and no MQTT broker required**.

## Why this add-on?

If you already have 1–4 RTSP cameras and just want reliable local `binary_sensor` occupancy/detection triggers in Home Assistant without setting up a full NVR (Frigate + Mosquitto + continuous recording + Coral/Hailo hardware), this add-on installs in 2 minutes:

- **Motion-gated inference:** Runs `YOLOX` (Apache-2.0) on ONNX Runtime CPU *only* when pixels actually change — ~2% CPU while idle on Raspberry Pi 5.
- **Zero-YAML & Zero-MQTT by default:** Automatically publishes `binary_sensor.camera_detector_<camera>_<class>`, `binary_sensor.camera_detector_<camera>_video`, `sensor.camera_detector_<camera>_inference_ms`, and `camera_detector` events via the Home Assistant Supervisor API. Optional **MQTT Discovery** is also built in.
- **Works across camera mounts & lighting:**
  - Global frame-change immunity (handles PTZ camera pans and room light switches without false static-object triggers).
  - Class-aware Non-Maximum Suppression (NMS) + multi-frame temporal confirmation (`3/4` for people, `2/3` for pets).
  - Mount-agnostic false-alarm filters: close-up lens-occlusion guard (pets sniffing the lens), bottom-edge cropped-blob filter, and cross-class pet-vs-person disambiguation.
  - Optional normalized include/exclude zones per camera.
- **Multi-camera & any COCO class:** Share one ONNX session across multiple cameras; detect `person`, `cat`, `dog`, `car`, `bicycle`, `bird`, etc., with optional class aliases (e.g. `dog -> cat`).

## Installation (Home Assistant Add-on Store)

1. In Home Assistant, open **Settings → Add-ons → Add-on Store → ⋮ → Repositories**.
2. Add `https://github.com/sfrnw/ha-camera-detector`.
3. Install **Local Camera Detector**, paste your camera's low-res RTSP sub-stream (e.g. `360p` or `480p`), and click **Start**.

## Configuration Example

```yaml
model: yolox_tiny # yolox_nano | yolox_tiny | yolox_s
threads: 2
publish_states: true
publish_events: true
event_name: camera_detector
off_delay_seconds: 15
save_snapshots: true
snapshot_dir: /media/camera/detector
mqtt_discovery: false
cameras:
  - name: living_room
    url: rtsp://192.168.1.50:8554/ch3
    username: camera_user
    password: camera_password
    classes:
      - person
      - cat
    thresholds:
      person: 0.55
      cat: 0.45
    class_aliases:
      dog: cat # optional: treat dog detections as cat in a cat-only home
    pet_person_disambiguation: true
    filter_edge_blobs: true
    max_person_area_ratio: 0.55
    min_area_ratio: 0.002
    include_zones: [] # e.g. ["0.0,0.1,1.0,1.0"]
    exclude_zones: [] # e.g. ["0.8,0.0,1.0,0.4"]
```

## Home Assistant Entities & Events

Out of the box (no YAML needed):
- `binary_sensor.camera_detector_<camera>_person` (`device_class: occupancy`)
- `binary_sensor.camera_detector_<camera>_cat` (or any configured class)
- `binary_sensor.camera_detector_<camera>_video` (`device_class: connectivity`)
- `sensor.camera_detector_<camera>_inference_ms`

Event `camera_detector`:
```json
{
  "camera": "living_room",
  "type": "person",
  "score": 0.87,
  "box": [291, 1, 367, 199]
}
```

## Offline Evaluation & Tests

```bash
pip install pytest numpy onnxruntime opencv-python-headless
pytest
python scripts/eval_videos.py --model path/to/yolox_tiny.onnx clip1.mp4 clip2.mp4
```

## License & Attribution

- Add-on code: **Apache-2.0**
- Detection models: **Megvii YOLOX** (`yolox_nano`, `yolox_tiny`, `yolox_s`) — **Apache-2.0**
