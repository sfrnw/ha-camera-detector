# Changelog

## 2.0.1

- Added optional `min_person_height_ratio` per-camera filter (default `0.0`, disabled) to suppress small distant pets or hanging coats on low-mounted cameras without affecting high mounts.
- Improved PTZ pan immunity: lowered global motion threshold (`0.55` -> `0.45`) and cleared confirmation history on global scene changes.
- Tightened bottom-edge blob rejection (`aspect < 1.15`, `height < 35%`).

## 2.0.0

- Multi-camera support sharing a single thread-safe ONNX Runtime session.
- Configurable COCO classes and optional class aliases (removed hardcoded `dog -> cat`).
- Class-aware Non-Maximum Suppression (NMS).
- Global frame-change immunity for PTZ camera pans and room light switches.
- Mount-agnostic false-alarm filters (replaces low-camera `person_height` heuristic): close-up lens-occlusion guard, bottom-edge wide-blob filter, cross-class pet/person disambiguation, and normalized include/exclude zones.
- Zero-YAML Home Assistant state publishing (`binary_sensor` + `sensor`) alongside `camera_detector` events, plus optional MQTT Discovery.
- Multi-architecture (`aarch64`, `amd64`) and build-time download of official Apache-2.0 YOLOX weights.
