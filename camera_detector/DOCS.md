# Local Camera Detector

Lightweight local object detection for Home Assistant RTSP cameras powered by **YOLOX (Apache-2.0)** on **ONNX Runtime CPU**.

## Quick Start

1. Point `url` to your camera's **sub-stream** (e.g. `360p` or `480p` RTSP) to keep CPU usage minimal.
2. Choose `classes` (any COCO class: `person`, `cat`, `dog`, `car`, `bicycle`, `motorcycle`, `bird`, etc.).
3. Start the add-on. Entities appear automatically as `binary_sensor.camera_detector_<name>_<class>`.

## Tuning Tips

- **Different camera mounting heights:** All built-in filters are mount-agnostic (ceiling, wall, or low shelf). If you mount a camera very close to a doorway where real people fill more than half the frame, raise `max_person_area_ratio` (e.g. `0.75`).
- **Ignoring moving trees/TVs/plants:** Add normalized `x1,y1,x2,y2` rectangles in `exclude_zones`, e.g. `"0.75,0.0,1.0,0.5"`.
- **Single-pet homes:** If your cat occasionally scores as `dog`, set `class_aliases: { dog: cat }`.
- **MQTT Discovery:** Set `mqtt_discovery: true` if you run the Mosquitto broker add-on and want persistent Home Assistant devices in the MQTT integration.
