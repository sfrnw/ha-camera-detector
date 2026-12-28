"""COCO 80-class definitions and configurable alias resolution."""
from __future__ import annotations

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

NAME_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(COCO_CLASSES)}
PET_CLASSES: frozenset[str] = frozenset({"cat", "dog"})


def build_class_map(
    target_classes: list[str],
    aliases: dict[str, str] | None = None,
) -> dict[int, str]:
    """Map COCO class indices to logical output class names.

    Example:
        target_classes=["person", "cat"], aliases={"dog": "cat"}
        -> {0: "person", 15: "cat", 16: "cat"}
    """
    class_map: dict[int, str] = {}
    for cls in target_classes:
        key = cls.strip().lower()
        if key not in NAME_TO_INDEX:
            raise ValueError(f"Unknown COCO class: {cls!r}")
        class_map[NAME_TO_INDEX[key]] = key

    for src, dst in (aliases or {}).items():
        src_key = src.strip().lower()
        dst_key = dst.strip().lower()
        if not dst_key:
            continue
        if src_key not in NAME_TO_INDEX:
            raise ValueError(f"Unknown COCO alias source class: {src!r}")
        if dst_key not in set(class_map.values()):
            continue
        class_map[NAME_TO_INDEX[src_key]] = dst_key

    return class_map
