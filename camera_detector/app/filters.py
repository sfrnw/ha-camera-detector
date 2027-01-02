"""Mount-agnostic geometry, zone, and pet/person disambiguation filters."""
from __future__ import annotations

from dataclasses import dataclass, field

from .coco import PET_CLASSES
from .model import Detection

Zone = tuple[float, float, float, float]  # normalized (x1, y1, x2, y2) in [0.0, 1.0]


@dataclass
class FilterConfig:
    """Per-camera filtering options designed to work across ceiling, wall, and shelf mounts."""

    min_area_ratio: float = 0.002
    min_person_height_ratio: float = 0.0
    max_person_area_ratio: float = 0.55
    filter_edge_blobs: bool = True
    pet_person_disambiguation: bool = True
    pet_doubtful_score: float = 0.20
    pet_share_ratio: float = 0.45
    include_zones: list[Zone] = field(default_factory=list)
    exclude_zones: list[Zone] = field(default_factory=list)


def parse_zones(raw_zones: list[str] | None) -> list[Zone]:
    """Parse normalized rectangle zone strings like '0.0,0.2,1.0,1.0'."""
    zones: list[Zone] = []
    for item in raw_zones or []:
        text = str(item).strip()
        if not text:
            continue
        parts = [float(p.strip()) for p in text.split(",")]
        if len(parts) != 4:
            raise ValueError(f"Zone must have 4 comma-separated floats 'x1,y1,x2,y2', got: {item!r}")
        x1, y1, x2, y2 = parts
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(f"Zone coordinates must be normalized in [0, 1] with x1<x2 and y1<y2: {item!r}")
        zones.append((x1, y1, x2, y2))
    return zones


def overlap_min(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Shared area divided by the smaller box's area."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return (width * height) / min(area_a, area_b)


def comparable_size(a: tuple[int, int, int, int], b: tuple[int, int, int, int], min_ratio: float = 0.4) -> bool:
    """True when two boxes are roughly the same size (so a small pet next to a person's legs does not hide them)."""
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return min(area_a, area_b) > min_ratio * max(area_a, area_b)


def _in_zone(box: tuple[int, int, int, int], frame_w: int, frame_h: int, zone: Zone) -> bool:
    cx = ((box[0] + box[2]) / 2.0) / max(1, frame_w)
    cy = ((box[1] + box[3]) / 2.0) / max(1, frame_h)
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


def passes_zones(box: tuple[int, int, int, int], frame_w: int, frame_h: int, cfg: FilterConfig) -> bool:
    if cfg.include_zones and not any(_in_zone(box, frame_w, frame_h, z) for z in cfg.include_zones):
        return False
    if cfg.exclude_zones and any(_in_zone(box, frame_w, frame_h, z) for z in cfg.exclude_zones):
        return False
    return True


def is_valid_person_geometry(
    box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    cfg: FilterConfig,
) -> bool:
    """Mount-agnostic sanity checks for person detections.

    Rejects:
    - Close-up lens occlusions (e.g. a pet sniffing the lens, filling >55% of the frame,
      or >45% of the frame while wider than tall).
    - Small horizontal blobs cropped right against the bottom frame edge
      (e.g. a pet's back peeking up from below the lens), without hurting standing/walking
      people viewed from high wall or ceiling mounts.
    """
    bw = max(1, box[2] - box[0])
    bh = max(1, box[3] - box[1])
    frame_area = max(1, frame_w * frame_h)
    area_ratio = (bw * bh) / frame_area
    aspect = bh / bw  # >1.0 means taller than wide

    if cfg.min_person_height_ratio > 0.0 and (bh / max(1, frame_h)) < cfg.min_person_height_ratio:
        return False
    if area_ratio > cfg.max_person_area_ratio:
        return False
    if area_ratio > 0.45 and aspect < 1.0:
        return False

    if cfg.filter_edge_blobs:
        touches_bottom = box[3] >= 0.96 * frame_h
        is_flat_and_small = aspect < 1.15 and (bh / max(1, frame_h)) < 0.35
        if touches_bottom and is_flat_and_small:
            return False

    return True


def filter_detections(
    found: dict[str, list[Detection]],
    thresholds: dict[str, float],
    frame_shape: tuple[int, ...],
    cfg: FilterConfig,
) -> dict[str, list[Detection]]:
    """Apply area, zone, mount-agnostic person geometry, and pet/person disambiguation filters."""
    frame_h, frame_w = frame_shape[:2]
    frame_area = max(1, frame_w * frame_h)

    cleaned: dict[str, list[Detection]] = {}
    for label, dets in found.items():
        valid: list[Detection] = []
        for det in dets:
            bw = det.box[2] - det.box[0]
            bh = det.box[3] - det.box[1]
            if (bw * bh) / frame_area < cfg.min_area_ratio:
                continue
            if not passes_zones(det.box, frame_w, frame_h, cfg):
                continue
            valid.append(det)
        cleaned[label] = valid

    if "person" in cleaned:
        cleaned["person"] = [
            det for det in cleaned["person"] if is_valid_person_geometry(det.box, frame_w, frame_h, cfg)
        ]

    # Cross-class pet/person disambiguation (works at any camera mounting height/angle)
    pet_labels = [label for label in cleaned if label in PET_CLASSES]
    if cfg.pet_person_disambiguation and "person" in cleaned and pet_labels:
        all_pets: list[Detection] = [pet for label in pet_labels for pet in cleaned[label]]
        kept_people: list[Detection] = []
        reclassified_pets: dict[str, list[Detection]] = {}

        for person in cleaned["person"]:
            best_pet: Detection | None = None
            for pet in all_pets:
                if (
                    pet.score >= cfg.pet_share_ratio * person.score
                    and overlap_min(person.box, pet.box) > 0.55
                    and comparable_size(person.box, pet.box)
                ):
                    if best_pet is None or pet.score > best_pet.score:
                        best_pet = pet
            if best_pet is not None:
                reclassified_pets.setdefault(best_pet.label, []).append(
                    Detection(label=best_pet.label, score=max(best_pet.score, person.score * 0.8), box=person.box)
                )
            else:
                kept_people.append(person)

        cleaned["person"] = kept_people
        for pet_label in pet_labels:
            limit = thresholds.get(pet_label, 0.45)
            cleaned[pet_label] = [
                det for det in cleaned[pet_label] if det.score >= limit
            ] + reclassified_pets.get(pet_label, [])
    else:
        for label in list(cleaned):
            limit = thresholds.get(label, 0.5)
            cleaned[label] = [det for det in cleaned[label] if det.score >= limit]

    return cleaned
