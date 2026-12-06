"""
Dataset loading and canonical 2-cell complex conversion for Modified Swiss Dwellings
(MSD), ResPlan, and deterministic metric architectural benchmark splits.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon
from torch.utils.data import Dataset

from physarch.config import UrbanContextConfig
from physarch.topology.cell_complex import RoomType, resample_polygon_uniform
from physarch.urban.microclimate import generate_synthetic_urban_canyons

_ROOM_LABEL_MAP = {
    "living": RoomType.LIVING,
    "livingroom": RoomType.LIVING,
    "living_room": RoomType.LIVING,
    "dining": RoomType.LIVING,
    "bedroom": RoomType.BEDROOM,
    "room": RoomType.BEDROOM,
    "master": RoomType.BEDROOM,
    "kitchen": RoomType.KITCHEN,
    "bath": RoomType.BATH,
    "bathroom": RoomType.BATH,
    "toilet": RoomType.BATH,
    "wc": RoomType.BATH,
    "corridor": RoomType.CORRIDOR,
    "hall": RoomType.CORRIDOR,
    "hallway": RoomType.CORRIDOR,
    "balcony": RoomType.BALCONY,
    "loggia": RoomType.BALCONY,
    "terrace": RoomType.BALCONY,
    "entry": RoomType.ENTRY,
    "entrance": RoomType.ENTRY,
    "foyer": RoomType.ENTRY,
}


def map_room_label(label: Any) -> int:
    if isinstance(label, int):
        return max(0, min(label, len(RoomType) - 1))
    key = str(label).strip().lower().replace(" ", "_")
    for k, v in _ROOM_LABEL_MAP.items():
        if k in key:
            return int(v)
    return int(RoomType.BEDROOM)


@dataclass
class FloorplanSample:
    """Single canonical floorplan coupled to an architectural brief & urban boundary."""

    vertices: torch.Tensor          # [K, M, 2]
    room_types: torch.Tensor        # [K]
    room_mask: torch.Tensor         # [K]
    target_areas: torch.Tensor      # [K] target room floor areas [m^2]
    envelope_extents: torch.Tensor  # [2] building half-width & half-depth [m]
    horizon_angles: torch.Tensor    # [S]
    wind_dir: torch.Tensor          # []
    uhi_delta: torch.Tensor         # []


def _extract_largest_poly_coords(geom_obj: Any) -> np.ndarray | None:
    if isinstance(geom_obj, str):
        geom_obj = wkt.loads(geom_obj)
    if isinstance(geom_obj, MultiPolygon):
        geom_obj = max(geom_obj.geoms, key=lambda g: g.area)
    if isinstance(geom_obj, Polygon):
        if geom_obj.is_empty or geom_obj.area < 0.5:
            return None
        return np.asarray(geom_obj.exterior.coords, dtype=np.float64)
    if isinstance(geom_obj, (list, tuple, np.ndarray)):
        arr = np.asarray(geom_obj, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
            return arr
    return None


def normalize_floorplan_rooms(
    raw_polys: list[np.ndarray],
    raw_types: list[int],
    max_rooms: int,
    vertices_per_room: int,
    max_half_extent_m: float = 11.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Center floorplan at origin, preserve metric scale (clamped only if exceeding site
    bounds), and resample every polygon uniformly to `vertices_per_room` CCW vertices.
    """
    valid_polys: list[np.ndarray] = []
    valid_types: list[int] = []
    for p, t in zip(raw_polys, raw_types):
        coords = _extract_largest_poly_coords(p)
        if coords is None:
            continue
        valid_polys.append(coords)
        valid_types.append(t)

    if len(valid_polys) < 2:
        return None
    if len(valid_polys) > max_rooms:
        valid_polys = valid_polys[:max_rooms]
        valid_types = valid_types[:max_rooms]

    all_pts = np.vstack(valid_polys)
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    span = np.max(np.abs(all_pts - center))
    scale = 1.0 if span <= max_half_extent_m else (max_half_extent_m / span)

    verts_out = np.zeros((max_rooms, vertices_per_room, 2), dtype=np.float32)
    types_out = np.zeros((max_rooms,), dtype=np.int64)
    mask_out = np.zeros((max_rooms,), dtype=bool)

    # Sort rooms deterministically by (room_type, centroid_x + centroid_y) for stable flow coupling
    paired = sorted(
        zip(valid_polys, valid_types),
        key=lambda item: (item[1], float(np.mean(item[0][:, 0]) + np.mean(item[0][:, 1]))),
    )

    for idx, (pts, rtype) in enumerate(paired):
        normed = (pts - center) * scale
        resampled = resample_polygon_uniform(normed, vertices_per_room)
        verts_out[idx] = resampled.astype(np.float32)
        types_out[idx] = rtype
        mask_out[idx] = True

    return verts_out, types_out, mask_out


def _generate_parametric_apartment(
    rng: np.random.Generator,
    max_rooms: int,
    vertices_per_room: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a clean, code-valid multi-zone apartment layout using recursive guillotine
    subdivision with realistic architectural proportions (used for offline verification
    and pretraining augmentation alongside MSD/ResPlan).
    """
    width = float(rng.uniform(10.0, 15.5))
    depth = float(rng.uniform(8.0, 12.5))
    corridor_y = float(rng.uniform(-1.0, 1.0))
    corridor_h = float(rng.uniform(1.4, 1.8))

    # Build contiguous non-overlapping 2-cells sharing exact partition walls
    x0, x1 = -0.5 * width, 0.5 * width
    y0, y1 = -0.5 * depth, 0.5 * depth
    yc_bot = corridor_y - 0.5 * corridor_h
    yc_top = corridor_y + 0.5 * corridor_h

    rooms: list[tuple[np.ndarray, int]] = []

    def rect_poly(xa: float, ya: float, xb: float, yb: float) -> np.ndarray:
        return np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], dtype=np.float64)

    # Central corridor + entry spine
    x_entry = x0 + float(rng.uniform(0.22, 0.34)) * width
    rooms.append((rect_poly(x0, yc_bot, x_entry, yc_top), int(RoomType.ENTRY)))
    rooms.append((rect_poly(x_entry, yc_bot, x1, yc_top), int(RoomType.CORRIDOR)))

    # South wing: Living + Kitchen (or Bedroom)
    split_s = x0 + float(rng.uniform(0.55, 0.68)) * width
    rooms.append((rect_poly(x0, y0, split_s, yc_bot), int(RoomType.LIVING)))
    rooms.append((rect_poly(split_s, y0, x1, yc_bot), int(RoomType.KITCHEN)))

    # North wing: 2-3 Bedrooms + Bathroom
    n_north = int(rng.integers(3, 5))
    xs = np.linspace(x0, x1, n_north + 1)
    north_types = [int(RoomType.BEDROOM)] * (n_north - 1) + [int(RoomType.BATH)]
    rng.shuffle(north_types)
    for i in range(n_north):
        rooms.append((rect_poly(float(xs[i]), yc_top, float(xs[i + 1]), y1), north_types[i]))

    # Random orthogonal rotation (0, 90, 180, 270 deg) for orientation diversity
    k_rot = int(rng.integers(0, 4))
    theta = k_rot * (0.5 * math.pi)
    rot_m = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])

    verts_out = np.zeros((max_rooms, vertices_per_room, 2), dtype=np.float32)
    types_out = np.zeros((max_rooms,), dtype=np.int64)
    mask_out = np.zeros((max_rooms,), dtype=bool)

    for idx, (poly, rtype) in enumerate(rooms[:max_rooms]):
        rotated = poly @ rot_m.T
        verts_out[idx] = resample_polygon_uniform(rotated, vertices_per_room).astype(np.float32)
        types_out[idx] = rtype
        mask_out[idx] = True

    return verts_out, types_out, mask_out


class FloorplanUrbanDataset(Dataset):
    """Dataset coupling canonical polygonal floorplans with urban canyon microclimates."""

    def __init__(
        self,
        records: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        urban_cfg: UrbanContextConfig,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.urban_cfg = urban_cfg
        n = len(records)
        self.horizon_angles, self.wind_dirs, self.uhi_offsets = generate_synthetic_urban_canyons(
            n, urban_cfg, seed=seed
        )

    @classmethod
    def from_parametric(
        cls,
        num_samples: int,
        max_rooms: int,
        vertices_per_room: int,
        urban_cfg: UrbanContextConfig,
        seed: int = 42,
    ) -> FloorplanUrbanDataset:
        rng = np.random.default_rng(seed)
        records = [
            _generate_parametric_apartment(rng, max_rooms, vertices_per_room)
            for _ in range(num_samples)
        ]
        return cls(records=records, urban_cfg=urban_cfg, seed=seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> FloorplanSample:
        verts, rtypes, rmask = self.records[idx]
        active_verts = verts[rmask]
        x, y = active_verts[..., 0], active_verts[..., 1]
        areas = np.zeros((verts.shape[0],), dtype=np.float32)
        if len(active_verts) > 0:
            a_act = 0.5 * np.abs(
                np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1)
            )
            areas[rmask] = a_act.astype(np.float32)
            flat_pts = active_verts.reshape(-1, 2)
            extents = np.maximum(np.max(np.abs(flat_pts), axis=0), 2.5).astype(np.float32)
        else:
            extents = np.array([6.0, 6.0], dtype=np.float32)

        return FloorplanSample(
            vertices=torch.from_numpy(verts),
            room_types=torch.from_numpy(rtypes),
            room_mask=torch.from_numpy(rmask),
            target_areas=torch.from_numpy(areas),
            envelope_extents=torch.from_numpy(extents),
            horizon_angles=self.horizon_angles[idx],
            wind_dir=self.wind_dirs[idx],
            uhi_delta=self.uhi_offsets[idx],
        )


def collate_floorplan_batch(batch: list[FloorplanSample]) -> dict[str, torch.Tensor]:
    return {
        "vertices": torch.stack([b.vertices for b in batch], dim=0),
        "room_types": torch.stack([b.room_types for b in batch], dim=0),
        "room_mask": torch.stack([b.room_mask for b in batch], dim=0),
        "target_areas": torch.stack([b.target_areas for b in batch], dim=0),
        "envelope_extents": torch.stack([b.envelope_extents for b in batch], dim=0),
        "horizon_angles": torch.stack([b.horizon_angles for b in batch], dim=0),
        "wind_dir": torch.stack([b.wind_dir for b in batch], dim=0),
        "uhi_delta": torch.stack([b.uhi_delta for b in batch], dim=0),
    }


def load_resplan_hf(
    split: str = "train",
    max_samples: int | None = None,
    max_rooms: int = 12,
    vertices_per_room: int = 8,
    urban_cfg: UrbanContextConfig | None = None,
    seed: int = 42,
    streaming: bool = True,
) -> FloorplanUrbanDataset:
    """
    Load vector floorplans from Hugging Face `Tristan12138/resplan-fp` and convert
    into canonical 2-cell complex tensors paired with urban canyon fields.
    """
    from datasets import load_dataset

    urban_cfg = urban_cfg or UrbanContextConfig()
    ds = load_dataset("Tristan12138/resplan-fp", split=split, streaming=streaming)
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for row in ds:
        if max_samples is not None and len(records) >= max_samples:
            break
        gt = row.get("gt")
        if isinstance(gt, str):
            gt = json.loads(gt)
        if not isinstance(gt, dict):
            continue

        rooms_data = gt.get("rooms")
        if not isinstance(rooms_data, list):
            continue

        frame = float(row.get("frame") or gt.get("meta", {}).get("frame") or 1024.0)
        px_to_m = 18.0 / max(frame, 1.0)  # Maps 1024px architectural canvas to realistic ~18m site

        raw_polys: list[np.ndarray] = []
        raw_types: list[int] = []
        for item in rooms_data:
            if not isinstance(item, dict):
                continue
            poly = item.get("polygon") or item.get("coords")
            lbl = item.get("label") or item.get("type") or "bedroom"
            if poly is not None:
                arr = np.asarray(poly, dtype=np.float64) * px_to_m
                raw_polys.append(arr)
                raw_types.append(map_room_label(lbl))

        normed = normalize_floorplan_rooms(raw_polys, raw_types, max_rooms, vertices_per_room)
        if normed is not None:
            records.append(normed)

    if not records:
        raise RuntimeError(
            "No valid floorplan records parsed from ResPlan; verify schema keys of the loaded split."
        )
    return FloorplanUrbanDataset(records=records, urban_cfg=urban_cfg, seed=seed)


def load_msd_hf(
    split: str = "train",
    max_samples: int | None = None,
    max_rooms: int = 12,
    vertices_per_room: int = 8,
    urban_cfg: UrbanContextConfig | None = None,
    seed: int = 42,
    streaming: bool = True,
) -> FloorplanUrbanDataset:
    """
    Load Modified Swiss Dwellings from Hugging Face `philippds/modified-swiss-dwellings-enriched`
    and extract residential apartments (grouped by `graph_out_apartment_id`) in exact meters.
    """
    import ast

    from datasets import load_dataset

    urban_cfg = urban_cfg or UrbanContextConfig()
    ds = load_dataset(
        "philippds/modified-swiss-dwellings-enriched", split=split, streaming=streaming
    )
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def _parse_field(val: Any) -> list[Any]:
        if isinstance(val, list):
            return val
        if isinstance(val, str):
            try:
                return json.loads(val)
            except json.JSONDecodeError:
                return ast.literal_eval(val)
        return []

    for row in ds:
        if max_samples is not None and len(records) >= max_samples:
            break
        geoms = _parse_field(row.get("graph_out_geometry"))
        subtypes = _parse_field(row.get("graph_out_subtype"))
        apt_ids = _parse_field(row.get("graph_out_apartment_id"))
        usages = _parse_field(row.get("graph_out_unit_usage"))

        if not geoms:
            continue

        # Group rooms by residential apartment id so each sample is a cohesive unit
        by_apt: dict[str, tuple[list[np.ndarray], list[int]]] = {}
        for idx, g in enumerate(geoms):
            usage = str(usages[idx]) if idx < len(usages) else "RESIDENTIAL"
            apt_id = apt_ids[idx] if idx < len(apt_ids) else None
            if apt_id is None or "PUBLIC" in usage.upper():
                continue
            apt_key = str(apt_id)
            lbl = subtypes[idx] if idx < len(subtypes) else "ROOM"
            bucket = by_apt.setdefault(apt_key, ([], []))
            bucket[0].append(np.asarray(g, dtype=np.float64))
            bucket[1].append(map_room_label(lbl))

        for raw_polys, raw_types in by_apt.values():
            if len(raw_polys) < 3 or len(raw_polys) > max_rooms:
                continue
            normed = normalize_floorplan_rooms(raw_polys, raw_types, max_rooms, vertices_per_room)
            if normed is not None:
                records.append(normed)
                if max_samples is not None and len(records) >= max_samples:
                    break

    if not records:
        raise RuntimeError(
            "No valid floorplan records parsed from MSD; verify geometry column names of the split."
        )
    return FloorplanUrbanDataset(records=records, urban_cfg=urban_cfg, seed=seed)
