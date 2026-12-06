"""
Differentiable 2-cell complex geometry and topological boundary operators.

A floorplan with K polygonal zones (each parameterized by M ordered boundary
vertices) induces a continuous differentiable relaxation of a 2-cell complex
K = (V, E, F), alongside exact discrete boundary matrices B_1, B_2 satisfying
the chain-complex identity B_1 @ B_2 = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch
import torch.nn.functional as F


class RoomType(IntEnum):
    LIVING = 0
    BEDROOM = 1
    KITCHEN = 2
    BATH = 3
    CORRIDOR = 4
    BALCONY = 5
    ENTRY = 6


HABITABLE_MASK = (True, True, True, False, False, False, False)
DAYLIGHT_REQUIRED_MASK = (True, True, False, False, False, False, False)
INTERNAL_GAIN_MULTIPLIER = (1.15, 0.85, 1.80, 0.70, 0.35, 0.0, 0.40)


@dataclass
class PolygonGeometry:
    """Differentiable per-zone and per-edge geometric descriptors."""

    areas: torch.Tensor          # [B, K] positive area [m^2]
    signed_areas: torch.Tensor   # [B, K] signed shoelace area [m^2]
    centroids: torch.Tensor      # [B, K, 2] [m]
    edge_midpoints: torch.Tensor # [B, K, M, 2] [m]
    edge_lengths: torch.Tensor   # [B, K, M] [m]
    edge_tangents: torch.Tensor  # [B, K, M, 2] unit tangent
    edge_normals: torch.Tensor   # [B, K, M, 2] unit outward normal (for CCW loops)
    perimeters: torch.Tensor     # [B, K] [m]


@dataclass
class WallIncidence:
    """Differentiable decomposition of 1-cell walls into interior vs. exterior."""

    shared_lengths: torch.Tensor    # [B, K, K] symmetric shared wall length [m]
    exterior_lengths: torch.Tensor  # [B, K, M] exposed exterior length per edge [m]
    exterior_total: torch.Tensor    # [B, K] total exterior perimeter per zone [m]


@dataclass
class DiscreteCellComplex:
    """Exact discrete 2-cell complex extracted from snapped polygon coordinates."""

    vertices: np.ndarray        # [V, 2]
    edges: np.ndarray           # [E, 2] directed vertex index pairs
    faces: list[list[int]]      # per-zone cyclic edge indices
    b1: np.ndarray              # [V, E] vertex-edge boundary operator
    b2: np.ndarray              # [E, F] edge-face boundary operator
    is_exterior_edge: np.ndarray  # [E] bool


def resample_polygon_uniform(coords: np.ndarray, num_vertices: int) -> np.ndarray:
    """
    Resample a closed 2D polygon boundary uniformly by arc length to `num_vertices`
    ordered counter-clockwise vertices.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Polygon must have at least 3 vertices.")
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]

    # Ensure counter-clockwise orientation via shoelace sign
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed_area < 0:
        pts = pts[::-1].copy()

    # Canonicalize cyclic starting vertex to bottom-leftmost corner (min x + y)
    # to remove arbitrary polygon loop phase ambiguity across datasets.
    start_idx = int(np.argmin(pts[:, 0] + pts[:, 1] + 1e-6 * pts[:, 0]))
    if start_idx != 0:
        pts = np.roll(pts, -start_idx, axis=0)

    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-8:
        return np.repeat(pts[0:1], num_vertices, axis=0)

    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total_len, num_vertices, endpoint=False)
    out = np.empty((num_vertices, 2), dtype=np.float64)
    for idx, s in enumerate(targets):
        seg_idx = int(np.searchsorted(cum_len, s, side="right")) - 1
        seg_idx = max(0, min(seg_idx, len(seg_lens) - 1))
        denom = max(seg_lens[seg_idx], 1e-12)
        alpha = (s - cum_len[seg_idx]) / denom
        out[idx] = closed[seg_idx] + alpha * diffs[seg_idx]
    return out


def compute_polygon_geometry(
    vertices: torch.Tensor,
    room_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> PolygonGeometry:
    """
    Compute differentiable polygon geometry from vertex tensor `vertices` [B, K, M, 2].
    """
    v_next = torch.roll(vertices, shifts=-1, dims=-2)
    x0, y0 = vertices[..., 0], vertices[..., 1]
    x1, y1 = v_next[..., 0], v_next[..., 1]

    cross = x0 * y1 - x1 * y0                      # [B, K, M]
    signed_areas = 0.5 * cross.sum(dim=-1)         # [B, K]
    # Smooth absolute value to keep gradients bounded near zero-area transitions
    areas = torch.sqrt(signed_areas.square() + eps)

    # Shoelace centroid weighted by cross terms; falls back smoothly toward vertex mean
    cx_num = ((x0 + x1) * cross).sum(dim=-1)
    cy_num = ((y0 + y1) * cross).sum(dim=-1)
    denom = 6.0 * torch.where(
        signed_areas >= 0,
        signed_areas + eps,
        signed_areas - eps,
    )
    centroids_shoelace = torch.stack([cx_num / denom, cy_num / denom], dim=-1)
    centroids_mean = vertices.mean(dim=-2)
    blend = torch.sigmoid((areas - 0.1) * 10.0).unsqueeze(-1)
    centroids = blend * centroids_shoelace + (1.0 - blend) * centroids_mean

    edge_vecs = v_next - vertices                  # [B, K, M, 2]
    edge_lengths = torch.sqrt((edge_vecs.square()).sum(dim=-1) + eps)
    edge_tangents = edge_vecs / edge_lengths.unsqueeze(-1)
    # For CCW loops, outward normal is (dy, -dx) / len; flip sign if CW
    orient_sign = torch.tanh(signed_areas * 10.0).unsqueeze(-1).unsqueeze(-1)
    raw_normals = torch.stack([edge_tangents[..., 1], -edge_tangents[..., 0]], dim=-1)
    edge_normals = raw_normals * orient_sign
    edge_midpoints = 0.5 * (vertices + v_next)
    perimeters = edge_lengths.sum(dim=-1)

    if room_mask is not None:
        m = room_mask.to(vertices.dtype)
        areas = areas * m
        signed_areas = signed_areas * m
        perimeters = perimeters * m

    return PolygonGeometry(
        areas=areas,
        signed_areas=signed_areas,
        centroids=centroids,
        edge_midpoints=edge_midpoints,
        edge_lengths=edge_lengths,
        edge_tangents=edge_tangents,
        edge_normals=edge_normals,
        perimeters=perimeters,
    )


def compute_wall_incidence(
    vertices: torch.Tensor,
    geom: PolygonGeometry,
    room_mask: torch.Tensor,
    normal_sigma_m: float = 0.25,
    align_temp: float = 0.08,
) -> WallIncidence:
    """
    Compute differentiable shared-wall contact lengths across zone pairs and remaining
    exposed exterior facade lengths per edge.

    Two edges share a partition wall when their unit outward normals are anti-parallel,
    their normal separation is small, and their tangential intervals overlap.
    """
    bsz, k_max, m_pts, _ = vertices.shape
    num_edges = k_max * m_pts
    device = vertices.device
    dtype = vertices.dtype

    p_start = vertices.reshape(bsz, num_edges, 2)
    p_end = torch.roll(vertices, shifts=-1, dims=-2).reshape(bsz, num_edges, 2)
    t_hat = geom.edge_tangents.reshape(bsz, num_edges, 2)
    n_hat = geom.edge_normals.reshape(bsz, num_edges, 2)
    mids = geom.edge_midpoints.reshape(bsz, num_edges, 2)
    lengths = geom.edge_lengths.reshape(bsz, num_edges)

    # Anti-parallel normal alignment: -(n_a . n_b) close to 1
    dot_n = torch.bmm(n_hat, n_hat.transpose(1, 2))  # [B, E, E]
    align_score = torch.sigmoid((-dot_n - 0.80) / align_temp)

    # Normal distance between midpoints along n_a
    delta_mid = mids.unsqueeze(1) - mids.unsqueeze(2)  # [B, E, E, 2] (b - a)
    d_perp = (delta_mid * n_hat.unsqueeze(2)).sum(dim=-1)
    perp_score = torch.exp(-0.5 * (d_perp / normal_sigma_m).square())

    # Tangential projection of edge b endpoints onto edge a's local coordinate [0, L_a]
    rel_b1 = p_start.unsqueeze(1) - p_start.unsqueeze(2)  # [B, E, E, 2]
    rel_b2 = p_end.unsqueeze(1) - p_start.unsqueeze(2)
    u1 = (rel_b1 * t_hat.unsqueeze(2)).sum(dim=-1)
    u2 = (rel_b2 * t_hat.unsqueeze(2)).sum(dim=-1)
    u_min = torch.minimum(u1, u2)
    u_max = torch.maximum(u1, u2)

    len_a = lengths.unsqueeze(2)
    overlap_raw = torch.minimum(u_max, len_a) - torch.maximum(u_min, torch.zeros_like(len_a))
    overlap = F.softplus(overlap_raw * 12.0) / 12.0

    # Mask out same-room edges and inactive padded rooms
    edge_room_mask = room_mask.unsqueeze(-1).expand(bsz, k_max, m_pts).reshape(bsz, num_edges).to(dtype)
    valid_pair = edge_room_mask.unsqueeze(2) * edge_room_mask.unsqueeze(1)
    room_ids = torch.arange(k_max, device=device).unsqueeze(-1).expand(k_max, m_pts).reshape(num_edges)
    diff_room = (room_ids.unsqueeze(1) != room_ids.unsqueeze(0)).to(dtype).unsqueeze(0)

    pair_weight = align_score * perp_score * overlap * valid_pair * diff_room
    # Symmetrize pairwise shared length and cap each edge's shared total by its own length
    pair_sym = 0.5 * (pair_weight + pair_weight.transpose(1, 2))

    raw_edge_shared = pair_sym.sum(dim=-1)  # [B, E]
    scale = torch.clamp(lengths / (raw_edge_shared + 1e-6), max=1.0)
    pair_capped = pair_sym * scale.unsqueeze(2) * scale.unsqueeze(1)

    edge_shared_capped = pair_capped.sum(dim=-1).reshape(bsz, k_max, m_pts)
    exterior_lengths = F.relu(geom.edge_lengths - edge_shared_capped) * room_mask.unsqueeze(-1).to(dtype)
    exterior_total = exterior_lengths.sum(dim=-1)

    # Aggregate [B, E, E] -> [B, K, K]
    pair_4d = pair_capped.reshape(bsz, k_max, m_pts, k_max, m_pts)
    shared_lengths = pair_4d.sum(dim=(2, 4))
    shared_lengths = 0.5 * (shared_lengths + shared_lengths.transpose(1, 2))

    return WallIncidence(
        shared_lengths=shared_lengths,
        exterior_lengths=exterior_lengths,
        exterior_total=exterior_total,
    )


def extract_discrete_cell_complex(
    polygons: list[np.ndarray],
    snap_tol_m: float = 0.15,
) -> DiscreteCellComplex:
    """
    Construct an exact discrete 2-cell complex (V, E, F) from a list of 2D room polygons,
    snapping near-coincident vertices and verifying the chain identity B1 @ B2 = 0.
    """
    snapped_pts: list[np.ndarray] = []

    def get_vertex_id(pt: np.ndarray) -> int:
        for idx, existing in enumerate(snapped_pts):
            if np.linalg.norm(pt - existing) <= snap_tol_m:
                return idx
        snapped_pts.append(pt.astype(np.float64).copy())
        return len(snapped_pts) - 1

    # Pass 1: register all snapped vertices across all polygons to enable T-junction splitting
    poly_v_ids: list[list[int]] = []
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.float64)
        poly_v_ids.append([get_vertex_id(p) for p in pts])

    verts_arr = (
        np.array(snapped_pts, dtype=np.float64) if snapped_pts else np.zeros((0, 2), dtype=np.float64)
    )

    def split_segment_at_tjunctions(u: int, v: int) -> list[tuple[int, int]]:
        pu, pv = verts_arr[u], verts_arr[v]
        seg = pv - pu
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 < 1e-10:
            return []
        seg_len = float(np.sqrt(seg_len2))
        interior: list[tuple[float, int]] = []
        for w, pw in enumerate(verts_arr):
            if w == u or w == v:
                continue
            rel = pw - pu
            t = float(np.dot(rel, seg) / seg_len2)
            if 1e-4 < t < 1.0 - 1e-4:
                perp = float(np.linalg.norm(rel - t * seg))
                if perp <= snap_tol_m and t * seg_len > snap_tol_m and (1.0 - t) * seg_len > snap_tol_m:
                    interior.append((t, w))
        interior.sort(key=lambda item: item[0])
        chain = [u, *[w for _, w in interior], v]
        return [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]

    edge_lookup: dict[tuple[int, int], int] = {}
    edges: list[tuple[int, int]] = []
    faces: list[list[int]] = []
    edge_counts: dict[int, int] = {}

    for v_ids in poly_v_ids:
        face_edges: list[int] = []
        n = len(v_ids)
        for i in range(n):
            u_raw, v_raw = v_ids[i], v_ids[(i + 1) % n]
            if u_raw == v_raw:
                continue
            for u, v in split_segment_at_tjunctions(u_raw, v_raw):
                key = (min(u, v), max(u, v))
                if key not in edge_lookup:
                    edge_lookup[key] = len(edges)
                    edges.append(key)
                e_idx = edge_lookup[key]
                sign = 1 if (u, v) == key else -1
                face_edges.append(sign * (e_idx + 1))  # 1-indexed signed edge ref
                edge_counts[e_idx] = edge_counts.get(e_idx, 0) + 1
        faces.append(face_edges)

    num_v = len(snapped_pts)
    num_e = len(edges)
    num_f = len(faces)

    b1 = np.zeros((num_v, num_e), dtype=np.int8)
    for e_idx, (u, v) in enumerate(edges):
        b1[u, e_idx] = -1
        b1[v, e_idx] = 1

    b2 = np.zeros((num_e, num_f), dtype=np.int8)
    for f_idx, f_edges in enumerate(faces):
        for signed_ref in f_edges:
            e_idx = abs(signed_ref) - 1
            b2[e_idx, f_idx] += 1 if signed_ref > 0 else -1

    boundary_of_boundary = b1 @ b2
    if np.any(boundary_of_boundary != 0):
        raise AssertionError(
            f"Chain complex invariant B1 @ B2 == 0 violated; max residual={np.max(np.abs(boundary_of_boundary))}"
        )

    is_ext = np.array([edge_counts.get(e_idx, 0) == 1 for e_idx in range(num_e)], dtype=bool)
    return DiscreteCellComplex(
        vertices=np.array(snapped_pts, dtype=np.float64) if snapped_pts else np.zeros((0, 2)),
        edges=np.array(edges, dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64),
        faces=faces,
        b1=b1,
        b2=b2,
        is_exterior_edge=is_ext,
    )
