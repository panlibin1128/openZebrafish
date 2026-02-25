from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.filters import frangi, threshold_otsu, threshold_yen
from skimage.morphology import (
    closing,
    disk,
    opening,
    remove_small_holes,
    remove_small_objects,
    white_tophat,
    skeletonize,
)

from .types import EdgeRecord


NEIGHBORS_8 = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
]


def _canon_link(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def segment_vessels_from_green(
    green_ref: np.ndarray,
    blur_sigma: float,
    threshold_scale: float,
    min_area_px: int,
    tophat_radius: int = 0,
    threshold_method: str = "otsu",
    threshold_offset: float = 0.0,
    use_frangi: bool = False,
    frangi_scale_range: tuple[int, int] = (1, 6),
    frangi_scale_step: int = 1,
    close_radius: int = 1,
    small_holes_px: int = 0,
    small_objects_px: int = 0,
) -> np.ndarray:
    g = green_ref.astype(np.float32)
    if tophat_radius > 0:
        g = np.asarray(white_tophat(g, footprint=disk(tophat_radius)), dtype=np.float32)
    if blur_sigma > 0:
        k = max(3, int(2 * round(blur_sigma * 2) + 1))
        g = cv2.GaussianBlur(g, (k, k), blur_sigma)

    if use_frangi:
        g_min, g_max = frangi_scale_range
        g = np.asarray(
            frangi(
                g,
                sigmas=range(int(g_min), int(g_max) + 1, max(1, int(frangi_scale_step))),
                black_ridges=False,
            ),
            dtype=np.float32,
        )

    if threshold_method.lower() == "yen":
        thr_base = float(threshold_yen(g))
    else:
        thr_base = float(threshold_otsu(g))
    thr = thr_base * threshold_scale * (1.0 + threshold_offset)
    mask = g > thr
    mask = opening(mask, footprint=disk(1))
    mask = closing(mask, footprint=disk(max(1, int(close_radius))))
    if small_holes_px > 0:
        mask = remove_small_holes(mask, max_size=int(small_holes_px))
    if small_objects_px > 0:
        mask = remove_small_objects(mask, max_size=int(small_objects_px))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    out = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            out[labels == i] = True
    return out


def _neighbor_count(binary: np.ndarray) -> np.ndarray:
    p = np.pad(binary.astype(np.uint8), 1)
    out = np.zeros_like(binary, dtype=np.uint8)
    for dy, dx in NEIGHBORS_8:
        out += p[1 + dy : 1 + dy + binary.shape[0], 1 + dx : 1 + dx + binary.shape[1]]
    return out


def _in_bounds(h: int, w: int, y: int, x: int) -> bool:
    return 0 <= y < h and 0 <= x < w


def _walk_edge(
    start: tuple[int, int],
    next_pt: tuple[int, int],
    skel: np.ndarray,
    node_map: np.ndarray,
    visited_links: set[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[int, int]]:
    h, w = skel.shape
    path = [start, next_pt]
    prev = start
    cur = next_pt
    while True:
        if node_map[cur]:
            return path
        cand = []
        for dy, dx in NEIGHBORS_8:
            ny, nx = cur[0] + dy, cur[1] + dx
            if not _in_bounds(h, w, ny, nx) or not skel[ny, nx]:
                continue
            if (ny, nx) == prev:
                continue
            cand.append((ny, nx))
        if not cand:
            return path
        nxt = cand[0]
        visited_links.add(_canon_link(cur, nxt))
        path.append(nxt)
        prev, cur = cur, nxt


def skeleton_to_edges(
    vessel_mask: np.ndarray,
    r_min: float,
    r_max: float,
    safety_factor: float,
) -> tuple[np.ndarray, list[EdgeRecord], np.ndarray, np.ndarray]:
    skel = skeletonize(vessel_mask > 0)
    deg = _neighbor_count(skel)
    node_map = skel & (deg != 2)
    dt = np.asarray(distance_transform_edt(vessel_mask), dtype=np.float32)

    node_pts = np.argwhere(node_map)
    visited_links: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    edge_paths: list[list[tuple[int, int]]] = []
    h, w = skel.shape

    for y, x in node_pts:
        for dy, dx in NEIGHBORS_8:
            ny, nx = int(y + dy), int(x + dx)
            if not _in_bounds(h, w, ny, nx) or not skel[ny, nx]:
                continue
            link = _canon_link((int(y), int(x)), (ny, nx))
            if link in visited_links:
                continue
            visited_links.add(link)
            path = _walk_edge((int(y), int(x)), (ny, nx), skel, node_map, visited_links)
            if len(path) >= 2:
                edge_paths.append(path)

    if not edge_paths:
        skel_pts = np.argwhere(skel)
        if len(skel_pts) > 1:
            edge_paths.append([tuple(x) for x in skel_pts])

    edge_id_map = np.zeros_like(vessel_mask, dtype=np.int32)
    edges: list[EdgeRecord] = []
    for i, path in enumerate(edge_paths, start=1):
        centerline_mask = np.zeros_like(vessel_mask, dtype=bool)
        coords = np.asarray(path, dtype=np.int32)
        centerline_mask[coords[:, 0], coords[:, 1]] = True
        edge_id_map[centerline_mask] = i
        radii = dt[coords[:, 0], coords[:, 1]]
        if radii.size == 0:
            r_edge = r_min
        else:
            r_edge = float(np.median(radii))
        r_edge = float(np.clip(r_edge, r_min, r_max) * safety_factor)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(r_edge)) + 1,) * 2)
        roi = cv2.dilate(centerline_mask.astype(np.uint8), k).astype(bool)
        edge_length_px = float(len(path))
        edges.append(
            EdgeRecord(
                edge_id=i,
                centerline_mask=centerline_mask,
                centerline_coords=coords,
                edge_length_px=edge_length_px,
                r_edge_px=r_edge,
                roi_mask_ref=roi,
                branch_touch=bool(np.any(node_map & centerline_mask)),
            )
        )

    return edge_id_map, edges, skel, node_map


def mask_to_contours(binary: np.ndarray) -> list[np.ndarray]:
    cnts, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return list(cnts)
