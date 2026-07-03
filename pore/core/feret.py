"""Feret (caliper) measurements per pore, matching ImageJ's Set Measurements.

ImageJ definitions (Analyze ▸ Set Measurements):
  Feret      — longest distance between any two boundary points (max caliper).
  MinFeret   — minimum caliper width (closest parallel lines enclosing the shape).
  FeretAngle — 0–180°, angle of the Feret diameter to a line parallel to the x-axis.
  FeretX/Y   — pixel coordinates of the start point of the Feret diameter.

All caliper work is done on the convex hull (the boundary's extreme points), which
is what calipers touch. Lengths are returned in pixels; the caller scales to µm.
"""
import math

import cv2
import numpy as np


def measures(points_xy: np.ndarray) -> dict:
    """`points_xy`: (N,2) int pixel coordinates (x, y) of a single pore's pixels.
    Returns feret_px, minferet_px, angle_deg (0–180), and the start point x/y (px)."""
    points = np.asarray(points_xy, dtype=np.int32)
    if len(points) == 1:
        x, y = float(points[0, 0]), float(points[0, 1])
        return {"feret_px": 0.0, "minferet_px": 0.0, "angle": 0.0, "x": x, "y": y}

    hull = cv2.convexHull(points)[:, 0, :].astype(np.float64)   # (M,2) hull vertices (x,y)
    if len(hull) == 1:
        x, y = float(hull[0, 0]), float(hull[0, 1])
        return {"feret_px": 0.0, "minferet_px": 0.0, "angle": 0.0, "x": x, "y": y}

    # --- max Feret: farthest pair of hull vertices ---
    diff = hull[:, None, :] - hull[None, :, :]
    dist_sq = (diff ** 2).sum(-1)
    i, j = np.unravel_index(int(dist_sq.argmax()), dist_sq.shape)
    start_point, end_point = hull[i], hull[j]
    feret_px = math.sqrt(float(dist_sq[i, j]))

    # Start point + angle. Orient so the run goes left→right (dx >= 0); for a vertical
    # diameter, start at the lower y. Angle uses image-y-down flipped to math-y-up, in
    # [0, 180). Matches ImageJ's FeretX/FeretY (start) and FeretAngle convention.
    if (end_point[0] < start_point[0]) or (end_point[0] == start_point[0] and end_point[1] < start_point[1]):
        start_point, end_point = end_point, start_point
    dx, dy = end_point[0] - start_point[0], end_point[1] - start_point[1]
    angle = math.degrees(math.atan2(-dy, dx))
    if angle < 0:
        angle += 180.0

    # --- MinFeret: minimum width over hull edges (rotating calipers) ---
    minferet_px = float("inf")
    count = len(hull)
    for k in range(count):
        vertex_a, vertex_b = hull[k], hull[(k + 1) % count]
        edge = vertex_b - vertex_a
        edge_length = math.hypot(edge[0], edge[1])
        if edge_length == 0:
            continue
        normal = np.array([-edge[1] / edge_length, edge[0] / edge_length])   # unit perpendicular
        projection = (hull - vertex_a) @ normal
        width = float(projection.max() - projection.min())
        if width < minferet_px:
            minferet_px = width
    if not math.isfinite(minferet_px):
        minferet_px = 0.0

    return {"feret_px": feret_px, "minferet_px": minferet_px,
            "angle": angle, "x": float(start_point[0]), "y": float(start_point[1])}


def measures_for_labels(labels: np.ndarray, ids) -> dict:
    """Feret measures for a chosen set of label ids, in one pass over `labels`.
    Returns {id: measures-dict}. Computing only the ids we actually report (e.g.
    the largest pores shown, or the full set on export) avoids measuring every
    tiny pore — the dominant load cost."""
    ids = np.unique(np.asarray(list(ids), dtype=np.int64))
    ids = ids[ids > 0]
    if len(ids) == 0:
        return {}
    selected = np.isin(labels, ids)
    rows, cols = np.nonzero(selected)
    pixel_labels = labels[rows, cols]
    order = np.argsort(pixel_labels, kind="stable")        # group pixels by their label id
    pixel_labels, cols, rows = pixel_labels[order], cols[order], rows[order]
    unique_labels, starts = np.unique(pixel_labels, return_index=True)
    starts = list(starts) + [len(pixel_labels)]
    result = {}
    for index, label_id in enumerate(unique_labels):
        start, end = starts[index], starts[index + 1]
        points = np.stack([cols[start:end], rows[start:end]], axis=1)   # (x, y)
        result[int(label_id)] = measures(points)
    return result
