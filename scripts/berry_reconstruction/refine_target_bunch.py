"""track berries with optical flow, camera geometry and prompted sam masks."""

import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

from .berry_masks import shape_stats
from .common import ROOT, SETTINGS, nearby_frames


def camera_data(rec, images, name):
    """return world-to-camera pose, intrinsics and camera centre for an image."""
    im = images[name]
    M = np.asarray(im.cam_from_world().matrix(), float)
    K = np.asarray(rec.cameras[im.camera_id].calibration_matrix(), float)
    O = -M[:, :3].T @ M[:, 3]
    return M, K, O


def rays(pixels, K, M):
    """convert image points to unit viewing rays in raw colmap coordinates."""
    d = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T
    d = d @ M[:, :3]
    return d / np.linalg.norm(d, axis=1)[:, None]


def collect(out, anchor_detections, anchor_frame, world_seeds, predictor):
    """track anchor berries and collect sam contours in nearby calibrated views.

    training views can use geometry prompts; held-out views must pass image tracking.
    """
    import torch

    out = Path(out)
    folder = ROOT / "data/elena_IMG4679/undistorted/images"
    anchor_path = Path(anchor_detections)
    anchors = json.loads(anchor_path.read_text())["berries"]
    pts = np.asarray([[b["cx_orig"], b["cy_orig"]] for b in anchors], np.float32)
    radius = np.asarray([b["r_px_orig"] for b in anchors])
    anchor_name = f"frame{anchor_frame:05d}.jpg"
    ref = cv2.imread(str(folder / anchor_name), 0)
    rec = pycolmap.Reconstruction(str(ROOT / "data/elena_IMG4679/undistorted/sparse/0"))
    images = {im.name: im for im in rec.images.values()}
    A, Ka, _ = camera_data(rec, images, anchor_name)
    Pw = np.array([world_seeds[int(b["id"])] for b in anchors])
    frames, holdout = nearby_frames(anchor_frame)
    sam_score_min = SETTINGS["quality"]
    min_circ, min_solidity = SETTINGS["nearby_shape"]
    flow_kw = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 0.001),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    result = {
        "anchor_image": anchor_name,
        "anchor_detections": str(anchor_path),
        "sam_score_min": sam_score_min,
        "min_circularity": min_circ,
        "min_solidity": min_solidity,
        "anchors": anchors,
        "holdout_frames": sorted(holdout),
        "frames": {},
        "tracking_note": "Training views may use geometry-guided SAM prompts; validation views require forward/backward image tracking. Earlier iterations used a different fit/validation split; this is not an untouched benchmark.",
    }
    for frame in frames:
        name = f"frame{frame:05d}.jpg"
        image = cv2.imread(str(folder / name))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        M, K, O = camera_data(rec, images, name)
        projection = (Pw @ M[:, :3].T + M[:, 3]) @ K.T
        seed = (projection[:, :2] / projection[:, 2:]).astype(np.float32)
        q, status, _ = cv2.calcOpticalFlowPyrLK(ref, gray, pts[:, None], seed[:, None].copy(), **flow_kw)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, ref, q, pts[:, None].copy(), **flow_kw)
        q = q[:, 0]
        fb = np.linalg.norm(back[:, 0] - pts, axis=1)
        if frame == anchor_frame:
            q = pts.copy()
            epipolar = np.zeros(len(pts))
        else:
            R = M[:, :3] @ A[:, :3].T
            t = M[:, 3] - R @ A[:, 3]
            tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
            F = np.linalg.inv(K).T @ tx @ R @ np.linalg.inv(Ka)
            lines = np.c_[pts, np.ones(len(pts))] @ F.T
            epipolar = np.abs(np.sum(np.c_[q, np.ones(len(q))] * lines, axis=1)) / np.linalg.norm(lines[:, :2], axis=1)
        valid = (
            (status[:, 0] > 0)
            & (reverse[:, 0] > 0)
            & (fb < 0.5)
            & (epipolar < 1.5)
            & (q[:, 0] > 0)
            & (q[:, 0] < image.shape[1])
            & (q[:, 1] > 0)
            & (q[:, 1] < image.shape[0])
        )
        flow_valid = valid.copy()
        if frame not in holdout:
            for idx in range(len(anchors)):
                if 0 < seed[idx, 0] < image.shape[1] and 0 < seed[idx, 1] < image.shape[0]:
                    if not valid[idx]:
                        q[idx] = seed[idx]
                    valid[idx] = True
        if frame == anchor_frame:
            valid[:] = True
        ids = np.flatnonzero(valid)
        if len(ids) < 3:
            continue
        x0, y0 = np.floor(seed.min(0) - 35).astype(int)
        x1, y1 = np.ceil(seed.max(0) + 35).astype(int)
        x0, y0 = (max(0, x0), max(0, y0))
        x1, y1 = (min(image.shape[1], x1), min(image.shape[0], y1))
        crop = image[y0:y1, x0:x1]
        scale = 1024 / max(crop.shape[:2])
        big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        sx, sy = (big.shape[1] / crop.shape[1], big.shape[0] / crop.shape[0])
        tree0, tree1 = (cKDTree(pts[ids]), cKDTree(q[ids]))
        magnification = np.median(tree1.query(q[ids], k=2)[0][:, 1]) / np.median(tree0.query(pts[ids], k=2)[0][:, 1])
        rr = radius * np.clip(magnification, 0.7, 1.4)
        observations, rejected = ([], {})
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
            for start in range(0, len(ids), 8):
                batch = ids[start : start + 8]
                boxes, prompts = ([], [])
                for idx in batch:
                    x, y = (q[idx] - [x0, y0]) * [sx, sy]
                    rx, ry = (rr[idx] * sx * 1.35, rr[idx] * sy * 1.35)
                    boxes.append([x - rx, y - ry, x + rx, y + ry])
                    near = np.argsort(np.linalg.norm(q[ids] - q[idx], axis=1))[1:3]
                    negatives = (q[ids[near]] - [x0, y0]) * [sx, sy]
                    prompts.append(np.vstack([[x, y], negatives]))
                masks, scores, _ = predictor.predict(
                    point_coords=np.asarray(prompts, np.float32),
                    point_labels=np.tile([1, 0, 0], (len(batch), 1)),
                    box=np.asarray(boxes, np.float32),
                    multimask_output=True,
                )
                if masks.ndim == 3:
                    masks, scores = (masks[None], scores[None])
                for b, idx in enumerate(batch):
                    choices = []
                    for j, mask in enumerate(masks[b]):
                        mask = mask.astype(np.uint8)
                        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if not cs:
                            continue
                        contour = max(cs, key=cv2.contourArea)
                        area = cv2.contourArea(contour) / (sx * sy)
                        if not 0.35 * np.pi * rr[idx] ** 2 < area < 2.5 * np.pi * rr[idx] ** 2:
                            continue
                        st = shape_stats(mask)
                        if st is None or st[0] < min_circ or st[1] < min_solidity:
                            continue
                        (cx, cy), rad = cv2.minEnclosingCircle(contour)
                        centre = np.array([cx / sx + x0, cy / sy + y0])
                        if np.linalg.norm(centre - q[idx]) > 0.65 * rr[idx]:
                            continue
                        choices.append((float(scores[b, j]), contour, centre, rad / np.sqrt(sx * sy), st))
                    if not choices:
                        rejected["no_usable_mask"] = rejected.get("no_usable_mask", 0) + 1
                        continue
                    score, contour, centre, rad, st = max(choices, key=lambda v: v[0])
                    if score < sam_score_min:
                        continue
                    points = contour[:, 0].astype(float)
                    if len(points) > 64:
                        points = points[np.linspace(0, len(points) - 1, 64).astype(int)]
                    points = points / [sx, sy] + [x0, y0]
                    observations.append(
                        {
                            "anchor_index": int(idx),
                            "anchor_id": anchors[idx]["id"],
                            "centre": centre.tolist(),
                            "radius_px": float(rad),
                            "contour": points.tolist(),
                            "sam_score": score,
                            "circularity": float(st[0]),
                            "solidity": float(st[1]),
                            "flow_fb_px": float(fb[idx]),
                            "epipolar_px": float(epipolar[idx]),
                            "tracking_mode": "image_verified"
                            if flow_valid[idx] or frame == anchor_frame
                            else "geometry_prompt",
                        }
                    )
        result["frames"][str(frame)] = {
            "image": name,
            "M": M.tolist(),
            "K": K.tolist(),
            "O": O.tolist(),
            "observations": observations,
            "crop_xyxy": [int(v) for v in [x0, y0, x1, y1]],
            "rejected": rejected,
        }
        (out / "observations.json").write_text(json.dumps(result, indent=1) + "\n")
        print(name, 'tracked', len(ids), 'segmented', len(observations), 'holdout', frame in holdout, flush=True)
