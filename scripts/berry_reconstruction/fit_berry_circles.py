"""fit 3d spheres to multi-view circles and check held-out observations."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .common import ROOT
from .refine_target_bunch import rays


def project_sphere(C, radius, M, K):
    """project a 3d sphere to its silhouette centre and area-equivalent pixel radius."""
    c = M[:, :3] @ C + M[:, 3]
    if c[2] <= radius:
        return np.array([1e5, 1e5]), 1e5
    cone = (c @ c - radius**2) * np.eye(3) - np.outer(c, c)
    A, b = cone[:2, :2], cone[:2, 2]
    inv = np.linalg.inv(A)
    centre = -inv @ b
    level = b @ inv @ b - cone[2, 2]
    covariance = K[:2, :2] @ (level * inv) @ K[:2, :2].T
    area_radius = np.linalg.det(covariance) ** 0.25
    return K[:2, :2] @ centre + K[:2, 2], float(area_radius)


def fit_circle(points):
    """robustly fit a 2d circle to the points on a mask contour."""
    points = np.asarray(points)
    centre = points.mean(0)
    radius = np.median(np.linalg.norm(points - centre, axis=1))

    def residual(p):
        return np.linalg.norm(points - p[:2], axis=1) - p[2]

    result = least_squares(
        residual,
        np.r_[centre, radius],
        bounds=([-np.inf, -np.inf, 0.1], [np.inf, np.inf, np.inf]),
        loss="soft_l1",
        f_scale=0.3,
    )
    return result.x[:2], float(result.x[2]), float(np.percentile(np.abs(residual(result.x)), 90))


def fit_spheres(observations_path, out):
    """jointly fit sphere centres and radii, then reject inconsistent held-out projections."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(observations_path).read_text())
    heldout = set(data["holdout_frames"])
    anchor_frame = int(Path(data.get("anchor_image", "frame00237.jpg")).stem.replace("frame", ""))
    observations = {}
    for frame, entry in data["frames"].items():
        M, K, O = (np.array(entry["M"]), np.array(entry["K"]), np.array(entry["O"]))
        for obj in entry["observations"]:
            centre, radius, floor = fit_circle(obj["contour"])
            obs = dict(obj, M=M, K=K, O=O, frame=int(frame), circle_centre=centre, circle_radius=radius, circle_fit_p90_px=floor)
            obs["ray"] = rays(centre[None], K, M)[0]
            observations.setdefault(obj["anchor_index"], []).append(obs)
    root = ROOT
    N = np.load(root / "outputs/spheres/pair236_237_angle_ablation/normalization.npy")
    results, audit = ([], [])
    for idx, all_obs in observations.items():
        train = [o for o in all_obs if o["frame"] not in heldout]
        held = [o for o in all_obs if o["frame"] in heldout]
        if len(train) < 3 or len(held) < 2:
            continue
        initial_train = train[:]
        anchors = [o for o in train if o["frame"] == anchor_frame]
        if not anchors:
            continue
        anchor = anchors[0]
        best = None
        for other in train:
            if other is anchor:
                continue
            pair = [anchor, other]
            planes_pair = [np.eye(3) - np.outer(o["ray"], o["ray"]) for o in pair]
            AP = sum(planes_pair)
            if np.linalg.cond(AP) > 1000000.0:
                continue
            CP = np.linalg.solve(AP, sum((p @ o["O"] for p, o in zip(planes_pair, pair))))
            depths_pair = [(o["M"][:, :3] @ CP + o["M"][:, 3])[2] for o in pair]
            if min(depths_pair) <= 0:
                continue
            RP = float(np.median([o['circle_radius'] * z / o['K'][0, 0] for o, z in zip(pair, depths_pair)]))
            good, errors = ([], [])
            for obs in train:
                centre, radius = project_sphere(CP, RP, obs["M"], obs["K"])
                err = float(np.linalg.norm(centre - obs["circle_centre"]) / obs["circle_radius"])
                rerr = abs(radius / obs["circle_radius"] - 1)
                if err < 0.25 and rerr < 0.25:
                    good.append(obs)
                    errors.append(err + rerr)
            if len(good) >= 3:
                key = (len(good), -float(np.median(errors)))
                if best is None or key > best[0]:
                    best = (key, good)
        if best is None:
            continue
        train = best[1]
        planes = [np.eye(3) - np.outer(o["ray"], o["ray"]) for o in train]
        A = sum(planes)
        if np.linalg.cond(A) > 1000000.0:
            continue
        C0 = np.linalg.solve(A, sum((p @ o["O"] for p, o in zip(planes, train))))
        depths = [(o["M"][:, :3] @ C0 + o["M"][:, 3])[2] for o in train]
        if min(depths) <= 0:
            continue
        r0 = float(np.median([o['circle_radius'] * z / o['K'][0, 0] for o, z in zip(train, depths)]))
        D = np.array([(C0 - o["O"]) / np.linalg.norm(C0 - o["O"]) for o in train])
        span = float(np.degrees(np.arccos(np.clip((D @ D.T).min(), -1, 1))))
        if span < 3 or r0 <= 0:
            continue

        def residual(p):
            values = []
            for obs in train:
                centre, radius = project_sphere(p[:3], p[3], obs["M"], obs["K"])
                values.extend(centre - obs["circle_centre"])
                values.append(0.7 * (radius - obs["circle_radius"]))
            return np.asarray(values)

        fit = least_squares(
            residual,
            np.r_[C0, r0],
            bounds=(np.r_[C0 - 10 * r0, 0.3 * r0], np.r_[C0 + 10 * r0, 2 * r0]),
            loss="soft_l1",
            f_scale=0.4,
            max_nfev=300,
        )

        def metrics(obs_list):
            centre_errors, radius_errors, centre_px = ([], [], [])
            for obs in obs_list:
                centre, radius = project_sphere(fit.x[:3], fit.x[3], obs["M"], obs["K"])
                err = float(np.linalg.norm(centre - obs["circle_centre"]))
                centre_px.append(err)
                centre_errors.append(err / obs["circle_radius"])
                radius_errors.append(abs(radius / obs["circle_radius"] - 1))
            return {
                "centre_median_px": float(np.median(centre_px)),
                "centre_p90_px": float(np.percentile(centre_px, 90)),
                "centre_p90_radius_fraction": float(np.percentile(centre_errors, 90)),
                "radius_p90_fraction": float(np.percentile(radius_errors, 90)),
            }

        train_metrics, held_metrics = (metrics(train), metrics(held))
        accepted = (
            fit.success
            and train_metrics["centre_p90_radius_fraction"] < 0.2
            and (held_metrics["centre_p90_radius_fraction"] < 0.25)
            and (held_metrics["radius_p90_fraction"] < 0.25)
        )
        row = {
            "anchor_index": idx,
            "centre_raw": fit.x[:3].tolist(),
            "radius": float(fit.x[3]),
            "train_views": [o["frame"] for o in train],
            "holdout_views": [o["frame"] for o in held],
            "view_span_degrees": span,
            "train": train_metrics,
            "holdout": held_metrics,
            "median_circle_approximation_p90_px": float(np.median([o['circle_fit_p90_px'] for o in all_obs])),
            "accepted": bool(accepted),
            "initial_train_views": [o["frame"] for o in initial_train],
            "rejected_train_views": [
                o["frame"] for o in initial_train if o["frame"] not in {v["frame"] for v in train}
            ],
        }
        audit.append(row)
        if accepted:
            centre = (N @ np.r_[fit.x[:3], 1])[:3]
            used_obs = train + held
            spread = max((np.linalg.norm((np.eye(3) - np.outer(o['ray'], o['ray'])) @ (fit.x[:3] - o['O'])) for o in used_obs))
            results.append(
                {
                    "centre": centre.tolist(),
                    "radius": float(fit.x[3]),
                    "n_views": len({o["frame"] for o in used_obs}),
                    "n_obs": len(used_obs),
                    "spread": float(spread),
                    "anchor_index": idx,
                    "fit_metrics": row,
                }
            )
    (out / "spheres.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "fit_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    summary = {
        "accepted": len(results),
        "fitted": len(audit),
        "robust_training": True,
        "criteria": ">=3 fit views, >=2 held-out views, >=3 deg span; train centre p90 <20% radius; held-out centre/radius p90 <25%",
        "warning": "Validation uses SAM-derived masks, not manual ground truth. Sphere approximation error is reported separately.",
    }
    if results:
        summary["median_heldout_centre_error_px"] = float(np.median([s['fit_metrics']['holdout']['centre_median_px'] for s in results]))
        summary["median_heldout_radius_error_p90_fraction"] = float(
            np.median([s["fit_metrics"]["holdout"]["radius_p90_fraction"] for s in results])
        )
        P = np.array([s["centre"] for s in results])
        R = np.array([s["radius"] for s in results])
        relative = np.linalg.norm(P[:, None] - P[None], axis=-1) / (R[:, None] + R[None])
        summary["pairs_overlapping_over_20pct"] = int(np.triu(relative < 0.8, 1).sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
