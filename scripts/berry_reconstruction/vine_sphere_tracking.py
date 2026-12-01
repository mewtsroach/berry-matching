"""collect nearby views, fit spheres and merge repeated estimates."""

import gc
import json
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np

from .common import (
    CHECKPOINT,
    DETECTIONS,
    FRAMES,
    RESULT,
    ROOT,
    nearby_frames,
    save_json,
)
from .fit_berry_circles import fit_spheres
from .refine_target_bunch import collect


def prepare_depths():
    """cache approximate berry positions from splat depth to initialize tracking."""
    import pycolmap
    import torch
    from fvdb_reality_capture.radiance_fields import load_splats_from_file

    from .lift_berries import lift_berry, resolve_camera_id_offset

    model, md = load_splats_from_file(ROOT / "assets/vine_fvdb.ply", "cuda")
    model = model.to("cuda")

    def array(value):
        try:
            return value.cpu().numpy()
        except Exception:
            return value.to(torch.int64).cpu().numpy()

    poses = array(md["camera_to_world_matrices"]).astype(float)
    Ks = array(md["projection_matrices"]).astype(float)
    sizes = array(md["image_sizes"])
    ids = array(md["image_ids"])
    N = array(md["normalization_transform"]).astype(float)
    inverse = np.linalg.inv(N)
    rec = pycolmap.Reconstruction(str(ROOT / "data/elena_IMG4679/undistorted/sparse/0"))
    offset = resolve_camera_id_offset(rec, ids, poses, N)
    by_name = {im.name: im for im in rec.images.values()}
    by_id = {int(v): k for k, v in enumerate(ids)}
    close = json.loads((ROOT / 'outputs/spheres/target_new_detector/observations.json').read_text())["anchors"]
    close_spheres = json.loads((ROOT / 'outputs/spheres/target_new_detector/spheres.json').read_text())
    reference = {int(close[s["anchor_index"]]["id"]): s for s in close_spheres}
    for frame in FRAMES:
        name = f"frame{frame:05d}"
        dest = RESULT / "seeds" / f"{name}.npz"
        if dest.exists():
            print("REUSE DEPTH SEEDS", name, flush=True)
            continue
        data = json.loads((DETECTIONS / f"{name}_berries.json").read_text())
        W, H = data["orig_size"]
        k = by_id[int(by_name[name + ".jpg"].image_id) + offset]
        h, w = sizes[k]
        K = Ks[k].copy()
        K[0] *= W / w
        K[1] *= H / h
        with torch.inference_mode():
            depth, alpha = model.render_depths(
                torch.tensor(np.linalg.inv(poses[k])[None], dtype=torch.float32, device="cuda"),
                torch.tensor(K[None], dtype=torch.float32, device="cuda"),
                int(W),
                int(H),
                float(md.get("near_plane", 0.01)),
                float(md.get("far_plane", 10000000000.0)),
            )
        depth = (depth / alpha.clamp(min=1e-06))[0, ..., 0].cpu().numpy()
        alpha = alpha[0, ..., 0].cpu().numpy()
        seeds = []
        radii = []
        berry_ids = []
        for b in data["berries"]:
            berry_ids.append(b["id"])
            u, v, r = (b["cx_orig"], b["cy_orig"], b["r_px_orig"])
            x0, x1 = (int(max(u - r / 2, 0)), int(min(u + r / 2 + 1, W)))
            y0, y1 = (int(max(v - r / 2, 0)), int(min(v + r / 2 + 1, H)))
            win = depth[y0:y1, x0:x1]
            a = alpha[y0:y1, x0:x1]
            good = (a > 0.5) & np.isfinite(win) & (win > 0)
            if good.sum() >= 3:
                centre, radius = lift_berry(u, v, r, float(np.median(win[good])), K, poses[k])
                raw = (inverse @ np.r_[centre, 1])[:3]
            else:
                raw = np.full(3, np.nan)
                radius = np.nan
            if frame == 237 and b["id"] in reference:
                s = reference[b["id"]]
                raw = (inverse @ np.r_[s["centre"], 1])[:3]
                radius = s["radius"]
            seeds.append(raw)
            radii.append(radius)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, ids=berry_ids, centres=seeds, radii=radii)
        print('DEPTH SEEDS', name, int(np.isfinite(seeds).all(axis=1).sum()), 'of', len(seeds), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def groups_for_frame(frame):
    """split detections into small image-space groups and return their valid 3d seeds."""
    data = json.loads((DETECTIONS / f"frame{frame:05d}_berries.json").read_text())
    seeds = np.load(RESULT / "seeds" / f"frame{frame:05d}.npz")
    positions = {int(i): c for i, c in zip(seeds["ids"], seeds["centres"]) if np.isfinite(c).all()}
    berries = [b for b in data["berries"] if int(b["id"]) in positions]
    if len(berries) < 3:
        return ([], positions)
    cells = {}
    for b in berries:
        cells.setdefault((int(b["cx_orig"] // 200), int(b["cy_orig"] // 170)), []).append(b)
    groups = []
    for cell, group in sorted(cells.items()):
        if len(group) < 3:
            centre = np.mean([[b["cx_orig"], b["cy_orig"]] for b in group], axis=0)
            present = {b["id"] for b in group}
            context = sorted(
                (b for b in berries if b["id"] not in present),
                key=lambda b: np.linalg.norm(np.array([b["cx_orig"], b["cy_orig"]]) - centre),
            )
            group = group + context[: 3 - len(group)]
        if len(group) > 90:
            ordered = sorted(group, key=lambda b: b["cx_orig"])
            parts = np.array_split(np.arange(len(ordered)), int(np.ceil(len(ordered) / 90)))
            groups.extend([[ordered[int(i)] for i in part] for part in parts])
        else:
            groups.append(group)
    return (groups, positions)


def fit_all():
    """collect nearby observations and run the robust sphere fitter for each group."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', str(CHECKPOINT), device='cuda', apply_postprocessing=False)
    predictor = SAM2ImagePredictor(model)
    progress = []
    for frame in FRAMES:
        groups, seeds = groups_for_frame(frame)
        frames, holdout = nearby_frames(frame)
        for index, anchors in enumerate(groups):
            folder = RESULT / "batches" / f"frame{frame:05d}" / f"group{index:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            source = folder / "anchors.json"
            save_json(source, {"image": f"frame{frame:05d}.jpg", "berries": anchors})
            print(f'TRACK frame{frame:05d} group {index + 1}/{len(groups)}: {len(anchors)} candidates', flush=True)
            if not (folder / "collection_complete.json").exists():
                collect(folder, source, frame, seeds, predictor)
                save_json(folder / 'collection_complete.json', {'frames': frames, 'holdout': sorted(holdout)})
            if not (folder / "summary.json").exists():
                with (folder / "fit.log").open("w") as log:
                    with redirect_stdout(log):
                        fit_spheres(folder / "observations.json", folder)
            summary = json.loads((folder / "summary.json").read_text())
            entry = {"frame": frame, "group": index, "candidates": len(anchors), **summary}
            progress.append(entry)
            save_json(
                RESULT / "fit_progress.json",
                {
                    "batches": progress,
                    "accepted_before_cross_batch_merge": sum((p["accepted"] for p in progress)),
                },
            )
            print('BATCH FIT COMPLETE', frame, index, 'accepted', summary['accepted'], 'of', len(anchors), flush=True)
    del predictor, model
    gc.collect()
    torch.cuda.empty_cache()


def merge_all():
    """merge repeated estimates by source identity or compatible position and radius.

    keep the best validated representative rather than averaging its centre.
    """
    from scipy.spatial import cKDTree

    close_folder = ROOT / "outputs/spheres/target_new_detector"
    anchors = json.loads((close_folder / "observations.json").read_text())["anchors"]
    pool = []
    for sphere in json.loads((close_folder / "spheres.json").read_text()):
        row = dict(sphere)
        row["source_frame"] = 237
        row["source_berry_id"] = anchors[row["anchor_index"]]["id"]
        row["reference_closeup"] = True
        pool.append(row)
    for path in sorted((RESULT / "batches").glob("frame*/group*/spheres.json")):
        frame = int(path.parent.parent.name.replace("frame", ""))
        anchors = json.loads((path.parent / "anchors.json").read_text())["berries"]
        for sphere in json.loads(path.read_text()):
            row = dict(sphere)
            row["source_frame"] = frame
            row["source_berry_id"] = anchors[row["anchor_index"]]["id"]
            row["source_batch"] = str(path.parent.relative_to(RESULT))
            row["reference_closeup"] = False
            pool.append(row)
    pool.sort(key=lambda s: (not s['reference_closeup'], -s['n_views'], s['fit_metrics']['holdout']['centre_p90_radius_fraction']))
    kept = []
    identity = {}
    for row in pool:
        key = (row["source_frame"], row["source_berry_id"])
        match = identity.get(key)
        if match is None and kept:
            C = np.array([s["centre"] for s in kept])
            R = np.array([s["radius"] for s in kept])
            r = row["radius"]
            d = np.linalg.norm(C - np.array(row["centre"]), axis=1)
            possible = np.flatnonzero((d < 0.35 * (R + r)) & (np.maximum(R, r) / np.minimum(R, r) < 1.7))
            if len(possible):
                match = int(possible[np.argmin(d[possible] / (R[possible] + r))])
        observation = {
            "frame": row["source_frame"],
            "berry_id": row["source_berry_id"],
            "batch": row.get("source_batch", "validated_closeup"),
        }
        if match is None:
            match = len(kept)
            row["source_observations"] = [observation]
            kept.append(row)
        else:
            kept[match]["source_observations"].append(observation)
        identity[key] = match
    if not kept:
        raise RuntimeError("No fitted spheres")
    save_json(RESULT / "spheres.json", kept)
    points = np.array([s["centre"] for s in kept])
    radii = np.array([s["radius"] for s in kept])
    pairs = []
    for i, j in cKDTree(points).query_pairs(float(2 * radii.max())):
        ratio = float(np.linalg.norm(points[i] - points[j]) / (radii[i] + radii[j]))
        if ratio < 0.8:
            pairs.append({"spheres": [i, j], "distance_over_sum_radii": ratio})
    summary = {
        "unique_spheres": len(kept),
        "accepted_before_merge": len(pool),
        "merged_repeated_fits": len(pool) - len(kept),
        "reference_closeup_preserved": sum((s["reference_closeup"] for s in kept)),
        "anchor_frames": FRAMES,
        "overlap_pairs_below_0_8_sum_radii": len(pairs),
        "overlap_pairs": pairs,
        "merge_rule": "Same source berry identity, or centres within 0.35 times summed radii with radius ratio <1.7. Keep validated representative; do not average centres or inflate its view count.",
        "validation": "Each fitted sphere uses >=3 fit views, >=2 held-out views and >=3 degree ray span, with the same centre/radius error limits as the accepted close-up. Validation masks are SAM-derived, not manual ground truth.",
    }
    save_json(RESULT / "summary.json", summary)
    import trimesh

    meshes = []
    for s in kept:
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=s["radius"])
        mesh.apply_translation(s["centre"])
        mesh.visual.vertex_colors = [120, 40, 110, 255]
        meshes.append(mesh)
    trimesh.util.concatenate(meshes).export(RESULT / "spheres.ply")
    print('WHOLE VINE RESULT', json.dumps({k: v for k, v in summary.items() if k != 'overlap_pairs'}), flush=True)


def export_scene():
    """reuse a matching usd scene or export spheres aligned with the source reconstruction."""
    from pxr import Usd, UsdGeom

    target = ROOT / "vine_scene_all_berries.usda"
    records = json.loads((RESULT / "spheres.json").read_text())
    if target.exists():
        stage = Usd.Stage.Open(str(target))
        for i, row in enumerate(records):
            prim = stage.GetPrimAtPath(f"/World/Scene/Berries/Colliders/Berry_{i:04d}")
            if not prim:
                raise RuntimeError('Existing preview differs from new spheres; use a new preview output path.')
            sphere = UsdGeom.Sphere(prim)
            if not np.isclose(sphere.GetRadiusAttr().Get(), row["radius"]) or not np.allclose(
                prim.GetAttribute("xformOp:translate").Get(), row["centre"]
            ):
                raise RuntimeError('Existing preview differs from new spheres; preserve it and choose another output path.')
        parent = stage.GetPrimAtPath("/World/Scene/Berries/Colliders")
        if len(parent.GetChildren()) != len(records):
            raise RuntimeError("Existing preview has a different number of spheres.")
        print("REUSE SCENE", target, flush=True)
        return
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts/integrate_berry_spheres.py"),
            "--scene",
            "/home/fyandun/3dgrut/vine_scene3.usd",
            "--spheres",
            str(RESULT / "spheres.json"),
            "--normalization",
            str(ROOT / "outputs/spheres/pair236_237_angle_ablation/normalization.npy"),
            "--cameras",
            str(ROOT / "outputs/spheres/pair236_237_angle_ablation/splat_cameras.npz"),
            "--out",
            str(target),
        ],
        check=True,
    )
    print("SCENE READY", target, flush=True)
