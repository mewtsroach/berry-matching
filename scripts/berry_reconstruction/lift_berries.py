"""initialize berry positions from depth and match splat cameras to colmap."""

import numpy as np


def lift_berry(u, v, r_px, z_surf, K, c2w):
    """estimate a sphere centre and radius from pixel measurements and surface depth.

    the camera-to-world transform uses opencv axes; outputs use scene units.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    r = r_px * z_surf / fx
    zc = z_surf + r
    r = r_px * zc / fx  # refine radius at the estimated centre depth
    zc = z_surf + r
    pc = np.array([(u - cx) / fx * zc, (v - cy) / fy * zc, zc, 1.0])
    return (c2w @ pc)[:3], float(r)


def resolve_camera_id_offset(rec, ids, c2ws, normalization, requested=None):
    """infer the camera id offset from poses and reject ambiguous matches unless overridden."""
    if requested is not None:
        return requested
    if normalization is None:
        raise ValueError('Cannot verify camera IDs without normalization_transform; provide --camera-id-offset explicitly')
    lookup = {int(v): i for i, v in enumerate(ids)}
    N = np.asarray(normalization, dtype=float)
    u, _, vt = np.linalg.svd(N[:3, :3])
    Q = u @ vt
    images = list(rec.images.values())
    centres = np.array([(N @ np.r_[im.projection_center(), 1])[:3] for im in images])
    scene_extent = max(float(np.linalg.norm(np.std(centres, axis=0))), 1e-8)
    scores = {}
    for offset in (0, -1, 1):
        positions, angles = [], []
        for im, centre in zip(images, centres):
            k = lookup.get(int(im.image_id) + offset)
            if k is None:
                continue
            expected = Q @ im.cam_from_world().rotation.matrix().T
            delta = c2ws[k, :3, :3] @ expected.T
            angles.append(np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
            positions.append(np.linalg.norm(c2ws[k, :3, 3] - centre) / scene_extent)
        if len(positions) >= max(3, int(0.9 * min(len(images), len(ids)))):
            pos, angle = float(np.median(positions)), float(np.median(angles))
            scores[offset] = (pos + np.radians(angle), pos, angle)
    if not scores:
        raise ValueError('Too few overlapping camera IDs to verify matching; provide --camera-id-offset explicitly')
    best = min(scores, key=lambda offset: scores[offset][0])
    score, pos, angle = scores[best]
    if pos > 0.01 or angle > 0.25:
        raise ValueError(
            f"Camera IDs do not align with COLMAP poses (best offset {best:+d}, rotation {angle:.3f} deg); check the model or provide --camera-id-offset"
        )
    if best != 0 and scores.get(0, (np.inf,))[0] < 3 * max(score, 1e-8):
        raise ValueError("Camera ID convention is ambiguous; provide --camera-id-offset explicitly")
    print(f'Camera ID offset: {best:+d} (metadata ID = COLMAP ID + offset; median pose rotation error {angle:.3f} deg)')
    return best
