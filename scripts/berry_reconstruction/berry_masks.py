"""filter and combine sam masks into individual berry detections."""

import cv2
import numpy as np
from scipy import ndimage


def berry_colour_mask(rgb, hue_lo=125, hue_hi=8, sat_min=50, val_lo=25, val_hi=240):
    """select purple and dark red pixels using opencv hue values from 0 to 179."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_ok = (
        ((h >= hue_lo) & (h <= hue_hi)) if hue_lo <= hue_hi else ((h >= hue_lo) | (h <= hue_hi))
    )
    return hue_ok & (s >= sat_min) & (v >= val_lo) & (v <= val_hi)


def shape_stats(mask):
    """return circularity and solidity, or none for an empty or degenerate mask."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    if area <= 0 or per <= 0:
        return None
    hull = cv2.contourArea(cv2.convexHull(c))
    circ = 4 * np.pi * area / per**2
    solidity = area / hull if hull > 0 else 0
    return circ, solidity


def select_berries(rgb, masks, min_area=60, max_area_frac=0.004, color_ratio=0.5, min_circ=0.70, min_solidity=0.88, keep_frac=0.7, colour=None, candidate_order="smallest", debug_stats=None):
    """filter masks and resolve overlaps by claiming pixels in candidate order."""
    stats = debug_stats if debug_stats is not None else {}

    def count(key):
        stats[key] = stats.get(key, 0) + 1

    H, W = rgb.shape[:2]
    max_area = max_area_frac * H * W
    cmask = berry_colour_mask(rgb, **(colour or {}))

    cands = []
    for md in masks:
        count("sam_masks")
        seg = md["segmentation"]
        area = int(seg.sum())
        if area < min_area or area > max_area:
            count("rejected_area")
            continue
        if cmask[seg].mean() < color_ratio:
            count("rejected_colour")
            continue
        cands.append(seg)

    # keep the existing smallest-first default
    cands.sort(key=lambda s: s.sum(), reverse=candidate_order == "largest")
    claimed = np.zeros((H, W), bool)
    out = []
    for seg in cands:
        free = seg & ~claimed
        if free.sum() < keep_frac * seg.sum():
            count("rejected_claimed")
            continue
        free = ndimage.binary_closing(free, structure=np.ones((3, 3)))
        lab, n = ndimage.label(free)
        if n == 0:
            count("rejected_empty")
            continue
        sizes = ndimage.sum(free, lab, range(1, n + 1))
        piece = lab == (int(np.argmax(sizes)) + 1)
        if piece.sum() < min_area:
            count("rejected_piece_area")
            continue
        st = shape_stats(piece)
        if st is None or st[0] < min_circ or st[1] < min_solidity:
            count("rejected_shape")
            continue
        count("accepted_before_tiles")
        claimed |= piece
        ys, xs = np.nonzero(piece)
        out.append(
            {
                "mask": piece,
                "cx": float(xs.mean()),
                "cy": float(ys.mean()),
                "r_px": float(np.sqrt(piece.sum() / np.pi)),
                "area_px": int(piece.sum()),
                "circularity": float(st[0]),
                "solidity": float(st[1]),
                "colour_ratio": float(cmask[piece].mean()),
            }
        )
    return out


def detect_tiled(rgb, gen, tile, overlap, sel_kw, torch_mod=None):
    """run sam on overlapping tiles, discard cut masks and merge duplicate berries."""
    H, W = rgb.shape[:2]
    step = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, max(H - tile, 0) + 1, step))
    xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] + tile < H:
        ys.append(max(H - tile, 0))
    if xs[-1] + tile < W:
        xs.append(max(W - tile, 0))
    found = []
    for oy in ys:
        for ox in xs:
            t = rgb[oy : oy + tile, ox : ox + tile]
            th, tw = t.shape[:2]
            if torch_mod is not None:
                with torch_mod.no_grad():
                    masks = gen.generate(t)
            else:
                masks = gen.generate(t)
            for b in select_berries(t, masks, **sel_kw):
                m = b["mask"]
                py, px = np.nonzero(m)
                # neighbouring tiles supply berries cut by an inner tile edge
                cut = px.min() <= 2 or py.min() <= 2 or px.max() >= tw - 3 or py.max() >= th - 3
                if cut:
                    continue
                b = {k: v for k, v in b.items() if k != "mask"}
                b["py"], b["px"] = py + oy, px + ox
                b["cx"] += ox
                b["cy"] += oy
                found.append(b)
    # keep the rounder detection where tiles overlap
    found.sort(key=lambda b: -b["circularity"])
    kept = []
    for b in found:
        if all(((b['cx'] - k['cx']) ** 2 + (b['cy'] - k['cy']) ** 2 > (0.6 * min(b['r_px'], k['r_px'])) ** 2 for k in kept)):
            kept.append(b)
    return kept


def detect_frame(frame, generator):
    """detect berries, then recover less-round masks near fixed strict detections."""
    from scipy.spatial import cKDTree
    from .common import DETECTIONS, IMAGES, SETTINGS

    name = f"frame{frame:05d}"
    image = cv2.imread(str(IMAGES / (name + ".jpg")))
    if image is None:
        raise FileNotFoundError(IMAGES / (name + ".jpg"))
    scale, tile = SETTINGS["upscale"], SETTINGS["tile"]
    rgb = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    cache = DETECTIONS / "sam_cache" / name
    cache.mkdir(parents=True, exist_ok=True)
    quality = round(100 * SETTINGS["quality"])

    class CachedMasks:
        def __init__(self):
            self.index = 0

        def generate(self, patch):
            path = cache / f"quality{quality}_tile_{self.index:02d}.npz"
            self.index += 1
            if not path.exists():
                import torch
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    masks = generator.generate(patch)
                packed = np.packbits(np.stack([m["segmentation"] for m in masks]), axis=-1)
                np.savez_compressed(path, packed=packed)
            with np.load(path) as saved:
                masks = np.unpackbits(saved["packed"], axis=-1)[..., :patch.shape[1]].astype(bool)
            return [{"segmentation": mask} for mask in masks]

    selector = dict(min_area=SETTINGS["min_area_processed"], max_area_frac=SETTINGS["max_area_original"] * scale**2 / tile**2,
                    color_ratio=SETTINGS["colour_ratio"], colour={"sat_min": SETTINGS["saturation"]},
                    min_circ=SETTINGS["strict_shape"][0], min_solidity=SETTINGS["strict_shape"][1], keep_frac=SETTINGS["keep_fraction"])
    masks = CachedMasks()
    strict = detect_tiled(rgb, masks, tile, SETTINGS["overlap"], selector)
    claimed = np.zeros((height, width), bool)
    for berry in strict:
        claimed[berry["py"], berry["px"]] = True
    centres = np.array([[b["cx"], b["cy"]] for b in strict]).reshape(-1, 2)
    radii = np.array([b["r_px"] for b in strict])
    tree = cKDTree(centres)
    step = int(tile * (1 - SETTINGS["overlap"]))
    xs, ys = list(range(0, width - tile + 1, step)), list(range(0, height - tile + 1, step))
    if xs[-1] + tile < width:
        xs.append(width - tile)
    if ys[-1] + tile < height:
        ys.append(height - tile)
    masks.index = 0
    additions = []
    recovery = dict(selector, min_circ=SETTINGS["nearby_shape"][0], min_solidity=SETTINGS["nearby_shape"][1])
    for oy in ys:
        for ox in xs:
            patch = rgb[oy:oy + tile, ox:ox + tile]
            colour = berry_colour_mask(patch, sat_min=SETTINGS["saturation"])
            eligible = []
            for candidate in masks.generate(patch):
                seg = candidate["segmentation"]
                area = int(seg.sum())
                if not selector["min_area"] <= area <= SETTINGS["max_area_original"] * scale**2 or colour[seg].mean() < selector["color_ratio"]:
                    continue
                free = seg & ~claimed[oy:oy + tile, ox:ox + tile]
                if free.sum() < selector["keep_frac"] * area:
                    continue
                closed = ndimage.binary_closing(free, structure=np.ones((3, 3)))
                labels, count = ndimage.label(closed)
                if not count:
                    continue
                sizes = ndimage.sum(closed, labels, range(1, count + 1))
                piece = labels == int(np.argmax(sizes)) + 1
                if piece.sum() < selector["min_area"]:
                    continue
                shape = shape_stats(piece)
                if shape is None or (shape[0] >= selector["min_circ"] and shape[1] >= selector["min_solidity"]):
                    continue
                yy, xx = np.nonzero(piece)
                centre = np.array([xx.mean() + ox, yy.mean() + oy])
                radius = np.sqrt(piece.sum() / np.pi)
                distance = SETTINGS["neighbour_distance_factor"]
                nearby = tree.query_ball_point(centre, distance * (radius + radii.max())) if len(radii) >= 2 else []
                neighbours = [k for k in nearby if np.linalg.norm(centres[k] - centre) <= distance * (radius + radii[k])]
                if len(neighbours) >= SETTINGS["neighbours"]:
                    eligible.append({"segmentation": free})
            for berry in select_berries(patch, eligible, **recovery):
                if berry["circularity"] >= selector["min_circ"] and berry["solidity"] >= selector["min_solidity"]:
                    continue
                yy, xx = np.nonzero(berry.pop("mask"))
                if xx.min() <= 2 or yy.min() <= 2 or xx.max() >= tile - 3 or yy.max() >= tile - 3:
                    continue
                berry["py"], berry["px"] = yy + oy, xx + ox
                berry["cx"] += ox
                berry["cy"] += oy
                additions.append(berry)
    recovered = []
    for berry in sorted(additions, key=lambda b: -b["circularity"]):
        if all((berry["cx"] - b["cx"])**2 + (berry["cy"] - b["cy"])**2 > (0.6 * min(berry["r_px"], b["r_px"]))**2 for b in recovered):
            recovered.append(berry)
    records = [{"id": i, "recovered": i > len(strict), **{k: v for k, v in berry.items() if k not in ("py", "px")},
                "cx_orig": berry["cx"] / scale, "cy_orig": berry["cy"] / scale, "r_px_orig": berry["r_px"] / scale}
               for i, berry in enumerate(strict + recovered, 1)]
    return {"image": name + ".jpg", "orig_size": [image.shape[1], image.shape[0]], "processed_size": [width, height], "berries": records}
