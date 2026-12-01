"""run berry detection, tracking and multi-view sphere reconstruction."""

import argparse
import gc
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
if not __package__:
    __package__ = "berry_reconstruction"
import torch
from inspect_sam_masks import OUT, test_neighbor_shapes

from .common import CHECKPOINT, DETECTIONS, FRAMES, RESULT, ROOT, SETTINGS, save_json


def detect_all():
    """run the reviewed detector on anchor frames, reusing saved detections when available."""
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    model = None
    generator = None
    save_json(
        RESULT / "settings.json",
        {
            "detector": SETTINGS,
            "anchor_frames": FRAMES,
            "nearby_offsets": list(range(-3, 6)),
            "holdout_offsets": [-1, 1, 3],
            "note": "Same reviewed detector and neighbouring-shape recovery; same multi-view sphere acceptance criteria as the close-up.",
        },
    )
    for frame in FRAMES:
        name = f"frame{frame:05d}"
        dest = DETECTIONS / f"{name}_berries.json"
        if dest.exists():
            print("REUSE DETECTIONS", name, flush=True)
            continue
        existing = ROOT / f"outputs/berries/cross_frame_review/{name}/permissive_berries.json"
        if frame == 311:
            existing = OUT / "neighbor_shape_review/permissive_berries.json"
        if not existing.exists():
            if generator is None:
                model = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', str(CHECKPOINT), device='cuda', apply_postprocessing=False)
                generator = SAM2AutomaticMaskGenerator(
                    model,
                    points_per_side=SETTINGS["points_per_side"],
                    points_per_batch=SETTINGS["points_per_batch"],
                    pred_iou_thresh=SETTINGS["quality"],
                    stability_score_thresh=SETTINGS["stability"],
                    crop_n_layers=0,
                    min_mask_region_area=30,
                )
            print("START DETECTION", name, flush=True)
            test_neighbor_shapes(frame, generator, roi=(0, 0, 941, 529))
        data = json.loads(existing.read_text())
        data["settings"] = SETTINGS
        save_json(dest, data)
        print("DETECTIONS COMPLETE", name, len(data["berries"]), flush=True)
    del generator, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=['detect', 'depth', 'fit', 'merge', 'scene', 'all'], required=True)
    args = ap.parse_args()
    if args.phase in ("detect", "all"):
        detect_all()
    if args.phase in ("depth", "fit", "merge", "scene", "all"):
        from .vine_sphere_tracking import (
            export_scene,
            fit_all,
            merge_all,
            prepare_depths,
        )

        if args.phase in ("depth", "all"):
            prepare_depths()
        if args.phase in ("fit", "all"):
            fit_all()
        if args.phase in ("merge", "all"):
            merge_all()
        if args.phase in ("scene", "all"):
            export_scene()
