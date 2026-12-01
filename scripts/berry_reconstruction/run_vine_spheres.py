"""run berry detection, tracking and multi-view sphere reconstruction."""
import argparse
import gc
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "berry_reconstruction"

from .berry_masks import detect_frame
from .common import CHECKPOINT, DETECTIONS, FRAMES, RESULT, SETTINGS, save_json


def detect_all():
    """run the reviewed detector on anchor frames, reusing saved detections."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    save_json(RESULT / "settings.json", {"detector": SETTINGS, "anchor_frames": FRAMES, "nearby_offsets": list(range(-3, 6)), "holdout_offsets": [-1, 1, 3]})
    model = generator = None
    for frame in FRAMES:
        name = f"frame{frame:05d}"
        dest = DETECTIONS / f"{name}_berries.json"
        if dest.exists():
            print("REUSE DETECTIONS", name, flush=True)
            continue
        if generator is None:
            model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(CHECKPOINT), device="cuda", apply_postprocessing=False)
            generator = SAM2AutomaticMaskGenerator(model, points_per_side=SETTINGS["points_per_side"], points_per_batch=SETTINGS["points_per_batch"], pred_iou_thresh=SETTINGS["quality"], stability_score_thresh=SETTINGS["stability"], crop_n_layers=0, min_mask_region_area=30)
        data = detect_frame(frame, generator)
        data["settings"] = SETTINGS
        save_json(dest, data)
        print("DETECTIONS COMPLETE", name, len(data["berries"]), flush=True)
    del generator, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["detect", "depth", "fit", "merge", "all"], required=True)
    args = parser.parse_args()
    if args.phase in ("detect", "all"):
        detect_all()
    from .vine_sphere_tracking import prepare_depths, fit_all, merge_all
    for phase, action in [("depth", prepare_depths), ("fit", fit_all), ("merge", merge_all)]:
        if args.phase in (phase, "all"):
            action()
