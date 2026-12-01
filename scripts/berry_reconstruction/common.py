"""shared paths, reviewed settings and json output."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path.home() / "sam2.1_hiera_large.pt"
IMAGES = ROOT / "data/elena_IMG4679/undistorted/images"
RESULT = ROOT / "outputs/spheres/vine_new_detector"
DETECTIONS = ROOT / "outputs/berries/vine_new_detector"
FRAMES = [237, 120, 180, 311, 60, 100, 140, 220, 260, 300, 340]
SETTINGS = {
    "quality": 0.3,
    "stability": 0.9,
    "saturation": 25,
    "strict_shape": [0.7, 0.88],
    "nearby_shape": [0.5, 0.8],
    "neighbours": 2,
    "neighbour_distance_factor": 1.4,
    "tile": 1024,
    "upscale": 4,
    "overlap": 0.3,
    "min_area_processed": 250,
    "max_area_original": 1500,
    "colour_ratio": 0.5,
    "keep_fraction": 0.7,
    "points_per_side": 48,
    "points_per_batch": 8,
}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def nearby_frames(anchor):
    """return nearby frames and the subset reserved for validation."""
    return list(range(anchor - 3, anchor + 6)), {anchor - 1, anchor + 1, anchor + 3}
