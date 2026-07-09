"""
Local scoring script mirroring the competition formula:

    Score = 0.4 * (1 - LPIPS) + 0.3 * SSIM + 0.3 * clamp(PSNR / psnr_max, 0, 1)

averaged per-image within a scene, then averaged across scenes. Only useful
against ground-truth you actually have (e.g. a public-set holdout you rendered
yourself) — the private test set's ground truth is never available locally.
LPIPS backbone and psnr_max are not specified exactly in the brief; defaults
live in configs/eval_default.yaml — update them if the organizers publish
precise values.

Reuses the baseline's own ssim/psnr implementations (utils/loss_utils.py,
utils/image_utils.py) so local numbers stay consistent with what the model
was optimized against during training. The competition's own scorer may use
a different SSIM/LPIPS implementation; treat absolute scores here as
directional, not authoritative.

Usage:
    python scripts/eval.py --gt-root data_public --pred-root outputs/renders

Expects, per scene:
    <gt-root>/<scene_id>/<image_name>.png
    <pred-root>/<scene_id>/<image_name>.png
"""

import argparse
import glob
import os
import sys

import lpips
import torch
import yaml
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GS_ROOT = os.environ.get("GS_ROOT", "/workspace/gaussian-splatting")
sys.path.insert(0, GS_ROOT)

from utils.image_utils import psnr as gs_psnr  # noqa: E402
from utils.loss_utils import ssim as gs_ssim  # noqa: E402


def load_image01(path):
    return to_tensor(Image.open(path).convert("RGB")).unsqueeze(0)  # (1,3,H,W) in [0,1]


def eval_scene(gt_dir, pred_dir, lpips_fn, psnr_max, device):
    per_image_scores = []
    gt_paths = sorted(glob.glob(os.path.join(gt_dir, "*.png")))
    if not gt_paths:
        return None

    for gt_path in gt_paths:
        name = os.path.basename(gt_path)
        pred_path = os.path.join(pred_dir, name)
        if not os.path.exists(pred_path):
            print(f"  WARNING: missing prediction for {name}, skipping", file=sys.stderr)
            continue

        gt = load_image01(gt_path).to(device)
        pred = load_image01(pred_path).to(device)
        if gt.shape != pred.shape:
            print(f"  WARNING: shape mismatch for {name} (gt={gt.shape}, pred={pred.shape}), skipping", file=sys.stderr)
            continue

        s_ssim = gs_ssim(pred, gt).item()
        s_psnr = gs_psnr(pred, gt).mean().item()
        with torch.no_grad():
            s_lpips = lpips_fn(pred * 2 - 1, gt * 2 - 1).item()  # lpips package expects [-1,1]

        psnr_norm = max(0.0, min(1.0, s_psnr / psnr_max))
        score = 0.4 * (1 - s_lpips) + 0.3 * s_ssim + 0.3 * psnr_norm
        per_image_scores.append(score)

    if not per_image_scores:
        return None
    return sum(per_image_scores) / len(per_image_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-root", required=True, help="root dir containing <scene_id>/<image_name>.png ground truth")
    parser.add_argument("--pred-root", required=True, help="root dir containing <scene_id>/<image_name>.png predictions")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "eval_default.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    lpips_net = cfg["lpips_net"]
    psnr_max = float(cfg["psnr_max"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = lpips.LPIPS(net=lpips_net).to(device).eval()

    scene_ids = sorted(
        d for d in os.listdir(args.gt_root) if os.path.isdir(os.path.join(args.gt_root, d))
    )
    if not scene_ids:
        print(f"No scene directories found under {args.gt_root}", file=sys.stderr)
        sys.exit(1)

    scene_scores = {}
    for scene_id in scene_ids:
        gt_dir = os.path.join(args.gt_root, scene_id)
        pred_dir = os.path.join(args.pred_root, scene_id)
        if not os.path.isdir(pred_dir):
            print(f"[{scene_id}] no predictions found at {pred_dir}, skipping")
            continue
        score = eval_scene(gt_dir, pred_dir, lpips_fn, psnr_max, device)
        if score is None:
            print(f"[{scene_id}] no scoreable image pairs, skipping")
            continue
        scene_scores[scene_id] = score
        print(f"[{scene_id}] score = {score:.4f}")

    if not scene_scores:
        print("No scenes scored.", file=sys.stderr)
        sys.exit(1)

    overall = sum(scene_scores.values()) / len(scene_scores)
    print(f"\nOverall (mean over {len(scene_scores)} scenes): {overall:.4f}")
    print(f"(lpips_net={lpips_net}, psnr_max={psnr_max} — from {args.config})")


if __name__ == "__main__":
    main()
