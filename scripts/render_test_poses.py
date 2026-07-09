"""
Render RGB images at the novel poses listed in a scene's test_poses.csv, using
a trained 3D Gaussian Splatting model.

Bypasses the baseline's Scene/dataset_readers machinery entirely (that path
reads poses from images.bin, which only covers the *training* views) — here
poses come straight from the CSV, so we load the trained point cloud directly
and build a scene.cameras.MiniCam per row ourselves. See
scripts/common/colmap_pose_utils.py for the pose-math conventions this
depends on.

Usage:
    python scripts/render_test_poses.py \
        --model-path outputs/models/scene_001 \
        --csv data/scene_001/test/test_poses.csv \
        --out outputs/renders/scene_001

Must run inside the gaussian_splatting conda env (see docker/Dockerfile) with
GS_ROOT pointing at the cloned baseline repo.
"""

import argparse
import os
import re
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.colmap_pose_utils import build_world_view_and_proj  # noqa: E402
from common.scene_io import read_test_poses  # noqa: E402

GS_ROOT = os.environ.get("GS_ROOT", "/workspace/gaussian-splatting")
sys.path.insert(0, GS_ROOT)

from arguments import PipelineParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene.cameras import MiniCam  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402


def find_ply(model_path, iteration):
    """Mirror scene/__init__.py's Scene.searchForMaxIteration behavior."""
    pc_dir = os.path.join(model_path, "point_cloud")
    if iteration != -1:
        return os.path.join(pc_dir, f"iteration_{iteration}", "point_cloud.ply")

    iters = []
    for name in os.listdir(pc_dir):
        m = re.match(r"iteration_(\d+)", name)
        if m:
            iters.append(int(m.group(1)))
    if not iters:
        raise FileNotFoundError(f"No iteration_* checkpoints found under {pc_dir}")
    latest = max(iters)
    return os.path.join(pc_dir, f"iteration_{latest}", "point_cloud.ply")


def check_principal_point(poses, tolerance_frac=0.02):
    """Vanilla 3DGS assumes a centered principal point (cx=width/2, cy=height/2).
    An off-center cx/cy is silently ignored by getProjectionMatrix and produces a
    subtly shifted render, so warn loudly instead of failing quietly."""
    offenders = []
    for p in poses[:20]:  # sample check, not exhaustive
        dx = abs(p.cx - p.width / 2) / p.width
        dy = abs(p.cy - p.height / 2) / p.height
        if dx > tolerance_frac or dy > tolerance_frac:
            offenders.append(p.image_name)
    if offenders:
        print(
            f"WARNING: {len(offenders)} sampled poses have cx,cy noticeably off-center "
            f"(e.g. {offenders[:3]}) — this pipeline assumes a centered principal point. "
            "Renders for these poses may be subtly shifted. See colmap_pose_utils.py.",
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="outputs/models/<scene_id>")
    parser.add_argument("--iteration", type=int, default=-1, help="-1 = latest checkpoint")
    parser.add_argument("--csv", required=True, help="path to test_poses.csv")
    parser.add_argument("--out", required=True, help="output directory for rendered PNGs")
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--white-background", action="store_true")
    args = parser.parse_args()

    poses = read_test_poses(args.csv)
    check_principal_point(poses)

    pipe = PipelineParams(argparse.ArgumentParser())
    gaussians = GaussianModel(args.sh_degree)
    ply_path = find_ply(args.model_path, args.iteration)
    print(f"Loading gaussians from {ply_path}")
    gaussians.load_ply(ply_path, False)  # train_test_exp=False: no per-image exposure lookup at test time

    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    os.makedirs(args.out, exist_ok=True)
    for i, p in enumerate(poses):
        world_view_transform, full_proj_transform, FoVx, FoVy = build_world_view_and_proj(
            p.qw, p.qx, p.qy, p.qz, p.tx, p.ty, p.tz, p.fx, p.fy, p.width, p.height
        )
        cam = MiniCam(
            p.width, p.height, FoVy, FoVx, 0.01, 100.0,
            world_view_transform, full_proj_transform,
        )
        with torch.no_grad():
            out = render(cam, gaussians, pipe, background, use_trained_exp=False, separate_sh=False)
        img = out["render"].clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
        Image.fromarray(img).save(os.path.join(args.out, p.image_name))
        if (i + 1) % 10 == 0 or i + 1 == len(poses):
            print(f"[{i + 1}/{len(poses)}] rendered {p.image_name}")

    print(f"Done: {len(poses)} images written to {args.out}")


if __name__ == "__main__":
    main()
