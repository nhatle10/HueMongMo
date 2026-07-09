"""
Loop over every scene under data/ and train a 3DGS model for each, via
subprocess calls to the baseline's train.py (kept out-of-process: train.py
uses module-level globals and a tensorboard writer that aren't safely
reusable across scenes in one interpreter, and per-scene process isolation
avoids CUDA memory fragmentation across many 30k-iteration runs).

Skips scenes that already have a checkpoint at the target iteration, so this
is safe to re-run after an interruption.

Usage:
    python scripts/train_all_scenes.py --data-root data --output-root outputs
    python scripts/train_all_scenes.py --scenes scene_001 --iterations 7000  # smoke test

Must run inside the gaussian_splatting conda env (see docker/Dockerfile) with
GS_ROOT pointing at the cloned baseline repo.
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.scene_io import discover_scenes, scene_train_dir  # noqa: E402

GS_ROOT = os.environ.get("GS_ROOT", "/workspace/gaussian-splatting")


def already_trained(model_path, iterations):
    return os.path.isdir(os.path.join(model_path, "point_cloud", f"iteration_{iterations}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--scenes", nargs="*", default=None, help="subset of scene ids; default = all under data-root")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--data-device", default="cpu")
    parser.add_argument("--white-background", action="store_true")
    args = parser.parse_args()

    scene_ids = args.scenes if args.scenes else discover_scenes(args.data_root)
    if not scene_ids:
        print(f"No scenes found under {args.data_root}", file=sys.stderr)
        sys.exit(1)

    for scene_id in scene_ids:
        source_path = scene_train_dir(args.data_root, scene_id)
        model_path = os.path.join(args.output_root, "models", scene_id)

        if already_trained(model_path, args.iterations):
            print(f"[{scene_id}] already trained at iteration {args.iterations}, skipping")
            continue

        print(f"[{scene_id}] training: source={source_path} model={model_path}")
        cmd = [
            sys.executable, os.path.join(GS_ROOT, "train.py"),
            "-s", source_path,
            "-m", model_path,
            "--iterations", str(args.iterations),
            "--save_iterations", str(args.iterations),
            "--test_iterations", "-1",
            "--sh_degree", str(args.sh_degree),
            "--data_device", args.data_device,
            "--disable_viewer",
            "--quiet",
        ]
        if args.white_background:
            cmd.append("--white_background")
        # deliberately no --eval: test poses are novel views, not a train-image holdout
        subprocess.run(cmd, check=True)

    print(f"Done: trained {len(scene_ids)} scene(s)")


if __name__ == "__main__":
    main()
