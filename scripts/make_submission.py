"""
Package rendered PNGs into the submission zip structure:

    submission_round1.zip
    ├── scene_001/0001.png
    ├── scene_001/0002.png
    └── ...

Validates each scene's renders against its test_poses.csv before zipping
(missing files, extra/stray files, wrong image dimensions) — cheap insurance
against a late submission rejection for a filename or size mismatch.

Usage:
    python scripts/make_submission.py --data-root data --renders-root outputs/renders --out outputs/submission_round1.zip
"""

import argparse
import os
import sys
import zipfile

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.scene_io import discover_scenes, read_test_poses, scene_test_poses_csv  # noqa: E402


def validate_scene(scene_id, render_dir, poses):
    errors = []
    expected_names = {p.image_name for p in poses}

    if not os.path.isdir(render_dir):
        return [f"{scene_id}: render directory missing: {render_dir}"]

    actual_names = {f for f in os.listdir(render_dir) if f.lower().endswith(".png")}

    missing = expected_names - actual_names
    extra = actual_names - expected_names
    if missing:
        errors.append(f"{scene_id}: missing {len(missing)} render(s), e.g. {sorted(missing)[:5]}")
    if extra:
        errors.append(f"{scene_id}: {len(extra)} unexpected extra file(s), e.g. {sorted(extra)[:5]}")

    pose_by_name = {p.image_name: p for p in poses}
    for name in sorted(expected_names & actual_names):
        p = pose_by_name[name]
        with Image.open(os.path.join(render_dir, name)) as img:
            if img.size != (p.width, p.height):
                errors.append(
                    f"{scene_id}/{name}: size {img.size} != expected ({p.width}, {p.height})"
                )

    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--renders-root", default="outputs/renders")
    parser.add_argument("--out", default="outputs/submission_round1.zip")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--force", action="store_true", help="zip anyway even if validation errors are found")
    args = parser.parse_args()

    scene_ids = args.scenes if args.scenes else discover_scenes(args.data_root)
    if not scene_ids:
        print(f"No scenes found under {args.data_root}", file=sys.stderr)
        sys.exit(1)

    all_errors = []
    scene_poses = {}
    for scene_id in scene_ids:
        csv_path = scene_test_poses_csv(args.data_root, scene_id)
        poses = read_test_poses(csv_path)
        scene_poses[scene_id] = poses
        render_dir = os.path.join(args.renders_root, scene_id)
        errors = validate_scene(scene_id, render_dir, poses)
        all_errors.extend(errors)

    if all_errors:
        print("Validation errors:", file=sys.stderr)
        for e in all_errors:
            print(f"  {e}", file=sys.stderr)
        if not args.force:
            print("\nAborting (pass --force to zip anyway).", file=sys.stderr)
            sys.exit(1)
        print("\n--force set, zipping despite errors.", file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for scene_id in scene_ids:
            render_dir = os.path.join(args.renders_root, scene_id)
            if not os.path.isdir(render_dir):
                continue
            for p in scene_poses[scene_id]:
                src = os.path.join(render_dir, p.image_name)
                if os.path.exists(src):
                    zf.write(src, arcname=f"{scene_id}/{p.image_name}")

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
