"""Scene discovery and test_poses.csv I/O shared by the pipeline scripts."""

import csv
import glob
import os
from dataclasses import dataclass


@dataclass
class TestPose:
    image_name: str
    qw: float
    qx: float
    qy: float
    qz: float
    tx: float
    ty: float
    tz: float
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


REQUIRED_COLUMNS = [
    "image_name", "qw", "qx", "qy", "qz", "tx", "ty", "tz",
    "fx", "fy", "cx", "cy", "width", "height",
]


def discover_scenes(data_root):
    """Return sorted scene ids (directory names) under data_root/scene_*."""
    return sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(data_root, "scene_*"))
        if os.path.isdir(p)
    )


def scene_train_dir(data_root, scene_id):
    return os.path.join(data_root, scene_id, "train")


def scene_test_poses_csv(data_root, scene_id):
    return os.path.join(data_root, scene_id, "test", "test_poses.csv")


def read_test_poses(csv_path):
    """Parse test_poses.csv into a list of TestPose, validating the header."""
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(
                f"{csv_path}: missing required columns {missing} (found {header})"
            )
        poses = []
        for row in reader:
            poses.append(
                TestPose(
                    image_name=row["image_name"].strip(),
                    qw=float(row["qw"]), qx=float(row["qx"]),
                    qy=float(row["qy"]), qz=float(row["qz"]),
                    tx=float(row["tx"]), ty=float(row["ty"]), tz=float(row["tz"]),
                    fx=float(row["fx"]), fy=float(row["fy"]),
                    cx=float(row["cx"]), cy=float(row["cy"]),
                    width=int(float(row["width"])), height=int(float(row["height"])),
                )
            )
        return poses
