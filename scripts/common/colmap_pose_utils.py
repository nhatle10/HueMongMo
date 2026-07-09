"""
Camera math mirroring graphdeco-inria/gaussian-splatting's
scene/colmap_loader.py, scene/cameras.py and utils/graphics_utils.py exactly.

Kept as a standalone copy (not an import from GS_ROOT) so render_test_poses.py
has no import-path dependency on the cloned baseline repo's internal module
layout. The conventions below are load-bearing: getting the transpose or sign
wrong here produces a geometrically-plausible-looking but wrong render, which
is very hard to catch by eye. Do not "simplify" this file without re-checking
against upstream.
"""

import math

import numpy as np
import torch


def qvec2rotmat(qvec):
    """qvec = [qw, qx, qy, qz] (COLMAP convention) -> 3x3 rotation matrix."""
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [
                1 - 2 * qy**2 - 2 * qz**2,
                2 * qx * qy - 2 * qz * qw,
                2 * qx * qz + 2 * qy * qw,
            ],
            [
                2 * qx * qy + 2 * qz * qw,
                1 - 2 * qx**2 - 2 * qz**2,
                2 * qy * qz - 2 * qx * qw,
            ],
            [
                2 * qx * qz - 2 * qy * qw,
                2 * qy * qz + 2 * qx * qw,
                1 - 2 * qx**2 - 2 * qy**2,
            ],
        ]
    )


def getWorld2View2(R, t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0):
    """
    R here is expected pre-transposed the way dataset_readers.py hands it in
    (R = qvec2rotmat(qvec).T), so the internal transpose below undoes that and
    the net result is the raw COLMAP world-to-camera matrix [R_colmap | t_colmap].
    Returns a 4x4 float32 numpy array (row-major, world-to-view).
    """
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = (C2W[:3, 3] + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)


def getProjectionMatrix(znear, zfar, fovX, fovY):
    """Assumes a centered principal point (cx=width/2, cy=height/2) — see the
    caller for a note on verifying this assumption against real test_poses.csv
    data before trusting renders at scale."""
    tanHalfFovY = math.tan(fovY / 2)
    tanHalfFovX = math.tan(fovX / 2)

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)
    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


def build_world_view_and_proj(qw, qx, qy, qz, tx, ty, tz, fx, fy, width, height, znear=0.01, zfar=100.0):
    """
    Returns (world_view_transform, full_proj_transform, FoVx, FoVy) as CUDA
    torch tensors, ready to hand to scene.cameras.MiniCam, from a single
    test_poses.csv row's raw fields.
    """
    R = qvec2rotmat([qw, qx, qy, qz]).T  # matches dataset_readers.py's readColmapCameras
    T = np.array([tx, ty, tz])

    world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
    FoVx = focal2fov(fx, width)
    FoVy = focal2fov(fy, height)
    projection_matrix = getProjectionMatrix(znear=znear, zfar=zfar, fovX=FoVx, fovY=FoVy).transpose(0, 1).cuda()
    full_proj_transform = world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0)).squeeze(0)

    return world_view_transform, full_proj_transform, FoVx, FoVy
