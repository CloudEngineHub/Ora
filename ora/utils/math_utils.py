"""Rigid body transformation utilities.

Provides rotation representations not natively supported by SciPy:
  - 6D rotation (Zhou et al. 2019, first two columns of rotation matrix)
  - Quaternion (xyzw) to axis-angle and 6D rotation conversions
  - Franka frame conversions to canonical ``panda_hand``

All functions accept and return numpy arrays. Quaternions use the
(x, y, z, w) convention consistent with robosuite and SciPy.
Note: MuJoCo uses wxyz (scalar-first); robosuite converts to xyzw.

For standard conversions between quaternion, axis-angle, Euler, and
rotation matrix representations, use scipy.spatial.transform.Rotation
directly — it provides fully vectorized, numerically stable implementations.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Quaternion → Axis-angle
# ---------------------------------------------------------------------------


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (xyzw) to axis-angle (3D).

    Args:
        quat: (..., 4) quaternion array in (x, y, z, w) order.

    Returns:
        (..., 3) axis-angle array. Angle = norm of the vector.
    """
    quat = np.asarray(quat, dtype=np.float64)
    batch_shape = quat.shape[:-1]
    flat = quat.reshape(-1, 4)
    result = Rotation.from_quat(flat).as_rotvec()
    return result.reshape(*batch_shape, 3)


# ---------------------------------------------------------------------------
# 6D rotation (Zhou et al. 2019)
# ---------------------------------------------------------------------------


def rotmat_to_rot6d(mat: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to 6D representation.

    Takes the first two columns of the rotation matrix.

    Args:
        mat: (..., 3, 3) rotation matrix.

    Returns:
        (..., 6) 6D rotation vector [col0, col1].
    """
    mat = np.asarray(mat, dtype=np.float64)
    col0 = mat[..., :, 0]  # (..., 3)
    col1 = mat[..., :, 1]  # (..., 3)
    return np.concatenate([col0, col1], axis=-1)


def rot6d_to_rotmat(rot6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation representation to rotation matrix.

    Recovers a proper rotation matrix via Gram-Schmidt orthogonalization
    of the two input vectors, then cross product for the third column.

    Args:
        rot6d: (..., 6) 6D rotation vector [col0_raw, col1_raw].

    Returns:
        (..., 3, 3) rotation matrix.
    """
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]

    # Gram-Schmidt — invalid inputs (zero-norm vectors) will NaN loudly
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    dot = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = a2 - dot * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)

    return np.stack([b1, b2, b3], axis=-1)


# ---------------------------------------------------------------------------
# Franka frame conversions to canonical panda_hand
# ---------------------------------------------------------------------------

# Franka URDF: panda_link8 → panda_hand is a pure R_z(−π/4) rotation. So
# R_panda_hand = R_flange · R_z(−π/4).
_R_FLANGE_TO_PANDA_HAND = Rotation.from_euler("z", -np.pi / 4)

# Robosuite MJCF (panda_gripper.xml): right_gripper carries an additional
# R_z(−π/2) on top of right_hand (≡ canonical panda_hand). The grip_site sits
# inside an identity-rotated child of right_gripper. So
# R_grip_site = R_panda_hand · R_z(−π/2)  ⇒  R_panda_hand = R_grip_site · R_z(+π/2).
_R_GRIP_SITE_TO_PANDA_HAND = Rotation.from_euler("z", np.pi / 2)
