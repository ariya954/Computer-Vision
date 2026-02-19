import numpy as np
from scipy.linalg import svd, qr

def estimate_params(P):
    """
    Computes intrinsic K, rotation R, and translation t from
    a given camera matrix P.
    
    Args:
        P: Camera matrix (3x4)
        
    Returns:
        K: Intrinsic matrix (3x3)
        R: Rotation matrix (3x3)
        t: Translation vector (3x1)
    """

    # -----------------------------
    # 1. Compute camera center c using SVD
    # -----------------------------
    _, _, Vt = svd(P)
    c = Vt[-1]
    c = c / c[-1]         # normalize homogeneous coordinate
    c = c[:3]             # 3D camera center

    # -----------------------------
    # 2. Compute K and R using RQ decomposition
    # -----------------------------
    M = P[:, :3]          # Left 3x3 submatrix

    # RQ via QR on reversed matrix
    Q, R_inv = qr(np.flipud(M).T)
    R = np.flipud(Q.T)
    K = np.flipud(np.fliplr(R_inv.T))

    # Fix signs to ensure positive diagonal in K
    T = np.diag(np.sign(np.diag(K)))
    K = K @ T
    R = T @ R

    # Normalize K so that K[2,2] = 1
    K = K / K[2, 2]

    # -----------------------------
    # 3. Compute translation t = -R c
    # -----------------------------
    t = -R @ c

    return K, R, t