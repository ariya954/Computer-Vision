import numpy as np

def essentialMatrix(F, K1, K2):
    """
    Compute essential matrix from fundamental matrix and camera intrinsics.

    Args:
        F:  (3x3) Fundamental matrix
        K1: (3x3) Intrinsic matrix of camera 1
        K2: (3x3) Intrinsic matrix of camera 2
    
    Returns:
        E:  (3x3) Essential matrix
    """
    E = K2.T @ F @ K1
    
    # Enforce rank-2 constraint
    U, S, Vt = np.linalg.svd(E)
    S = [1, 1, 0]   # keep only 2 non-zero singular values
    E = U @ np.diag(S) @ Vt

    return E