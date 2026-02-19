import numpy as np

def get_depth(dispM, K1, K2, R1, R2, t1, t2):
    """
    Creates a depth map from a disparity map (dispM).
    depth(y, x) = b * f / disp(y, x)
    """

    # Extract focal length from K1
    f = K1[0, 0]   # same as K1(1,1) in 1-based indexing

    # Compute camera centers: c = -R^T t
    c1 = -R1.T @ t1
    c2 = -R2.T @ t2

    # Baseline length
    b = np.linalg.norm(c1 - c2)

    # Initialize depth map
    depthM = np.zeros_like(dispM, dtype=np.float32)

    # Compute depth safely (avoid division by zero)
    valid = dispM > 0
    depthM[valid] = (b * f) / dispM[valid]

    return depthM