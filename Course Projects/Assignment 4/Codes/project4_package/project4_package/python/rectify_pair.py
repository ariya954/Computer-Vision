import numpy as np

def rectify_pair(K1, K2, R1, R2, t1, t2):
    """
    Computes stereo rectification matrices M1, M2 and updated camera parameters.
    
    Args:
        K1, K2 : 3x3 intrinsics
        R1, R2 : 3x3 rotations
        t1, t2 : 3x1 translations
    
    Returns:
        M1, M2 : rectification transforms
        K1n, K2n : new intrinsics
        R1n, R2n : new rotations
        t1n, t2n : new translations
    """

    # --- Step 1: Compute camera centers
    c1 = -R1.T @ t1
    c2 = -R2.T @ t2

    # --- Step 2: Build new camera axes

    # New x-axis (baseline direction)
    r1 = (c1 - c2).flatten()
    r1 = r1 / np.linalg.norm(r1)

    # Old left camera z-axis
    old_z = R1[2, :]

    # New y-axis
    r2 = np.cross(old_z, r1)
    r2 = r2 / np.linalg.norm(r2)

    # New z-axis
    r3 = np.cross(r1, r2)
    r3 = r3 / np.linalg.norm(r3)

    # New rotation matrix
    Rn = np.vstack([r1, r2, r3])

    R1n = Rn
    R2n = Rn  # both share same rotation in rectified space

    # --- Step 3: new intrinsics (assignment picks K2)
    K1n = K2.copy()
    K2n = K2.copy()

    # --- Step 4: new translations
    t1n = -c1
    t2n = -c2

    # --- Step 5: Rectification matrices
    M1 = K1n @ R1n @ np.linalg.inv(K1 @ R1)
    M2 = K2n @ R2n @ np.linalg.inv(K2 @ R2)

    return M1, M2, K1n, K2n, R1n, R2n, t1n, t2n