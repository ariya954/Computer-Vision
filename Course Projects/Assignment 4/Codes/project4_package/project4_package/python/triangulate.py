import numpy as np

def triangulate(P1, pts1, P2, pts2):
    """
    Linear triangulation of 3D points given 2-view correspondences.

    Args:
        P1:  (3x4) Camera projection matrix of view 1
        pts1: (Nx2) Points in image 1
        P2:  (3x4) Camera projection matrix of view 2
        pts2: (Nx2) Points in image 2

    Returns:
        pts3d: (Nx3) Triangulated 3D points
    """

    N = pts1.shape[0]
    pts3d = np.zeros((N, 3))

    for i in range(N):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]

        A = np.zeros((4, 4))
        A[0] = x1 * P1[2] - P1[0]
        A[1] = y1 * P1[2] - P1[1]
        A[2] = x2 * P2[2] - P2[0]
        A[3] = y2 * P2[2] - P2[1]

        # Solve A X = 0 → use smallest singular vector
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        X = X / X[-1]     # convert homogeneous → Euclidean

        pts3d[i] = X[:3]

    return pts3d