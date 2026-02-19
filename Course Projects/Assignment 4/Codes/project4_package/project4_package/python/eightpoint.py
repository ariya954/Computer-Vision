import numpy as np
from numpy.linalg import svd
from refineF import refineF

def eightpoint(pts1, pts2, M):
    """
    pts1, pts2: Nx2 arrays of (x, y)
    M: max(imwidth, imheight)
    """

    # ------------------------------------------------------------
    # 1. Normalize points by dividing by M
    # ------------------------------------------------------------
    T = np.array([
        [1/M,   0,   0],
        [0,   1/M,   0],
        [0,     0,   1]
    ])

    # convert to homogeneous and scale
    pts1_norm = (T @ np.column_stack((pts1, np.ones(len(pts1)))).T).T
    pts2_norm = (T @ np.column_stack((pts2, np.ones(len(pts2)))).T).T

    x1, y1 = pts1_norm[:, 0], pts1_norm[:, 1]
    x2, y2 = pts2_norm[:, 0], pts2_norm[:, 1]


    # ------------------------------------------------------------
    # 2. Build matrix A
    # Each row: [x2*x1, x2*y1, x2,  y2*x1, y2*y1, y2,  x1, y1, 1]
    # ------------------------------------------------------------
    N = pts1.shape[0]
    A = np.zeros((N, 9))
    A[:, 0] = x2 * x1
    A[:, 1] = x2 * y1
    A[:, 2] = x2
    A[:, 3] = y2 * x1
    A[:, 4] = y2 * y1
    A[:, 5] = y2
    A[:, 6] = x1
    A[:, 7] = y1
    A[:, 8] = 1


    # ------------------------------------------------------------
    # 3. Solve Af = 0 using SVD (smallest singular value)
    # ------------------------------------------------------------
    _, _, Vt = svd(A)
    F = Vt[-1].reshape(3, 3)


    # ------------------------------------------------------------
    # 4. Enforce rank 2 on F (via SVD)
    # ------------------------------------------------------------
    U, S, Vt = svd(F)
    S[2] = 0      # force last singular value to zero
    F_rank2 = U @ np.diag(S) @ Vt


    # ------------------------------------------------------------
    # 5. Optional refinement (recommended)
    # ------------------------------------------------------------
    F_refined = refineF(F_rank2, pts1_norm[:, :2], pts2_norm[:, :2])


    # ------------------------------------------------------------
    # 6. Unscale F:  F = Tᵀ F T
    # ------------------------------------------------------------
    F_final = T.T @ F_refined @ T

    # Normalize for convenience (optional)
    F_final = F_final / F_final[2, 2]

    return F_final