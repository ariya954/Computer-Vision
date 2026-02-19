import numpy as np
from scipy.linalg import svd

def estimate_pose(x, X):
    """
    Estimates the camera matrix P using Direct Linear Transform (DLT).

    Args:
        x: 2D points with shape (2, N)
        X: 3D points with shape (3, N)

    Returns:
        P: Camera projection matrix with shape (3, 4)
    """

    N = x.shape[1]

    # Convert to homogeneous coordinates
    x_h = np.vstack((x, np.ones((1, N))))     # 3 x N
    X_h = np.vstack((X, np.ones((1, N))))     # 4 x N

    # Build DLT matrix A (2N x 12)
    A = []

    for i in range(N):
        X_i = X_h[:, i]      # 4-vector
        u, v, _ = x_h[:, i] # image point

        A.append(np.hstack([ X_i, np.zeros(4), -u * X_i ]))
        A.append(np.hstack([ np.zeros(4), X_i, -v * X_i ]))

    A = np.array(A)   # (2N x 12)

    # Solve A p = 0 using SVD
    _, _, Vt = svd(A)
    P = Vt[-1].reshape(3, 4)

    return P