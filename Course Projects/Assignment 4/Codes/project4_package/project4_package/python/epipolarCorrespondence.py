import numpy as np
import cv2

def epipolarCorrespondence(im1, im2, F, pts1):
    """
    Estimate corresponding points in im2 for points pts1 in im1 using epipolar geometry.

    Args:
        im1: (H,W,3) or (H,W) image 1
        im2: (H,W,3) or (H,W) image 2
        F:   (3,3) Fundamental matrix such that x2^T F x1 = 0
        pts1: (N,2) pixel locations in im1
        window_size: half-window radius for patch matching
        search_range: how far along epipolar line to check (in pixels)

    Returns:
        pts2: (N,2) list of corresponding points in im2
    """

    # Hyperparameters
    window_size = 5 # half window size → patch is (2*window_size+1)²
    radius = window_size
    search_step = 1  # sampling step along epipolar line

    # Convert to grayscale float32
    if im1.ndim == 3:
        im1g = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        im1g = im1.astype(np.float32)

    if im2.ndim == 3:
        im2g = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        im2g = im2.astype(np.float32)

    H, W = im1g.shape
    pts2 = np.zeros_like(pts1, dtype=np.float32)

    # Process each point
    for i, (x1, y1) in enumerate(pts1):

        # Build homogeneous point
        x1_h = np.array([x1, y1, 1.0])

        # Epipolar line in im2: l2 = Fx1 = (a, b, c)
        a, b, c = F @ x1_h

        # Get reference window from im1
        x1i, y1i = int(x1), int(y1)
        if x1i < radius or x1i >= W-radius or y1i < radius or y1i >= H-radius:
            continue

        patch1 = im1g[y1i-radius:y1i+radius+1,
                      x1i-radius:x1i+radius+1]

        best_score = 1e18
        best_x2, best_y2 = -1, -1

        # ---- SAMPLE ALONG THE EPIPOLAR LINE ----
        # If line is more horizontal, iterate x; else iterate y
        if abs(b) > abs(a):
            # Iterate x2 
            for x2 in range(radius, W-radius, search_step):
                # Solve ax + by + c = 0  →  y = -(a*x + c) / b
                y2 = int(-(a*x2 + c) / b)
                if y2 < radius or y2 >= H-radius:
                    continue
                
                # Extract patch from im2
                patch2 = im2g[y2-radius:y2+radius+1,
                              x2-radius:x2+radius+1]
                
                # Compute SAD (Manhattan distance)
                score = np.sum(np.abs(patch1 - patch2))

                if score < best_score:
                    best_score = score
                    best_x2, best_y2 = x2, y2

        else:
            # Iterate y2
            for y2 in range(radius, H-radius, search_step):
                # Solve ax + by + c = 0  →  x = -(b*y + c) / a
                x2 = int(-(b*y2 + c) / a)
                if x2 < radius or x2 >= W-radius:
                    continue

                # Extract patch from im2
                patch2 = im2g[y2-radius:y2+radius+1,
                              x2-radius:x2+radius+1]

                # Compute SAD (Manhattan distance)
                score = np.sum(np.abs(patch1 - patch2))
                if score < best_score:
                    best_score = score
                    best_x2, best_y2 = x2, y2

        pts2[i] = [best_x2, best_y2]

    return pts2