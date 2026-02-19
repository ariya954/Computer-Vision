import numpy as np
import cv2

def get_disparity(im1, im2, maxDisp, windowSize):
    """
    Creates a disparity map from a pair of rectified images using
    sum of squared differences (SSD).
    """

    # Convert to grayscale if needed
    if im1.ndim == 3:
        im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    if im2.ndim == 3:
        im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)

    im1 = im1.astype(np.float32)
    im2 = im2.astype(np.float32)

    H, W = im1.shape
    w = windowSize // 2

    dispM = np.zeros((H, W), dtype=np.float32)

    for y in range(w, H - w):
        for x in range(w + maxDisp, W - w):

            best_disp = 0
            min_ssd = np.inf

            patch1 = im1[y-w:y+w+1, x-w:x+w+1]

            for d in range(maxDisp + 1):
                x2 = x - d
                if x2 - w < 0:
                    continue

                patch2 = im2[y-w:y+w+1, x2-w:x2+w+1]

                ssd = np.sum((patch1 - patch2) ** 2)

                if ssd < min_ssd:
                    min_ssd = ssd
                    best_disp = d

            dispM[y, x] = best_disp

    return dispM