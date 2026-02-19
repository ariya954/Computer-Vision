import numpy as np
import cv2
from numpy.linalg import inv
import matplotlib.pyplot as plt


# =====================================================
# 1. LOAD CAMERA PARAMETERS
# =====================================================
def load_cameras():
    """
    Reads camera intrinsics/extrinsics and associated images.
    Returns:
        images : list of loaded RGB images
        Ps     : list of 3×4 camera projection matrices (P = K [R | t])
        Ks, Rs, ts : lists of intrinsics, rotations, translations
    """
    images, Ps = [], []
    K_list, R_list, t_list = [], [], []

    with open("../data/templeR_par.txt") as f:
        for line in f.readlines():
            vals = line.strip().split()

            imgname = vals[0]
            K = np.array(vals[1:10], float).reshape(3, 3)
            R = np.array(vals[10:19], float).reshape(3, 3)
            t = np.array(vals[19:22], float).reshape(3, 1)

            # Load the corresponding image
            images.append(cv2.imread("../data/" + imgname))

            # Store matrices
            K_list.append(K)
            R_list.append(R)
            t_list.append(t)

            # Build full camera matrix P = K [R | t]
            Ps.append(K @ np.hstack([R, t]))

    return images, Ps, K_list, R_list, t_list


# =====================================================
# 2. COMPUTE DEPTH RANGE FROM BOUNDING BOX
# =====================================================
def compute_depth_limits(P0):
    """
    Computes approximate min/max depth along the temple bounding box.
    Each 3D corner is projected through the 3rd row of P.
    """
    # Bounding box corners (given in the assignment)
    minx, miny, minz = -0.023121, -0.038009, -0.091940
    maxx, maxy, maxz =  0.078626,  0.121636, -0.017395

    depths = []
    for x in [minx, maxx]:
        for y in [miny, maxy]:
            for z in [minz, maxz]:
                X = np.array([x, y, z, 1.0])
                depths.append(P0[2] @ X)  # depth ≈ third row of P * X

    return min(depths), max(depths)


# =====================================================
# 3. FAST VECTORIZED DEPTHMAP COMPUTATION
# =====================================================
def compute_depthmap(I0, Ps, images, K, R, t, min_depth, max_depth, step):
    """
    Computes per-pixel depth using multi-view Normalized Cross-Correlation (NCC).

    - 5×5 window (25 pixels) around each pixel
    - For each candidate depth, reprojects the 25 points into all other views
      and evaluates NCC between reference patch and sampled patches.
    - Fully vectorized over:
        * all 25 window pixels
        * all depth hypotheses
    """
    H, W = I0.shape[:2]
    S = 5
    off = S // 2
    S2 = S * S

    # Precompute 5×5 window offsets around a pixel
    oy, ox = np.mgrid[-off:off+1, -off:off+1]
    oy, ox = oy.reshape(-1), ox.reshape(-1)

    # Inverse of intrinsics
    Kinv = inv(K)

    # Camera translation term transformed to world frame
    cam_offset = (R.T @ t).reshape(1, 3)

    # Depth samples
    depths = np.arange(min_depth, max_depth, step)
    Nd = len(depths)

    # Use all cameras except the reference (index 0)
    other = list(range(1, len(images)))

    # Output depth map
    depthmap = np.zeros((H, W), float)

    # Convert images to float
    I0f = I0.astype(np.float32)
    images_f = [img.astype(np.float32) for img in images]

    # -------------------------------------------------
    # MAIN LOOP OVER PIXELS
    # -------------------------------------------------
    for y in range(off, H - off):
        print(f"Row {y}/{H}")
        for x in range(off, W - off):

            # Skip dark background pixels
            if I0[y, x].mean() < 10:
                continue

            # 5×5 reference patch coordinates
            yy, xx = y + oy, x + ox
            patch0 = I0f[yy, xx]               # (25, 3)

            # Normalize reference patch for NCC
            ref0 = patch0 - patch0.mean(axis=0)
            ref_norm = np.linalg.norm(ref0)
            if ref_norm < 1e-6:
                continue

            # ------------------------------------------------------
            # Camera rays for all 25 pixels (same for all depths)
            # ------------------------------------------------------
            uv1 = np.stack([xx, yy, np.ones(S2)], axis=1)  # (25, 3)
            rays = (Kinv @ uv1.T).T                        # camera rays
            dirs = (R.T @ rays.T).T                        # world directions

            # ------------------------------------------------------
            # 3D hypotheses for ALL depths at once
            # Xlist has shape (Nd, 25, 3)
            # ------------------------------------------------------
            Xlist = dirs[None, :, :] * depths[:, None, None] - cam_offset

            # Convert to homogeneous coordinates: (Nd, 25, 4)
            Xh = np.concatenate([Xlist, np.ones((Nd, S2, 1))], axis=2)

            # Accumulate NCC scores for each depth
            scores_depth = np.zeros(Nd)

            # ------------------------------------------------------
            # Match against all other camera views
            # ------------------------------------------------------
            for idx in other:
                Ik = images_f[idx]
                Pk = Ps[idx]

                # Project (Nd × 25 × 4) → (Nd × 25 × 3)
                proj = (Pk @ Xh.transpose(0, 2, 1)).transpose(0, 2, 1)
                u = proj[:, :, 0] / proj[:, :, 2]
                v = proj[:, :, 1] / proj[:, :, 2]

                # Prepare for cv2.remap (expects H×W float maps)
                u_flat = u.reshape(Nd * S2, 1).astype(np.float32)
                v_flat = v.reshape(Nd * S2, 1).astype(np.float32)

                # Sample all projected pixels at once
                sampled = cv2.remap(
                    Ik,
                    u_flat, v_flat,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT
                ).reshape(Nd, S2, 3)

                # Compute NCC for each depth
                pk = sampled - sampled.mean(axis=1, keepdims=True)
                pk_norm = np.linalg.norm(pk, axis=(1, 2))
                good = pk_norm > 1e-6

                scores = np.zeros(Nd)
                scores[good] = np.sum(
                    (pk[good] / pk_norm[good][:, None, None]) *
                    (ref0 / ref_norm)[None, :, :],
                    axis=(1, 2)
                )
                scores_depth += scores

            # Best depth = argmax NCC over all depth hypotheses
            best_idx = np.argmax(scores_depth)
            depthmap[y, x] = depths[best_idx]

    return depthmap

# =====================================================
# 4. SIMPLE, GEOMETRY-PRESERVING CLEANER
# =====================================================
def clean_depthmap(depth):
    """
    Very light post-processing:

    - keep geometry exactly as computed
    - normalize valid depths to [0,1]
    - black background
    - small Gaussian blur to reduce speckle

    """
    d = depth.astype(np.float32)

    # Mask of valid depths (> 0)
    valid = d > 0
    if not np.any(valid):
        return d

    # Work only on valid depths
    vals = d[valid]

    # Use robust 5–95 percentile range for normalization
    vmin = np.percentile(vals, 5)
    vmax = np.percentile(vals, 95)

    # Normalize to [0,1] using that range
    d_norm = (d - vmin) / (vmax - vmin + 1e-6)
    d_norm[~valid] = 0.0
    d_norm = np.clip(d_norm, 0.0, 1.0)

    # Gentle Gaussian blur to make the surface cleaner
    d_blur = cv2.GaussianBlur(d_norm, (5, 5), 0)

    return d_blur

# =====================================================
# 5. MAIN PIPELINE
# =====================================================
def main():
    # Load cameras and images
    images, Ps, Ks, Rs, ts = load_cameras()

    I0 = images[0]          # reference view
    K0, R0, t0 = Ks[0], Rs[0], ts[0]

    # Compute raw depth bounds from 3D bounding box
    min_d, max_d = compute_depth_limits(Ps[0])

    # Use the FULL depth interval; robust normalization later
    num_samples = 100
    step = (max_d - min_d) / num_samples

    print("Computing raw depthmap...")
    raw_depth = compute_depthmap(I0, Ps, images, K0, R0, t0, min_d, max_d, step)

    print("Cleaning / normalizing depthmap...")
    depth = clean_depthmap(raw_depth)

    # Display
    plt.figure(figsize=(12, 6))
    plt.imshow(depth, cmap="gray")
    plt.title("Depth Map")
    plt.axis("off")
    plt.show()

    # Save depth as .npy
    np.save("../results/depthmap.npy", raw_depth)
    print("Saved ../results/depthmap.npy")

if __name__ == "__main__":
    main()