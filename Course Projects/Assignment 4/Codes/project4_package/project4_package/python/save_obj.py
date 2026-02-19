import numpy as np
import cv2
from numpy.linalg import inv

# =============================================================
# 1. Load reference camera (camera 0) from templeR_par.txt
# =============================================================
def load_reference_camera(param_file="../data/templeR_par.txt"):
    with open(param_file) as f:
        line = f.readlines()[0].strip().split()

    K = np.array(line[1:10], float).reshape(3, 3)
    R = np.array(line[10:19], float).reshape(3, 3)
    t = np.array(line[19:22], float).reshape(3, 1)
    imgname = line[0]

    # Load reference image (OpenCV reads BGR)
    image = cv2.imread("../data/" + imgname)
    return K, R, t, image

# =============================================================
# 2. Convert depthmap → OBJ point cloud
# =============================================================
def save_pointcloud_obj(depth, K, R, t, image=None,
                        stride=2,
                        filename="../results/temple_pointcloud.obj"):
    """
    Convert depthmap to 3D point cloud and save as OBJ.

    depth: H×W depth (NOT normalized; raw depth)
    K,R,t: intrinsics and pose of reference camera
    image: optional for RGB coloring
    stride: skip pixels to reduce file size
    """
    H, W = depth.shape
    Kinv = inv(K)
    R = np.asarray(R)
    t = t.reshape(3)

    # Convert BGR→RGB if available
    if image is not None:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    else:
        img_rgb = None

    with open(filename, "w") as f:
        for v in range(0, H, stride):
            for u in range(0, W, stride):

                d = depth[v, u]
                if d <= 0:   # skip invalid depths
                    continue

                # Camera ray
                uv1 = np.array([u, v, 1.0])
                cam_ray = Kinv @ uv1
                X_cam = cam_ray * d

                # Transform to world coordinates
                X_world = R.T @ (X_cam - t)
                x, y, z = X_world

                if img_rgb is not None:
                    r, g, b = img_rgb[v, u]
                    f.write(f"v {x} {y} {z} {r} {g} {b}\n")
                else:
                    f.write(f"v {x} {y} {z}\n")

    print(f"Saved OBJ point cloud → {filename}")

# =============================================================
# 3. MAIN: load depthmap + camera → export OBJ
# =============================================================
def main():
    # Load saved depthmap
    depth = np.load("../results/depthmap.npy")
    print("Loaded depthmap:", depth.shape)

    # Load reference camera 0
    K, R, t, image = load_reference_camera()
    print("Loaded reference camera and image.")

    # Save OBJ
    save_pointcloud_obj(
        depth=depth,
        K=K, R=R, t=t,
        image=image,
        stride=2,  # use 3–4 if file is too large
        filename="../results/pointcloud.obj"
    )


if __name__ == "__main__":
    main()