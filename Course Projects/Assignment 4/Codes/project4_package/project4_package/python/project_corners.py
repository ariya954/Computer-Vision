import numpy as np
import cv2
import matplotlib.pyplot as plt

# 8 bounding box corners (from assignment)
minx, miny, minz = -0.023121, -0.038009, -0.091940
maxx, maxy, maxz =  0.078626,  0.121636, -0.017395

def get_bbox_corners():
    xs = [minx, maxx]
    ys = [miny, maxy]
    zs = [minz, maxz]
    corners = []
    for x in xs:
        for y in ys:
            for z in zs:
                corners.append([x, y, z, 1])
    return np.array(corners).T   # shape 4×8

def project_points(P, X):
    """Project homogeneous 3D points X (4×N) using P (3×4)."""
    PX = P @ X         # shape (3×N)
    xs = PX[0] / PX[2]
    ys = PX[1] / PX[2]
    return xs, ys

def visualize_projected_corners(images, projections):
    for i, (img, pts) in enumerate(zip(images, projections)):
        fig = plt.figure(figsize=(6,6))
        plt.imshow(img[..., ::-1])  # BGR→RGB
        plt.scatter(pts[0], pts[1], c='red', s=40)
        plt.title(f"Projected bounding-box corners: Image {i}")
        plt.show()

def main():
    corners = get_bbox_corners()  # 4×8

    # Load all 5 temple images + parameters
    images = []
    Ps = []
    
    with open("../data/templeR_par.txt") as f:
        for line in f.readlines():
            vals = line.strip().split()
            imgname = vals[0]
            K = np.array(vals[1:10], dtype=float).reshape(3,3)
            R = np.array(vals[10:19], dtype=float).reshape(3,3)
            t = np.array(vals[19:22], dtype=float).reshape(3,1)

            P = K @ np.hstack([R, t])
            Ps.append(P)

            img = cv2.imread("../data/" + imgname)
            images.append(img)

    projections = []
    for P in Ps:
        xs, ys = project_points(P, corners)
        projections.append((xs, ys))

    visualize_projected_corners(images, projections)

if __name__ == "__main__":
    main()