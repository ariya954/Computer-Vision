import numpy as np
import matplotlib.pyplot as plt
import cv2
import scipy.io as sio
from PIL import Image
from eightpoint import eightpoint
from epipolarCorrespondence import epipolarCorrespondence
from essentialMatrix import essentialMatrix
from camera2 import camera2
from triangulate import triangulate
from displayEpipolarF import displayEpipolarF
from epipolarMatchGUI import epipolarMatchGUI

# --------------------------------------------
# Load images and points
# --------------------------------------------
img1 = cv2.imread('../data/im1.png')
img2 = cv2.imread('../data/im2.png')
pts = np.load('../data/someCorresp.npy', allow_pickle=True).tolist()
pts1 = pts['pts1']
pts2 = pts['pts2']
M = pts['M']

# --------------------------------------------
# Compute Fundamental matrix
# --------------------------------------------
F = eightpoint(pts1, pts2, M)

# displayEpipolarF(img1, img2, F)

# epipolarMatchGUI(img1, img2, F)

# --------------------------------------------
# Load templeCoords and compute epipolar matches
# --------------------------------------------
temple_pts = np.load('../data/templeCoords.npy', allow_pickle=True).tolist()
temple_pts1 = temple_pts['pts1']
temple_pts2 = epipolarCorrespondence(img1, img2, F, temple_pts1)

# --------------------------------------------
# Essential matrix and intrinsics
# --------------------------------------------
intrinsics = np.load('../data/intrinsics.npy', allow_pickle=True).item()
K1 = intrinsics['K1']
K2 = intrinsics['K2']
E = essentialMatrix(F, K1, K2)
# print("Estimated Essential Matrix E:")
# print(E)

# --------------------------------------------
# Projection matrix P1
# --------------------------------------------
P1 = K1 @ np.hstack((np.eye(3), np.zeros((3,1))))

# --------------------------------------------
# Test all 4 camera matrices from E
# --------------------------------------------
best_num_valid = -1
best_pts3d = None
best_M2 = None

M2s = camera2(E) # M2s are [R | t]
for i in range(4):   
    M2 = M2s[:, :, i]    
    P2 = K2 @ M2
    
    pts3d = triangulate(P1, temple_pts1, P2, temple_pts2)
    # pts3d = triangulate(P1, pts1, P2, pts2)

    # Depth tests
    X1 = pts3d[:, 2] > 0                          # camera 1 Z
    homo = np.hstack((pts3d, np.ones((len(pts3d), 1))))
    X2 = (P2 @ homo.T)[2] > 0                     # camera 2 Z

    num_valid = np.sum(X1 & X2)
    print("Valid pts:", num_valid)

    if num_valid > best_num_valid:
        best_num_valid = num_valid
        best_pts3d = pts3d
        best_M2 = M2
        # ensure R is valid rotation (det=+1)
        if np.linalg.det(best_M2[:,:3]) < 0:
            best_M2[:, :3] *= -1
            best_M2[:, 3]  *= -1

# --------------------------------------------
# Final chosen P2 and triangulation
# --------------------------------------------
true_P2 = K2 @ best_M2
# triangulated_pts = triangulate(P1, pts1, true_P2, pts2)
triangulated_pts = triangulate(P1, temple_pts1, true_P2, temple_pts2)

'''
def reprojection_error(P, pts3d, pts):
    homo = np.hstack((pts3d, np.ones((len(pts3d),1))))
    proj = (P @ homo.T).T

    proj /= proj[:, 2:3]   # normalize

    return np.mean( np.linalg.norm(proj[:, :2] - pts, axis=1) )

err1 = reprojection_error(P1, triangulated_pts, pts1)
err2 = reprojection_error(true_P2, triangulated_pts, pts2)

print(err1, err2)
'''

R1, t1 = np.eye(3), np.zeros((3, 1))
R2 = best_M2[:, :3]         # 3×3
t2 = best_M2[:, 3].reshape(3,1)   # 3×1

'''
# write your code here
R1, t1 = np.eye(3), np.zeros((3, 1))
R2, t2 = np.eye(3), np.zeros((3, 1))
'''

# --------------------------------------------
# 3 plots of reconstruction
# --------------------------------------------
def set_axes_equal(ax):
    """Make x,y,z axes of 3D plot have equal scale"""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    max_range = max([x_range, y_range, z_range])

    mid_x = np.mean(x_limits)
    mid_y = np.mean(y_limits)
    mid_z = np.mean(z_limits)

    ax.set_xlim3d([mid_x - max_range/2, mid_x + max_range/2])
    ax.set_ylim3d([mid_y - max_range/2, mid_y + max_range/2])
    ax.set_zlim3d([mid_z - max_range/2, mid_z + max_range/2])

for view, (elev, azim) in enumerate([(85, -90), (35, -135), (10, 60)], 1):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(triangulated_pts[:,0], triangulated_pts[:,1], triangulated_pts[:,2], s=5)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.view_init(elev=elev, azim=azim)
    plt.title(f"Temple Reconstruction - View {view}")
    set_axes_equal(ax)
    plt.show()

# --------------------------------------------
# Save extrinsic parameters
# --------------------------------------------
np.save('../results/extrinsics.npy', {'R1': R1, 't1': t1, 'R2': R2, 't2': t2})