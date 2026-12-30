import cv2
import numpy as np

def order_points(pts):
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -start, axis=0).astype("float32")

def four_point_transform(image, pts):
    rect = order_points(pts)
    tl, tr, br, bl = rect
    
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    
    dst = np.array([
        [0, 0],
        [width - 1, 0], 
        [width - 1, height - 1], 
        [0, height - 1],
    ], dtype="float32")
    
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (width, height))