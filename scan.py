import argparse
import sys

import cv2
from transform import four_point_transform

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--image", required=True, help="path to the photo")
args = parser.parse_args()

original = cv2.imread(args.image)

if original is None:
    sys.exit(f"Could no read an image at: {args.image}")
    
ratio = original.shape[0] / 500
small = cv2.resize(original, (int(original.shape[1] / ratio), 500))
print("original:", original.shape, "small:", small.shape)

gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 20, 60)
# cv2.imwrite("output/1_edges.png", edges)

#v2
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
cv2.imwrite("output/1_edges.png", closed)

# v1
contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

height, width = small.shape[:2]
min_area = 0.2 * height * width

def touches_border(points, margin=3):
    xs, ys = points[:, 0], points[:, 1]
    return (
        xs.min() < margin
        or ys.min() < margin
        or xs.max() > width - 1 - margin
        or ys.max() > height - 1 - margin
    )

page = None
for contour in contours:
    if cv2.contourArea(contour) < min_area:
        break
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for tolerance in (0.02, 0.03, 0.04, 0.05):
        corners = cv2.approxPolyDP(hull, tolerance * perimeter, True)
        if len(corners) == 4 and not touches_border(corners.reshape(4, 2)):
            page = corners
            break
    if page is not None:
        break
    
if page is None:
    sys.exit("No page found. Open 1_edges.png to see why.")
    
print("corners:", page.reshape(4, 2).tolist())
outlined = small.copy()
cv2.drawContours(outlined, [page], -1, (0, 255, 0), 2)
cv2.imwrite("output/2_outline.png", outlined)

warped = four_point_transform(original, page.reshape(4, 2) * ratio)
print("warped:", warped.shape)
cv2.imwrite("output/3_warped.png", warped)
warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
scan = cv2.adaptiveThreshold(warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
cv2.imwrite("output/4_scan.png", scan)
print("Saved 4_scan.png")
