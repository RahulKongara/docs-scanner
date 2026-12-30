import cv2
import numpy as np

from transform import four_point_transform

def candidate_masks(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    big_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    
    median = np.median(blurred)
    for low, high in ((75, 200), (0.5 * median, 1.2 * median), (20, 60)):
        edges = cv2.Canny(blurred, low, high)
        yield cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel), cv2.RETR_LIST
        
    cutoff, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel), cv2.RETR_EXTERNAL
    
    _, pale = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    yield cv2.morphologyEx(pale, cv2.MORPH_OPEN, kernel), cv2.RETR_EXTERNAL
    
    paper = ((hsv[:, :, 1] < 50) & (blurred >= cutoff)).astype("uint8") * 255
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kernel)
    yield cv2.morphologyEx(paper, cv2.MORPH_OPEN, big_kernel), cv2.RETR_EXTERNAL
    

def quad_from_contour(contour):
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for tolerance in (0.02, 0.03, 0.04, 0.05, 0.06):
        corners = cv2.approxPolyDP(hull, tolerance * perimeter, True)
        if len(corners) == 4:
            return corners.reshape(4, 2).astype("float32")
    return None

def corner_angles(quad):
    angles = []
    for i in range(4):
        a, b, c = quad[i-1], quad[i], quad[(i + 1) % 4]
        v1, v2 = a - b, c - b;
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return angles
        

def shape_score(quad, contour, width, height):
    xs, ys = quad[:, 0], quad[:, 1]
    if xs.min() < 3 or ys.min() < 3 or xs.max() > width - 4 or ys.max() > height - 4:
        return 0
    area = cv2.contourArea(quad)
    if area < 0.1 * width * height:
        return 0
    angles = corner_angles(quad)
    if min(angles) < 45 or max(angles) > 135:
        return 0
    fill = min(cv2.contourArea(contour) / area, 1.0)
    return (area / (width * height)) * fill

def paper_share(hsv, quad):
    mask = np.zeros(hsv.shape[:2], dtype="uint8")
    cv2.fillConvexPoly(mask, quad.astype("int32"), 255)
    mask = cv2.erode(mask, np.ones((9, 9), dtype="uint8"))
    inside = hsv[mask > 0]
    if len(inside) == 0:
        return 0
    saturation, value = inside[:, 1], inside[:, 2]
    is_paper = (saturation < 60) & (value > 0.75 * np.median(value))
    return is_paper.mean()
    
def find_page(small):
    height, width = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    best, best_score = None, 0
    
    for mask, mode in candidate_masks(small):
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            quad = quad_from_contour(contour)
            if quad is None:
                continue
            shape = shape_score(quad, contour, width, height)
            if shape == 0:
                continue
            paper = paper_share(hsv, quad)
            if paper < 0.8:
                continue
            score = shape * paper ** 8
            if score > best_score:
                best, best_score = quad, score
    return best

def scan_image(original):
    ratio = original.shape[0] / 500
    small = cv2.resize(original, (int(original.shape[1] / ratio), 500))
    
    page = find_page(small)
    if page is None:
        return None
    
    warped = four_point_transform(original, page * ratio)
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )