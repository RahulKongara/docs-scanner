import cv2

from transform import four_point_transform

def find_page(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 200)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    height, width = small.shape[:2]
    min_area = 0.2 * height * width
    
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            break
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for tolerance in (0.02, 0.03, 0.04, 0.05):
            corners = cv2.approxPolyDP(hull, tolerance * perimeter, True)
            if len(corners) != 4:
                continue
            points = corners.reshape(4, 2)
            xs, ys = points[:, 0], points[:, 1]
            if xs.min() < 3 or ys.min() < 3 or xs.max() > width - 4 or ys.max() > height - 4:
                continue
            return points
    return None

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