import cv2
import numpy as np

page = np.full((1100, 850, 3), 245, dtype="uint8")
cv2.putText(page, "PRACTICE PAGE", (90, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (30, 30, 30), 5)
for y in range(260, 1000, 70):
    cv2.putText(page, f"This is line {y} of the page", (90, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 40), 2)
    
flat = np.array([[0,0], [849, 0], [849, 1099], [0, 1099]], dtype="float32")
tilted = np.array([[330, 200], [1110, 260], [1190, 1430], [220, 1330]], dtype="float32")

M = cv2.getPerspectiveTransform(flat, tilted)
photo = cv2.warpPerspective(page, M, (1400, 1600), borderValue=(70, 60, 50))
cv2.imwrite("images/practice.jpg", photo)
print("Saved images/practice.jpg", photo.shape)

