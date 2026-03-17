import cv2
from matplotlib import pyplot as plt
import numpy as np

filename = "image-resources/images/medium/medium_2.jpg"

image = cv2.imread(filename)

hsvImage = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

#Colour Space Conversion

height, width, channels = image.shape
int_img = hsvImage.astype(int)

hue=np.empty((height, width), dtype="uint8")
for y in range(height):
    for x in range(width):
        h, s, v = int_img[y, x]
        hue[y, x]=abs(h - (s + v)/2)

height, width, channels = image.shape
int_img = image.astype(int)
greenness = np.empty((height, width), dtype="uint8")
for y in range(height):
    for x in range(width):
        b, g, r = int_img[y,x]
        greenness[y,x]=abs(b - (r + g)/2)

#Noise Reduction Methods:

#Use gaussian blur and median filtering also, however I believe that bilateral filtering produced the best result

bilateralFilter = cv2.bilateralFilter(hue, 10, 150, 150)
#gray = cv2.cvtColor(bilateralFilter, cv2.COLOR_BGR2GRAY)
#Thresholding and Segmentation:

#Apply Watershed algorithm first and then do thresholding afterwards
ret, otsu = cv2.threshold(bilateralFilter, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

kernel = np.ones((5, 5), np.uint8)
opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=2)

sure_bg = cv2.dilate(opening,kernel)

distTransform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
ret, foreground = cv2.threshold(distTransform, 0.4 * distTransform.max(), 255, 0)
foreground = foreground.astype("uint8")

ret, markers = cv2.connectedComponents(foreground)

unknown = cv2.subtract(sure_bg, foreground)
markers = markers+1
markers[unknown==255] = 0

result = image.copy()
markers = cv2.watershed(result, markers)
result[markers == -1] = [255, 0, 0]

mask = np.zeros_like(image, dtype=np.uint8)
mask[markers > 1] = [255, 255, 255]

gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
ret, segmented = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imshow("Image", hsvImage)
cv2.imshow("Grey Image", bilateralFilter)
cv2.imshow("Thresholding", otsu)
cv2.imshow("Mask", mask)
cv2.imshow("Image2", segmented)

cv2.waitKey(0)