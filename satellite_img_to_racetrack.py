
import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'
import cv2
import numpy as np
from scipy.interpolate import splprep, splev


# TODO

img = cv2.imread('montreal.png') 
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow('Gray Image', gray)
cv2.waitKey(0)
ret, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
cv2.imshow('Gray Image', thresh)
cv2.waitKey(0)


# Find contours
# The function returns two values: contours and hierarchy
# cv2.RETR_EXTERNAL retrieves only the extreme outer contours
# cv2.CHAIN_APPROX_SIMPLE compresses horizontal, vertical, and diagonal segments and leaves only their end points
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("contours")
cv2.imshow('Contours', cv2.drawContours(img.copy(), contours, -1, (0,255,0), 3))
cv2.waitKey(0)
