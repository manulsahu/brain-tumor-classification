"""Shared MRI preprocessing utilities for training and Flask inference."""

import cv2
import imutils
import numpy as np
from tensorflow.keras.applications.vgg19 import preprocess_input

IMAGE_SIZE = (224, 224)


def crop_brain_contour(image_rgb: np.ndarray) -> np.ndarray:
    """Crop brain ROI using grayscale conversion, Gaussian blur, thresholding, and largest contour."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    if not cnts:
        return image_rgb

    largest = max(cnts, key=cv2.contourArea)
    ext_left = int(largest[largest[:, :, 0].argmin()][0][0])
    ext_right = int(largest[largest[:, :, 0].argmax()][0][0])
    ext_top = int(largest[largest[:, :, 1].argmin()][0][1])
    ext_bottom = int(largest[largest[:, :, 1].argmax()][0][1])

    if ext_right <= ext_left or ext_bottom <= ext_top:
        return image_rgb

    cropped = image_rgb[ext_top:ext_bottom, ext_left:ext_right]
    if cropped.size == 0:
        return image_rgb
    return cropped


def preprocess_mri_image(image_path: str, target_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load an MRI image from disk, crop brain contour, resize, and apply VGG19 preprocessing."""
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f"Unable to read image at: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cropped = crop_brain_contour(rgb)
    resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32)
    return preprocess_input(arr)
