"""IRAnalyze-compatible foreground extraction; grayscale intensities are retained."""
import cv2
import numpy as np

MODES = ('raw', 'tophat2', 'tophat5', 'tophat5_sobel')


def foreground(raw):
    smooth = cv2.GaussianBlur(raw, (3, 3), 1.5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    background = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel, iterations=9)
    return cv2.medianBlur(cv2.subtract(raw, background), 5)


def threshold_gray(image, threshold):
    return np.where(image > threshold, image, 0).astype(np.uint8)


def sobel(image):
    sx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sx, sy)
    return (255 * magnitude / (float(magnitude.max()) + 1e-6)).astype(np.uint8)


def preprocess(raw, mode, top=None):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == 'raw':
        return raw.copy()
    top = foreground(raw) if top is None else top
    gray = threshold_gray(top, 2 if mode == 'tophat2' else 5)
    return sobel(gray) if mode.endswith('sobel') else gray


def binary(top):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(np.uint8(top > 5) * 255, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return np.uint8(labels == 1 + np.argmax(stats[1:, 4])) * 255 if n > 1 else mask
