from typing import Optional, List, Dict
import cv2
import numpy as np

def preprocess_frame(
    raw_img: np.ndarray,
    threshold: int = 5,
    enabled_methods: Optional[List[str]] = None,
) -> Dict:
    """预处理：灰度 → 形态学去背景 → 顶帽 → 中值滤波 → 可选边缘增强 → 二值化。

    Args:
        raw_img: BGR 或灰度图。
        threshold: 二值化阈值。
        enabled_methods: 边缘增强方法列表，如 ['sobel', 'laplacian']。

    Returns:
        dict 包含 'binary', 'edge_enhanced', 'shadow_pattern', 'top_hat',
        'top_hat_sobel', 'top_hat_laplacian', 'top_hat_canny',
        'top_hat_unsharp', 'top_hat_clahe_sobel'。
    """
    if enabled_methods is None:
        enabled_methods = ["sobel"]
    enabled_methods = [m.lower() for m in enabled_methods]

    # 灰度转换
    if len(raw_img.shape) == 3 and raw_img.shape[2] == 3:
        gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw_img
    smooth = cv2.GaussianBlur(gray, (3, 3), 1.5)

    # 形态学开运算估计背景
    element = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    shadow = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, element, iterations=9)

    # 顶帽
    top_hat = cv2.subtract(gray, shadow)
    top_hat_median = cv2.medianBlur(top_hat, 5)

    out: Dict = {
        'shadow_pattern': shadow,
        'top_hat': top_hat_median,
    }

    # 可选边缘增强
    if 'sobel' in enabled_methods:
        try:
            sobelx = cv2.Sobel(top_hat_median, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(top_hat_median, cv2.CV_64F, 0, 1, ksize=3)
            mag = cv2.magnitude(sobelx, sobely)
            out['top_hat_sobel'] = np.uint8(255.0 * (mag / (mag.max() + 1e-6)))
        except Exception:
            out['top_hat_sobel'] = None
    else:
        out['top_hat_sobel'] = None

    if 'laplacian' in enabled_methods:
        try:
            lap = cv2.Laplacian(top_hat_median, cv2.CV_64F)
            lap_abs = np.absolute(lap)
            mx = lap_abs.max()
            out['top_hat_laplacian'] = (
                np.uint8(255.0 * (lap_abs / (mx + 1e-12))) if mx > 0
                else np.zeros_like(top_hat_median, dtype=np.uint8)
            )
        except Exception:
            out['top_hat_laplacian'] = None
    else:
        out['top_hat_laplacian'] = None

    if 'canny' in enabled_methods:
        try:
            m = float(np.median(top_hat_median))
            if m > 0:
                sigma = 0.33
                lower = int(max(0, (1.0 - sigma) * m))
                upper = int(min(255, (1.0 + sigma) * m))
                if upper - lower < 10:
                    lower = max(0, int(m * 0.5))
                    upper = min(255, int(m * 1.5) + 10)
            else:
                lower, upper = 30, 120
            edges = cv2.Canny(top_hat_median, lower, upper)
            if edges.max() == 0 and (lower, upper) != (30, 120):
                edges = cv2.Canny(top_hat_median, 30, 120)
            out['top_hat_canny'] = edges
        except Exception:
            out['top_hat_canny'] = None
    else:
        out['top_hat_canny'] = None

    if 'unsharp' in enabled_methods:
        try:
            blur = cv2.GaussianBlur(top_hat_median, (0, 0), 3)
            unsharp = cv2.addWeighted(top_hat_median, 1.5, blur, -0.5, 0)
            out['top_hat_unsharp'] = np.clip(unsharp, 0, 255).astype(np.uint8)
        except Exception:
            out['top_hat_unsharp'] = None
    else:
        out['top_hat_unsharp'] = None

    if 'clahe' in enabled_methods:
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            eq = clahe.apply(top_hat_median)
            sx = cv2.Sobel(eq, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(eq, cv2.CV_64F, 0, 1, ksize=3)
            sm = cv2.magnitude(sx, sy)
            out['top_hat_clahe_sobel'] = np.uint8(255.0 * (sm / (sm.max() + 1e-6)))
        except Exception:
            out['top_hat_clahe_sobel'] = None
    else:
        out['top_hat_clahe_sobel'] = None

    # 二值化
    _, binary = cv2.threshold(top_hat_median, threshold, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, element, iterations=1)
    out['binary'] = binary

    # edge_enhanced：选用 sobel（若启用）否则用顶帽
    edge = out.get('top_hat_sobel')
    if edge is not None:
        out['edge_enhanced'] = edge
    else:
        out['edge_enhanced'] = top_hat_median

    return out
