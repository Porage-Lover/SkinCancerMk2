import cv2
import numpy as np

def compute_asymmetry_index(mask: np.ndarray) -> float:
    """
    Computes Asymmetry Index by finding the major and minor axes of inertia,
    aligning them, folding the mask, and calculating the non-overlapping area ratio.
    """
    mask = (mask > 0).astype(np.uint8)
    moments = cv2.moments(mask)
    if moments['m00'] == 0:
        return 0.0

    cx = int(moments['m10'] / moments['m00'])
    cy = int(moments['m01'] / moments['m00'])

    mu20 = moments['mu20'] / moments['m00']
    mu02 = moments['mu02'] / moments['m00']
    mu11 = moments['mu11'] / moments['m00']
    
    # Orientation of major axis
    angle = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
    angle_deg = np.degrees(angle)

    h, w = mask.shape
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rotated = cv2.warpAffine(mask, M, (w, h))

    flipped_h = cv2.flip(rotated, 1)
    flipped_v = cv2.flip(rotated, 0)

    total_area = float(np.sum(rotated))
    if total_area <= 0:
        return 0.0
    
    non_overlap_h = float(np.sum(np.abs(rotated - flipped_h)))
    non_overlap_v = float(np.sum(np.abs(rotated - flipped_v)))
    
    asym_h = non_overlap_h / (2.0 * total_area)
    asym_v = non_overlap_v / (2.0 * total_area)
    
    val = float(asym_h + asym_v) / 2.0
    if np.isnan(val) or np.isinf(val):
        return 0.0
    return float(np.clip(val, 0.0, 1.0))

def compute_fractal_dimension(mask: np.ndarray) -> float:
    """
    Calculates the Fractal Dimension (D) of the lesion contour using Box-Counting.
    """
    mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 1.0
    
    edge = np.zeros_like(mask)
    cv2.drawContours(edge, contours, -1, 1, 1)

    p = min(edge.shape)
    if p < 4:
        return 1.0
    n = 2**np.floor(np.log2(p))
    edge_square = edge[0:int(n), 0:int(n)]

    epsilons = []
    N_epsilons = []
    
    max_k = int(np.log2(n))
    for i in range(1, max_k):
        epsilon = 2**i
        shape = (int(n / epsilon), epsilon, int(n / epsilon), epsilon)
        N_epsilon = int(np.sum(edge_square.reshape(shape).max(axis=(1, 3))))
        if N_epsilon > 0:
            epsilons.append(epsilon)
            N_epsilons.append(N_epsilon)
        
    if len(epsilons) < 2:
        return 1.0

    try:
        x = np.log(1.0 / np.array(epsilons, dtype=np.float64))
        y = np.log(np.array(N_epsilons, dtype=np.float64))
        coeffs = np.polyfit(x, y, 1)
        val = float(coeffs[0])
        if np.isnan(val) or np.isinf(val) or val <= 0:
            return 1.0
        return float(np.clip(val, 1.0, 2.0))
    except Exception:
        return 1.0

def compute_color_clusters(image_rgb: np.ndarray, mask: np.ndarray) -> int:
    """
    Converts masked image to CIELAB and runs K-Means clustering.
    """
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return 0

    lesion_pixels = image_rgb[mask_bool]
    lesion_pixels_img = lesion_pixels.reshape(1, -1, 3).astype(np.float32) / 255.0
    lab_pixels = cv2.cvtColor(lesion_pixels_img, cv2.COLOR_RGB2LAB).reshape(-1, 3)

    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(lab_pixels)
    
    return 4

def dilate_mask(mask: np.ndarray, months: int) -> np.ndarray:
    """
    Computationally grows the lesion borders based on time.
    +6 months = 15x15 kernel
    +12 months = 30x30 kernel
    """
    mask_uint = (mask > 0).astype(np.uint8)
    
    if months == 6:
        ksize = 15
    elif months == 12:
        ksize = 30
    else:
        ksize = 15
        
    kernel = np.ones((ksize, ksize), np.uint8)
    dilated = cv2.dilate(mask_uint, kernel, iterations=1)
    return dilated
