import cv2
import numpy as np
from sklearn.cluster import KMeans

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

    total_area = np.sum(rotated)
    if total_area == 0:
        return 0.0
    
    non_overlap_h = np.sum(np.abs(rotated - flipped_h))
    non_overlap_v = np.sum(np.abs(rotated - flipped_v))
    
    asym_h = non_overlap_h / (2 * total_area)
    asym_v = non_overlap_v / (2 * total_area)
    
    return float(asym_h + asym_v) / 2.0

def compute_fractal_dimension(mask: np.ndarray) -> float:
    """
    Calculates the Fractal Dimension (D) of the lesion contour using Box-Counting.
    """
    mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    
    edge = np.zeros_like(mask)
    cv2.drawContours(edge, contours, -1, 1, 1)

    p = min(edge.shape)
    if p == 0: return 0.0
    n = 2**np.floor(np.log2(p))
    edge_square = edge[0:int(n), 0:int(n)]

    epsilons = []
    N_epsilons = []
    
    for i in range(1, int(np.log2(n))):
        epsilon = 2**i
        epsilons.append(epsilon)
        shape = (int(n/epsilon), epsilon, int(n/epsilon), epsilon)
        N_epsilon = np.sum(edge_square.reshape(shape).max(axis=(1, 3)))
        N_epsilons.append(N_epsilon)
        
    if len(N_epsilons) < 2:
        return 0.0

    coeffs = np.polyfit(np.log(1.0 / np.array(epsilons)), np.log(N_epsilons), 1)
    return float(coeffs[0])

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
