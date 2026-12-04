import base64
import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _propose_lesion_box(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propose coarse bounding box and interior centroid prompts for MedSAM.

    Used strictly to generate prompts for SamPredictor; never returned as a
    segmentation mask fallback. Falls back to a central 60% box when no dark
    interior component is detected (e.g., amelanotic or erythematous lesions).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    _, dark_pixels = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_pixels = cv2.morphologyEx(dark_pixels, cv2.MORPH_OPEN, kernel)
    dark_pixels = cv2.morphologyEx(dark_pixels, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark_pixels, connectivity=8)
    substantial_labels = [
        label
        for label in range(1, count)
        if stats[label, cv2.CC_STAT_AREA] >= 16
        and stats[label, cv2.CC_STAT_LEFT] > 0
        and stats[label, cv2.CC_STAT_TOP] > 0
        and stats[label, cv2.CC_STAT_LEFT] + stats[label, cv2.CC_STAT_WIDTH] < width
        and stats[label, cv2.CC_STAT_TOP] + stats[label, cv2.CC_STAT_HEIGHT] < height
    ]

    if not substantial_labels:
        x0 = int(width * 0.2)
        y0 = int(height * 0.2)
        x1 = int(width * 0.8)
        y1 = int(height * 0.8)
        point_coords = np.array([[width * 0.5, height * 0.5]], dtype=np.float32)
        box = np.array([x0, y0, x1, y1], dtype=np.float32)
        return point_coords, box

    largest_area = max(int(stats[label, cv2.CC_STAT_AREA]) for label in substantial_labels)
    minimum_area = max(16, int(largest_area * 0.08))

    point_coords_list: list[list[float]] = []
    xs_all: list[int] = []
    ys_all: list[int] = []
    for label in substantial_labels:
        if stats[label, cv2.CC_STAT_AREA] >= minimum_area:
            ys, xs = np.where(labels == label)
            point_coords_list.append([float(xs.mean()), float(ys.mean())])
            xs_all.extend([int(xs.min()), int(xs.max())])
            ys_all.extend([int(ys.min()), int(ys.max())])

    x0, x1 = min(xs_all), max(xs_all) + 1
    y0, y1 = min(ys_all), max(ys_all) + 1
    pad_x = max(4, int((x1 - x0) * 0.06))
    pad_y = max(4, int((y1 - y0) * 0.06))
    box = np.array(
        [
            max(0, x0 - pad_x),
            max(0, y0 - pad_y),
            min(width, x1 + pad_x),
            min(height, y1 + pad_y),
        ],
        dtype=np.float32,
    )
    point_coords = np.asarray(point_coords_list, dtype=np.float32)
    return point_coords, box


def segment_lesion_medsam(
    image_rgb: np.ndarray,
    medsam_model: Optional[object],
) -> tuple[np.ndarray, float]:
    """Run MedSAM lesion segmentation and return (binary_mask, mask_area_ratio).

    Never falls back to Otsu thresholding; returns an empty mask (ratio 0.0)
    when MedSAM is unavailable or fails so downstream QC gates enforce
    RETAKE_REQUIRED deterministically.
    """
    height, width = image_rgb.shape[:2]
    if height == 0 or width == 0 or medsam_model is None:
        if medsam_model is None:
            logger.warning("MedSAM model is unavailable; returning empty mask for QC guard.")
        return np.zeros((height, width), dtype=bool), 0.0

    try:
        from segment_anything import SamPredictor

        point_coords, box = _propose_lesion_box(image_rgb)
        predictor = SamPredictor(medsam_model)
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=np.ones(len(point_coords), dtype=np.int32),
            box=box,
            multimask_output=True,
        )
        best_mask = masks[int(np.argmax(scores))].astype(bool)
        mask_area_ratio = float(best_mask.sum()) / float(best_mask.size)
        return best_mask, mask_area_ratio
    except Exception as exc:
        logger.warning("MedSAM segmentation failed; returning empty mask for QC guard: %s", exc)
        return np.zeros((height, width), dtype=bool), 0.0


def render_mask_overlay_base64(image_rgb: np.ndarray, mask: np.ndarray) -> str:
    """Render a semi-transparent red ROI contour overlay encoded as a data URI PNG."""
    overlay = image_rgb.copy()
    mask_bool = np.asarray(mask, dtype=bool)
    if np.any(mask_bool):
        red = np.array([220, 38, 38], dtype=np.uint8)
        overlay[mask_bool] = (0.72 * overlay[mask_bool] + 0.28 * red).astype(np.uint8)
        contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (220, 38, 38), thickness=2)

    bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode lesion overlay PNG.")
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
