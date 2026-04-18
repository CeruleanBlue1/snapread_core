################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Module for extracting the window from a lateral flow test.
# Runs YOLO on the original image, then performs gamma decoding in float,
# warps in linear light, and converts back only at the end.
#
# Tags:
#
################################################################################
################################################################################

from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO


#######################################################################
# Geometry helpers
#######################################################################
# -------------------------------------------------------------
# Find the area of the polygon.
# -------------------------------------------------------------
def polygon_area(pts: np.ndarray) -> float:
    """Shoelace formula for quadrilateral area."""
    # Extract x and y coordinates
    x = pts[:, 0]
    y = pts[:, 1]
    # Use the shoelace formula to find area of the quad
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

# -------------------------------------------------------------
# Find the edge lengths of the polygon.
# -------------------------------------------------------------
def edge_lengths(pts: np.ndarray) -> np.ndarray:
    """Return lengths of the 4 edges in order tl->tr->br->bl->tl."""
    # Calculate the lengths and append to an array.
    lengths = []
    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        lengths.append(np.linalg.norm(p2 - p1))
    return np.asarray(lengths, dtype=float)

# -------------------------------------------------------------
# Work out if the paper window keypoints make a reasonable
# quadrilateral shape.
# -------------------------------------------------------------
def is_reasonable_quad(pts: np.ndarray) -> bool:
    """Basic geometric sanity checks for the detected paper window."""
    # Find the polygon area.
    area = polygon_area(pts)
    if area < 500:
        return False

    # Find the edge lengths of the quadrilateral.
    lengths = edge_lengths(pts)
    top, right, bottom, left = lengths

    if top < right or bottom < left:
        return False

    if np.min(lengths) < 5:
        return False

    return True


#######################################################################
# Image helpers
#######################################################################
# -------------------------------------------------------------
# Load the image.
# -------------------------------------------------------------
def _load_image(image: str | np.ndarray) -> np.ndarray:
    """Load an image from a path or pass through an already-loaded BGR image."""
    # Return error if image array is not correct size.
    if isinstance(image, np.ndarray):
        if image.ndim not in (2, 3):
            raise ValueError("Input image array must be 2D or 3D.")
        return image

    # Read the image.
    img = cv2.imread(str(image))
    if img is None:
        raise ValueError(f"Could not read image: {image}")
    return img

# -------------------------------------------------------------
# Crop each side of the window to remove unwanted border artefacts.
# -------------------------------------------------------------
def _crop_window(
    window: np.ndarray,
    left_right_crop_frac: float,
    top_bottom_crop_frac: float,
) -> np.ndarray:
    """Crop left/right and top/bottom by fractions of width/height."""
    h, w = window.shape[:2]

    # Return error if crop fractions are too large.
    if not (0.0 <= left_right_crop_frac < 0.5):
        raise ValueError("left_right_crop_frac must be in [0.0, 0.5).")
    if not (0.0 <= top_bottom_crop_frac < 0.5):
        raise ValueError("top_bottom_crop_frac must be in [0.0, 0.5).")

    lr_crop_px = int(round(w * left_right_crop_frac))
    tb_crop_px = int(round(h * top_bottom_crop_frac))

    # Determine pixels of the slices.
    x1 = lr_crop_px
    x2 = w - lr_crop_px
    y1 = tb_crop_px
    y2 = h - tb_crop_px

    # Return error if whole image is removed.
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Cropping removed the full image. Check crop settings.")

    # Return sliced image array
    return window[y1:y2, x1:x2]

# -------------------------------------------------------------
# Convert type uint8 to float32
# -------------------------------------------------------------
def uint8_to_float01(img: np.ndarray) -> np.ndarray:
    """
    Convert uint8 image to float32 in [0, 1].
    """
    if img.dtype != np.uint8:
        raise TypeError("uint8_to_float01 expects uint8 input.")
    return img.astype(np.float32) / 255.0

# -------------------------------------------------------------
# Convert float32 to uint8
# -------------------------------------------------------------
def float01_to_uint8(img: np.ndarray) -> np.ndarray:
    """
    Convert float image in [0, 1] to uint8.
    """
    img = np.clip(img, 0.0, 1.0)
    return np.round(img * 255.0).astype(np.uint8)

# -------------------------------------------------------------
# Gamma decode (on float32)
# -------------------------------------------------------------
def gamma_decode_float(img_float: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Gamma-decode an image in float [0, 1] to approximate linear light.

    encoded -> linear
    """
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be > 0.")
    # Raise image to the power of the gamma variable to gamma decode image.
    return np.power(np.clip(img_float, 0.0, 1.0), gamma, dtype=np.float32)

# -------------------------------------------------------------
# Gamma encode (on float32)
# -------------------------------------------------------------
def gamma_encode_float(img_float: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Gamma-encode a linear-light image in float [0, 1] for display.

    linear -> encoded
    """
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be > 0.")
    # Raise image to the power of 1/(gamma variable) to gamma encode image for
    # monitor display.
    return np.power(np.clip(img_float, 0.0, 1.0), 1.0 / gamma, dtype=np.float32)


#######################################################################
# Main extraction
#######################################################################
def extract_window(
    image: str | np.ndarray,
    model_path: str,
    output_size: tuple[int, int] = (800, 160),
    min_kpt_conf: float = 0.50,
    min_box_conf: float = 0.25,
    left_right_crop_frac: float = 0.10,
    top_bottom_crop_frac: float = 0.05,
    apply_gamma_decode: bool = True,
    gamma: float = 2.2,
    return_mode: str = "linear_uint8",
) -> np.ndarray:
    """
    Detect, linearise, warp, and crop the lateral-flow paper window.

    Pipeline
    --------
    1) YOLO runs on the original uint8 image
    2) image is converted to float [0,1]
    3) optional gamma decode
    4) perspective warp
    5) crop
    6) convert to requested return format

    Parameters
    ----------
    image
        Input image path or already-loaded OpenCV image (BGR).
    model_path
        Path to the trained YOLO pose model.
    output_size
        Warped size as (width, height).
    min_kpt_conf
        Minimum required confidence for every keypoint.
    min_box_conf
        Minimum required confidence for the selected box.
    left_right_crop_frac
        Fraction of warped width cropped from both left and right.
    top_bottom_crop_frac
        Fraction of warped height cropped from both top and bottom.
    apply_gamma_decode
        If True, gamma-decode after YOLO detection but before perspective warp.
    gamma
        Decode gamma value.
    return_mode
        One of:
        - "linear_float"   : float32 in [0,1], linear-light
        - "linear_uint8"   : uint8 converted from linear-light
        - "display_uint8"  : uint8 re-encoded for normal viewing

    Returns
    -------
    np.ndarray
        Cropped paper window in the requested format.
    """

    # Check the return mode is valid.
    valid_return_modes = {"linear_float", "linear_uint8", "display_uint8"}
    if return_mode not in valid_return_modes:
        raise ValueError(
            f"return_mode must be one of {sorted(valid_return_modes)}, got {return_mode!r}"
        )

    # Load the image
    img = _load_image(image)
    # Initialise the YOLO model
    model = YOLO(model_path)

    # -------------------------------------------------------------
    # Run pose model on original image
    # -------------------------------------------------------------

    # Run the YOLO model on the image and get its prediction result.
    results = model(img, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        raise ValueError("No detection found.")

    # Check bounding-box confidences and raise error if too low.
    box_confs = result.boxes.conf.cpu().numpy()
    best_idx = int(np.argmax(box_confs))
    best_box_conf = float(box_confs[best_idx])

    if best_box_conf < min_box_conf:
        raise ValueError(f"Best box confidence too low: {best_box_conf:.2f}")

    # Extract the keypoints and keypoint confidences and raise errors if less
    # than 4 keypoints are found, keypoint confidences are too low, or the
    # quadrilateral is not a reasonable shape.
    pts = result.keypoints.xy[best_idx].cpu().numpy()
    confs = result.keypoints.conf[best_idx].cpu().numpy()

    if pts.shape != (4, 2):
        raise ValueError(f"Expected 4 keypoints, got shape {pts.shape}")

    if np.any(confs < min_kpt_conf):
        raise ValueError(f"Low keypoint confidence: {confs}")

    if not is_reasonable_quad(pts):
        raise ValueError("Detected quadrilateral failed sanity checks.")

    # -------------------------------------------------------------
    # Gamma correction
    # -------------------------------------------------------------
    # Convert to float
    img_float = uint8_to_float01(img)

    # Apply gamma decoding to transform into linear light representation
    if apply_gamma_decode:
        img_for_warp = gamma_decode_float(img_float, gamma=gamma)
    else:
        img_for_warp = img_float

    # -------------------------------------------------------------
    # Perspective warp in float linear-light domain
    # -------------------------------------------------------------
    # Initialise source and destination sizes for homography.
    width, height = output_size
    src = np.asarray(pts, dtype=np.float32)
    dst = np.asarray(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    # Get perspective transformation matrix.
    M = cv2.getPerspectiveTransform(src, dst)

    # Warp keypoints to destination size using the matrix.
    window_float = cv2.warpPerspective(
        img_for_warp,
        M,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Crop all sides of window to remove unwanted plastic borders.
    window_float = _crop_window(
        window_float,
        left_right_crop_frac=left_right_crop_frac,
        top_bottom_crop_frac=top_bottom_crop_frac,
    )

    # -------------------------------------------------------------
    # Return in requested format
    # -------------------------------------------------------------
    if return_mode == "linear_float":
        return np.asarray(window_float, dtype=np.float32)

    if return_mode == "linear_uint8":
        return float01_to_uint8(window_float)

    # return_mode == "display_uint8"
    window_display = gamma_encode_float(window_float, gamma=gamma)
    return float01_to_uint8(window_display)