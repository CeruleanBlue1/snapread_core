################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Script for slightly augmenting images.
#
# Tags:
#
################################################################################
################################################################################

from pathlib import Path
import random
import cv2
import numpy as np

################################################################################
# Settings
################################################################################

# INPUT_DIR = r"*/example_LFT_directory"
# OUTPUT_DIR = r"*/example_output_LFT_directory"

# How many augmented copies to create per input image
AUGS_PER_IMAGE = 2

# File extensions to load
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


################################################################################
# Settings to adjust augmentation strengths
################################################################################

# Zoom slightly before rotation so corners are less likely to expose borders
ZOOM_RANGE = (1.00, 1.08)

# Small realistic rotation for handheld phone images
ROTATION_RANGE_DEG = (-6.0, 6.0)

# Small translation / strip position shift
SHIFT_FRAC_X = 0.04   # fraction of width
SHIFT_FRAC_Y = 0.04   # fraction of height

# Perspective skew strength as fraction of image size
PERSPECTIVE_FRAC = 0.035

# Brightness / contrast
BRIGHTNESS_GAIN_RANGE = (0.92, 1.08)
CONTRAST_GAIN_RANGE = (0.92, 1.08)

# Camera noise
GAUSSIAN_NOISE_STD_RANGE = (2.0, 8.0)   # pixel-domain std dev for uint8-like range

# Lighting gradient strength
LIGHTING_GRADIENT_STRENGTH_RANGE = (0.85, 1.15)

# Output JPEG quality
JPEG_QUALITY = 95

# Random seed (set to None for different results each run)
RANDOM_SEED = 42

################################################################################
# Functions
################################################################################

def set_seed(seed: int | None) -> None:
    """Set random seeds for reproducibility."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)


def ensure_output_dir(path: str | Path) -> Path:
    """Create output directory if needed."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Load image as BGR uint8."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    return img


def save_image_bgr(save_path: Path, img: np.ndarray) -> None:
    """Save image as JPEG/PNG depending on suffix."""
    suffix = save_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        cv2.imwrite(str(save_path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    else:
        cv2.imwrite(str(save_path), img)


def clip_uint8(img: np.ndarray) -> np.ndarray:
    """Clip and convert to uint8."""
    return np.clip(img, 0, 255).astype(np.uint8)


################################################################################
# Functions for augmentations
################################################################################

def center_crop_to_original_size(img_zoomed: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """
    Crop the center region of a zoomed image back to the original size.
    """
    h, w = img_zoomed.shape[:2]

    start_x = (w - out_w) // 2
    start_y = (h - out_h) // 2

    return img_zoomed[start_y:start_y + out_h, start_x:start_x + out_w]


def slight_zoom_in(img: np.ndarray, zoom_range: tuple[float, float]) -> np.ndarray:
    """
    Slightly zoom in, then crop back to original size.
    This helps avoid empty borders after later rotation.
    """
    h, w = img.shape[:2]
    zoom = random.uniform(*zoom_range)

    if abs(zoom - 1.0) < 1e-6:
        return img.copy()

    new_w = int(round(w * zoom))
    new_h = int(round(h * zoom))

    zoomed = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    cropped = center_crop_to_original_size(zoomed, w, h)

    return cropped


def rotate_with_reflection(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate image about center using reflection padding to avoid white corners.
    """
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)

    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    rotated = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )
    return rotated


def translate_with_reflection(img: np.ndarray, max_shift_frac_x: float, max_shift_frac_y: float) -> np.ndarray:
    """
    Shift image slightly in x and y using reflection padding.
    This simulates the strip appearing in a slightly different position.
    """
    h, w = img.shape[:2]

    max_dx = int(round(w * max_shift_frac_x))
    max_dy = int(round(h * max_shift_frac_y))

    dx = random.randint(-max_dx, max_dx)
    dy = random.randint(-max_dy, max_dy)

    M = np.array([
        [1, 0, dx],
        [0, 1, dy]
    ], dtype=np.float32)

    shifted = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )
    return shifted


def perspective_skew(img: np.ndarray, frac: float) -> np.ndarray:
    """
    Apply a small perspective warp to simulate phone viewpoint changes.

    We perturb the 4 image corners by a small amount.
    """
    h, w = img.shape[:2]

    max_dx = w * frac
    max_dy = h * frac

    src = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)

    def jitter_point(x: float, y: float) -> list[float]:
        return [
            x + random.uniform(-max_dx, max_dx),
            y + random.uniform(-max_dy, max_dy)
        ]

    dst = np.array([
        jitter_point(0, 0),
        jitter_point(w - 1, 0),
        jitter_point(w - 1, h - 1),
        jitter_point(0, h - 1)
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(
        img,
        H,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )
    return warped


def brightness_contrast_adjust(img: np.ndarray,
                               brightness_range: tuple[float, float],
                               contrast_range: tuple[float, float]) -> np.ndarray:
    """
    Apply small brightness and contrast changes.

    Formula:
        out = img * contrast + offset
    where offset is tied to brightness.
    """
    img_f = img.astype(np.float32)

    contrast = random.uniform(*contrast_range)
    brightness = random.uniform(*brightness_range)

    # Turn brightness into an additive shift around mid tones
    offset = (brightness - 1.0) * 255.0

    out = img_f * contrast + offset
    return clip_uint8(out)


def add_camera_noise(img: np.ndarray, std_range: tuple[float, float]) -> np.ndarray:
    """
    Add mild Gaussian noise to simulate camera sensor noise.
    """
    std = random.uniform(*std_range)

    noise = np.random.normal(loc=0.0, scale=std, size=img.shape).astype(np.float32)
    out = img.astype(np.float32) + noise

    return clip_uint8(out)


def apply_lighting_gradient(img: np.ndarray,
                            strength_range: tuple[float, float]) -> np.ndarray:
    """
    Apply a smooth lighting gradient across the image.

    This simulates uneven illumination from phone lighting / room lighting.
    """
    h, w = img.shape[:2]
    img_f = img.astype(np.float32)

    # Choose horizontal or vertical gradient
    orientation = random.choice(["horizontal", "vertical"])

    # Brightness multiplier at one side vs the other
    start_gain = random.uniform(*strength_range)
    end_gain = random.uniform(*strength_range)

    if orientation == "horizontal":
        grad_1d = np.linspace(start_gain, end_gain, w, dtype=np.float32)
        grad = np.tile(grad_1d, (h, 1))
    else:
        grad_1d = np.linspace(start_gain, end_gain, h, dtype=np.float32)
        grad = np.tile(grad_1d[:, None], (1, w))

    # Slight smoothing effect by keeping it gentle
    grad = cv2.GaussianBlur(grad, (0, 0), sigmaX=max(w, h) / 8.0, sigmaY=max(w, h) / 8.0)

    # Expand to 3 channels
    grad_3 = np.repeat(grad[:, :, None], 3, axis=2)

    out = img_f * grad_3
    return clip_uint8(out)


def augment_image(img: np.ndarray) -> np.ndarray:
    """
    Full augmentation pipeline.

    Chosen order:
    1. zoom in slightly
    2. small perspective skew
    3. rotate with reflection padding
    4. translate with reflection padding
    5. lighting gradient
    6. brightness / contrast tweak
    7. camera noise
    """
    aug = img.copy()

    # Geometric transforms first
    aug = slight_zoom_in(aug, ZOOM_RANGE)
    aug = perspective_skew(aug, PERSPECTIVE_FRAC)

    angle = random.uniform(*ROTATION_RANGE_DEG)
    aug = rotate_with_reflection(aug, angle)

    aug = translate_with_reflection(aug, SHIFT_FRAC_X, SHIFT_FRAC_Y)

    # Photometric transforms second
    aug = apply_lighting_gradient(aug, LIGHTING_GRADIENT_STRENGTH_RANGE)
    aug = brightness_contrast_adjust(aug, BRIGHTNESS_GAIN_RANGE, CONTRAST_GAIN_RANGE)
    aug = add_camera_noise(aug, GAUSSIAN_NOISE_STD_RANGE)

    return aug



################################################################################
# Main
################################################################################

def main() -> None:
    set_seed(RANDOM_SEED)

    input_dir = Path(INPUT_DIR)
    output_dir = ensure_output_dir(OUTPUT_DIR)

    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )

    if not image_paths:
        print(f"No valid images found in: {input_dir}")
        return

    print(f"Found {len(image_paths)} input images.")
    print(f"Saving results to: {output_dir}")

    total_saved = 0

    for image_path in image_paths:
        try:
            img = load_image_bgr(image_path)
            stem = image_path.stem

            # Save original copy as reference (optional)
            # original_save_path = output_dir / f"{stem}_original.jpg"
            # save_image_bgr(original_save_path, img)
            total_saved += 1

            for i in range(AUGS_PER_IMAGE):
                aug = augment_image(img)
                save_path = output_dir / f"{stem}_aug_{i + 1}.jpg"
                save_image_bgr(save_path, aug)
                total_saved += 1

            print(f"Processed: {image_path.name}")

        except Exception as e:
            print(f"Skipping {image_path.name} due to error: {e}")

    print()
    print(f"Done. Saved {total_saved} images total.")


if __name__ == "__main__":
    main()