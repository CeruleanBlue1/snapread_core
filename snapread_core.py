################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Snapread core module.
# Runs a module to extract the LFT window and to analyse it.
# Outputs a dictionary of information with relevant data including the T/C
# ratio.
#
# Tags:
#
################################################################################
################################################################################

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from extract_window import extract_window
from compare_ratios_across_lft import compare_ratios_across_lft

#######################################################################
# Core snapread wrapper
#######################################################################
def snapread_core(
    image: str | Path | np.ndarray,
    model_path: str | Path,
    *,
    img_name: str | None = None,
    output_size: tuple[int, int] = (800, 160),
    min_kpt_conf: float = 0.50,
    min_box_conf: float = 0.25,
    left_right_crop_frac: float = 0.10,
    top_bottom_crop_frac: float = 0.10,
    save_results: bool = True,
) -> dict:
    """
    Full Snapread core pipeline for one image.

    Steps
    -----
    1. Detect and extract the paper window from the full cassette image.
    2. Run the test/control ratio analysis across all valid rows of that window.

    Parameters
    ----------
    image
        Input image path or already-loaded OpenCV image (BGR).
    model_path
        Path to the trained YOLO pose model.
    img_name
        Optional friendly name for reporting. If omitted and `image` is a path,
        the file stem is used. Otherwise defaults to "image".
    output_size
        Warped window size as (width, height).
    min_kpt_conf
        Minimum required confidence for every keypoint.
    min_box_conf
        Minimum required confidence for the selected box.
    left_right_crop_frac
        Fraction of warped width cropped from both left and right.
    top_bottom_crop_frac
        Fraction of warped height cropped from both top and bottom.
    save_results
        Passed through to compare_ratios_across_lft.

    Returns
    -------
    dict
        Dictionary containing:
        - "window": extracted paper-window image (BGR)
        - "analysis": results from compare_ratios_across_lft
    """
    # Find an image name.
    if img_name is None:
        if isinstance(image, (str, Path)):
            img_name = Path(image).stem
        else:
            img_name = "lft"

    # Extract cassette window from the image.
    window = extract_window(
        image=str(image) if isinstance(image, Path) else image,
        model_path=str(model_path),
        output_size=output_size,
        min_kpt_conf=min_kpt_conf,
        min_box_conf=min_box_conf,
        left_right_crop_frac=left_right_crop_frac,
        top_bottom_crop_frac=top_bottom_crop_frac,
        apply_gamma_decode=True,
        gamma=2.2,
        return_mode= "linear_uint8",
    )

    # Process cassette window and return a dict of results.
    analysis = compare_ratios_across_lft(
        img=window,
        img_name=img_name,
        SAVE_RESULTS=save_results,
    )

    return {
        "window": window,
        "analysis": analysis,
    }

#######################################################################
# Snapread runner
#######################################################################
if __name__ == "__main__":
    # Build paths relative to this file (so the script is portable).
    here = Path(__file__).resolve().parent

    model_path = here / "runs" / "pose" / "train2" / "weights" / "best.pt"
    image_path = here / "full_annotated_lfts" / "images" / "train" / "lft_01037.jpg"

    # Run snapread
    results = snapread_core(
        image=image_path,
        model_path=model_path,
        left_right_crop_frac=0.075,
        top_bottom_crop_frac=0.20,
        save_results=True,
    )

    # Extract results
    window = results["window"]
    analysis = results["analysis"]

    # Save results
    out_dir = here / "demo_results" / "extracted_window"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{image_path.stem}_window.jpg"
    cv2.imwrite(str(out_path), window)

    print("==================================================")
    print("SNAPREAD CORE")
    print("==================================================")
    print(f"Saved extracted window to: {out_path}")
    print(f"Valid rows used: {analysis['num_valid_rows']}")
    print(f"Average row mean-ratio: {analysis['mean_of_row_mean_ratios']}")
    print(f"Average row sum-ratio: {analysis['mean_of_row_sum_ratios']}")
    print(f"Integrated T/C ratio: {analysis['global_integrated_TC_ratio']}")
