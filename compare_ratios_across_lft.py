################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Find two most prominent peaks in every row of an image and compare their
# ratios using mean and sum.
#
# Tags:
#
################################################################################
################################################################################

import numpy as np
import cv2
import sr_utils
import background_div
from scipy.ndimage import gaussian_filter1d


#######################################################################
# Process one row
#######################################################################
def process_row(row_idx: int, img_8bit: np.ndarray):
    """
    Process one row of an 8-bit grayscale image.

    Returns
    -------
    dict | None
        Dictionary of row results if successful.
        Returns None if fewer than 2 peaks are found.
    """

    # Invert row so dark lines become peaks
    y = 255 - img_8bit[row_idx, :]
    y = np.asarray(y, dtype=float).ravel()

    # Find T/C peak regions
    mask, n_peaks, bounds, peak_indices, peak_values, *_ = (
        background_div.find_peak_regions_adaptive(
            y,
            start_prominence=10.0,
            start_sigma=11.0,
            min_prominence=2.0,
            min_sigma=5.0,
            prominence_step=1.0,
            sigma_step=1.0,
        )
    )

    if n_peaks < 2 or bounds.shape[0] < 2:
        return None

    # Estimate background with masked/inpainted signal
    y_gauss = gaussian_filter1d(y, sigma=9.0, mode="nearest")
    y_filled = background_div.inpaint_row(y_gauss, mask)
    y_filled_gauss = gaussian_filter1d(y_filled, sigma=9.0, mode="nearest")

    # Per-bound margin = 50% of bound width
    margins = []
    for (L, R) in bounds:
        width = R - L
        margin_i = int(np.ceil(0.5 * width))
        margins.append(margin_i)
    margins = np.asarray(margins, dtype=int)

    # Refine bounds
    bounds_refined = background_div.refine_bounds_by_background_crossing(
        y=y,
        y_bg=y_filled_gauss,
        bounds=bounds,
        peak_indices=peak_indices,
        peak_values=peak_values,
        margin=margins,
        smooth_sigma=0.5,
        thresh=0.0,
        min_width=5,
        dominance_ratio=2.50,
        dominant_frac=0.05,
    )

    # Remove local illumination
    light_removed = background_div.elim_light(y, y_filled_gauss)

    # Row ratios
    y_ratio_of_means, mean_left, mean_right = background_div.ratio_of_means(
        light_removed, bounds_refined
    )
    y_ratio_of_sums, sum_left, sum_right = background_div.ratio_of_sums(
        light_removed, bounds_refined
    )

    return {
        "row_index": row_idx,
        "y_ratio_of_means": y_ratio_of_means,
        "y_ratio_of_sums": y_ratio_of_sums,
        "mean_left": mean_left,
        "mean_right": mean_right,
        "sum_left": sum_left,
        "sum_right": sum_right,
        "bounds_refined": bounds_refined,
    }


#######################################################################
# Process image
#######################################################################
def compare_ratios_across_lft(img, img_name="image", SAVE_RESULTS=False):
    """
    Process all rows in the image and aggregate valid-row results.

    Parameters
    ----------
    img : np.ndarray
        Input BGR image loaded by cv2.imread.
    img_name : str
        Friendly image name for saving/reporting.
    SAVE_RESULTS : bool
        If True, save a summary text file.

    Returns
    -------
    dict
        Aggregated results across all valid rows.
    """

    module = "compare_ratios_across_lft"

    if img is None:
        raise FileNotFoundError("Image not found. Check file path.")

    # Convert image to 8-bit greyscale
    img_8bit = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # For each row, calculate the T/C ratios and T & C sums.
    # Only append to row_results if no errors.
    row_results = []
    total_rows = img_8bit.shape[0]

    for row_idx in range(total_rows):
        try:
            result = process_row(row_idx, img_8bit)
            if result is not None:
                row_results.append(result)
        except Exception as e:
            print(f"Row {row_idx} failed: {e}")
            continue

    # Calculate percentage of failed rows and return error if too many failures.
    valid_rows = len(row_results)
    failed_rows = total_rows - valid_rows
    failed_fraction = failed_rows / total_rows

    if failed_fraction >= 0.75:
        raise RuntimeError(
            "Image returned without detection of Test and/or Control signals. "
            "Test strip may be negative."
        )

    # The rows used (i.e. 0, 1, 2, ... 151...).
    rows_used = np.array([r["row_index"] for r in row_results], dtype=int)
    #  The average (mean of T)/(mean of C) across all rows.
    mean_ratios = np.array([r["y_ratio_of_means"] for r in row_results], \
                           dtype=float)
    # The average (sum of T)/(sum of C) across all rows
    sum_ratios = np.array([r["y_ratio_of_sums"] for r in row_results], \
                          dtype=float)

    # Calculate the global integrated T/C ratio.
    total_sum_left = np.sum([r["sum_left"] for r in row_results])
    total_sum_right = np.sum([r["sum_right"] for r in row_results])

    global_integrated_TC_ratio = total_sum_right / total_sum_left

    # Append results to dictionary.
    results = {
        "num_valid_rows": len(row_results),
        "rows_used": rows_used,
        "mean_ratios": mean_ratios,
        "sum_ratios": sum_ratios,
        "mean_of_row_mean_ratios": float(np.mean(mean_ratios)),
        "mean_of_row_sum_ratios": float(np.mean(sum_ratios)),
        "total_sum_left": float(total_sum_left),
        "total_sum_right": float(total_sum_right),
        "global_integrated_TC_ratio": float(global_integrated_TC_ratio),
        "row_results": row_results,
    }

    if SAVE_RESULTS:
        # Create results path.
        results_path = sr_utils.make_results_path(module, img_name)
        summary_path = results_path / "summary_all_rows.txt"

        # Write to path.
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("==================================================\n")
            f.write("SUMMARY ACROSS ALL VALID ROWS\n")
            f.write("==================================================\n")
            f.write(f"Image name: {img_name}\n")
            f.write(f"Number of valid rows used: {len(row_results)}\n")
            f.write(f"Rows used: {rows_used.tolist()}\n\n")
            f.write(f"Average of row mean-ratios: {np.mean(mean_ratios)}\n")
            f.write(f"Average of row sum-ratios: {np.mean(sum_ratios)}\n")
            f.write(f"Total signal of left line across all valid rows:\
                     {total_sum_left}\n")
            f.write(f"Total signal of right line across all valid rows:\
                     {total_sum_right}\n")
            f.write(f"Integrated T/C-style ratio across all valid rows:\
                     {global_integrated_TC_ratio}\n")

        results["summary_path"] = summary_path

    return results








