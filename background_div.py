################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Functions module for background approximation and division of a lateral flow
# test window.
#
# Tags:
#
################################################################################
################################################################################

import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_prominences
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
from typing import Any, cast

#######################################################################
# Build a windowed peak-finding helper for a single 1D row signal.
#######################################################################
def _make_peak_finder(
    row,
    prominence_min,
    sigma,
    dy_thresh=None,
    peak_height=10,
    peak_distance=20
):
    """
    Build and return a peak-selection function for a single 1D signal row.

    The returned function searches for the most prominent peak inside a given
    fractional x-range, estimates left and right bounds for that peak using the
    derivative of a smoothed signal, and returns the peak location and value.

    Parameters
    ----------
    row : array-like
        Input 1D signal.
    prominence_min : float
        Minimum prominence required for a candidate peak to be kept.
    sigma : float
        Standard deviation used for Gaussian smoothing and derivative smoothing.
    dy_thresh : float or None, optional
        Threshold applied to the derivative signal when estimating peak bounds.
        If None, a robust threshold is estimated from the derivative MAD.
    peak_height : float, optional
        Minimum peak height passed to `scipy.signal.find_peaks`.
    peak_distance : int, optional
        Minimum spacing between candidate peaks.

    Returns
    -------
    callable
        A function that accepts a fractional window `(start_frac, end_frac)` and
        returns either:
        - None, if no valid peak is found in that window, or
        - a dictionary with keys:
            "bounds"     : tuple[int, int]
            "peak_index" : int
            "peak_value" : float
    """
    # Convert the input row to flat float signal.
    row = np.asarray(row, dtype=float).ravel()
    n = row.size

    # Smoothed signal for peak finding, first derivative for bound finding.
    row_smooth = gaussian_filter1d(row, sigma=sigma, mode="nearest")
    row_dog = gaussian_filter1d(row, sigma=sigma, order=1, mode="nearest")

    # If no derivative threshold supplied, estimate one robustly from the
    # derivative signal using the Median Absolute Deviation.
    if dy_thresh is None:
        mad = np.median(np.abs(row_dog - np.median(row_dog))) + 1e-12
        dy_thresh = 3.0 * mad

    def frac_window_to_idx(window):
        # Convert a fractional x-range (e.g. 0.1, 0.4) into integer indices.
        start = int(round(window[0] * n))
        end = int(round(window[1] * n))

        start = max(0, min(n - 1, start))
        end = max(start + 1, min(n, end))
        return start, end

    def snap_min_abs(i):
        # Snap to a nearby point where the derivative is closest to zero.
        # Helps place the bound on a more stable local transition point.
        j0 = max(0, i - 2)
        j1 = min(n - 1, i + 2)
        return j0 + int(np.argmin(np.abs(row_dog[j0:j1 + 1])))

    def left_bound(peak_idx, region_start):
        # Step left from the peak to estimate where the peak begins.
        i = peak_idx

        # First move through the flatter regions near the top of the peak.
        while i > region_start and abs(row_dog[i]) <= dy_thresh:
            i -= 1

        # Then continue through the positive-slope side until the slope relaxes.
        while i > region_start and row_dog[i] > dy_thresh:
            i -= 1

        return snap_min_abs(i)

    def right_bound(peak_idx, region_end):
        # Step right from the peak to estimate where it begins.
        i = peak_idx

        # Move through flatter region near bottom of peak.
        while i < region_end - 1 and abs(row_dog[i]) <= dy_thresh:
            i += 1

        # Continue through the negative-slope-side until it relaxes.
        while i < region_end - 1 and row_dog[i] < -dy_thresh:
            i += 1
        return snap_min_abs(i)

    def find_best_peak_in_window(window):
        # Convert fractional search window to indices.
        region_start, region_end = frac_window_to_idx(window)
        region = row_smooth[region_start:region_end]

        if region.size < 3:
            return None

        # Find candidate peaks
        candidate_peaks, _ = find_peaks(
            region,
            height=peak_height,
            distance=peak_distance
        )

        if candidate_peaks.size == 0:
            return None

        # Compute peak prominences and only keep peaks above the threshold.
        prominences = peak_prominences(region, candidate_peaks)[0]
        keep = prominences >= prominence_min

        candidate_peaks = candidate_peaks[keep]
        prominences = prominences[keep]

        if candidate_peaks.size == 0:
            return None

        # Choose the single best peak in the window: the most prominent one.
        best_idx = int(np.argmax(prominences))
        peak_local = int(candidate_peaks[best_idx])
        peak_global = region_start + peak_local

        # Estimate left and right bounds of the chosen peak.
        L = left_bound(peak_global, region_start)
        R = right_bound(peak_global, region_end)

        if R < L:
            L, R = R, L

        # Return the detected peak information.
        return {
            "bounds": (int(L), int(R)),
            "peak_index": int(peak_global),
            "peak_value": float(row[peak_global]),
        }

    return find_best_peak_in_window


#######################################################################
# Detect left and right peak regions with adaptive sensitivity.
#######################################################################
def find_peak_regions_adaptive(
    y,
    start_prominence=10.0,
    start_sigma=11.0,
    min_prominence=2.0,
    min_sigma=5.0,
    prominence_step=1.0,
    sigma_step=1.0,
    left_window=(0.05, 0.40),
    right_window=(0.60, 0.95),
    peak_height=10,
    peak_distance=20
):
    """
    Detect up to two peak regions in a 1D signal using adaptive search settings.

    This function looks for one peak in a left x-range and one peak in a right
    x-range. It first tries to detect peaks using the starting prominence and
    smoothing values. If a peak is not found on one side, it progressively
    relaxes the detection settings by lowering the prominence threshold and
    Gaussian smoothing sigma until either:
      1. a peak is found, or
      2. the minimum allowed settings are reached.

    The left and right search windows are handled independently, so one side can
    become more sensitive without affecting the other.

    Parameters
    ----------
    y : array-like
        Input 1D signal.
    start_prominence : float, optional
        Initial minimum prominence required for a peak.
    start_sigma : float, optional
        Initial Gaussian smoothing sigma.
    min_prominence : float, optional
        Lowest allowed prominence threshold.
    min_sigma : float, optional
        Lowest allowed Gaussian smoothing sigma.
    prominence_step : float, optional
        Amount by which prominence is reduced at each retry.
    sigma_step : float, optional
        Amount by which sigma is reduced at each retry.
    left_window : tuple[float, float], optional
        Fractional x-range in which to search for the left peak.
    right_window : tuple[float, float], optional
        Fractional x-range in which to search for the right peak.
    peak_height : float, optional
        Minimum peak height passed to `scipy.signal.find_peaks`.
    peak_distance : int, optional
        Minimum spacing between candidate peaks.

    Returns
    -------
    final_mask : np.ndarray
        Binary mask with ones over the detected peak regions.
    n_peaks : int
        Number of detected peaks (0, 1, or 2).
    final_bounds : np.ndarray
        Array of shape (n_peaks, 2) containing inclusive left/right bounds.
    final_peak_indices : np.ndarray
        Indices of the detected peaks.
    final_peak_values : np.ndarray
        Signal values at the detected peak locations.
    used_prominence : float
        Lowest prominence threshold used among the returned peaks.
    used_sigma : float
        Lowest smoothing sigma used among the returned peaks.
    """
    # Ensure the input is flat floating-point 1D signal.
    y = np.asarray(y, dtype=float).ravel()

    # Return empty outputs if input vector is too short.
    if y.size < 3:
        return (
            np.zeros_like(y, dtype=np.uint8),
            0,
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.empty((0,), dtype=float),
            float(start_prominence),
            float(start_sigma),
        )

    # Attach the adaptive settings used to the returned peak record.
    def make_record(base_record, used_prominence, used_sigma):
        if base_record is None:
            return None

        return {
            "bounds": tuple(base_record["bounds"]),
            "peak_index": int(base_record["peak_index"]),
            "peak_value": float(base_record["peak_value"]),
            "used_prominence": float(used_prominence),
            "used_sigma": float(used_sigma),
        }

    # Search one side only, gradually relaxing detection sensitivity if needed.
    def search_one_side(window):
        prominence = float(start_prominence)
        sigma = float(start_sigma)

        while True:
            find_best_peak_in_window = _make_peak_finder(
                row=y,
                prominence_min=prominence,
                sigma=sigma,
                dy_thresh=None,
                peak_height=peak_height,
                peak_distance=peak_distance,
            )

            # Build a peak finder using the current trial settings.
            record = find_best_peak_in_window(window)
            if record is not None:
                return make_record(record, prominence, sigma)

            # Stop once both parameters have reached their minimum allowed
            # values
            if prominence <= min_prominence and sigma <= min_sigma:
                break

            prominence = max(float(min_prominence),\
                              prominence - prominence_step)
            sigma = max(float(min_sigma), sigma - sigma_step)

        return None

    # First try both sides using the initial settings.
    first_finder = _make_peak_finder(
        row=y,
        prominence_min=start_prominence,
        sigma=start_sigma,
        dy_thresh=None,
        peak_height=peak_height,
        peak_distance=peak_distance,
    )

    left_record = make_record(first_finder(left_window), start_prominence, start_sigma)
    right_record = make_record(first_finder(right_window), start_prominence, start_sigma)

    # If a side failed initially, retry adaptively for that side only.
    if left_record is None:
        left_record = search_one_side(left_window)

    if right_record is None:
        right_record = search_one_side(right_window)

    # Keep only the successfully detected peaks and sort them left to right.
    final_records = []
    if left_record is not None:
        final_records.append(left_record)
    if right_record is not None:
        final_records.append(right_record)

    final_records.sort(key=lambda d: d["bounds"][0])

    # Build a binary mask covering the final detected peak regions.
    final_mask = np.zeros_like(y, dtype=np.uint8)
    for record in final_records:
        L, R = record["bounds"]
        final_mask[L:R + 1] = 1

    # Package bounds, indices, values, and the most relaxed settings used.
    if len(final_records) == 0:
        final_bounds = np.empty((0, 2), dtype=int)
        final_peak_indices = np.empty((0,), dtype=int)
        final_peak_values = np.empty((0,), dtype=float)
        used_prominence = float(start_prominence)
        used_sigma = float(start_sigma)
    else:
        final_bounds = np.asarray([d["bounds"] for d in final_records], dtype=int)
        final_peak_indices = np.asarray([d["peak_index"] for d in final_records], dtype=int)
        final_peak_values = np.asarray([d["peak_value"] for d in final_records], dtype=float)
        used_prominence = min(d["used_prominence"] for d in final_records)
        used_sigma = min(d["used_sigma"] for d in final_records)

    return (
        final_mask,
        len(final_records),
        final_bounds,
        final_peak_indices,
        final_peak_values,
        float(used_prominence),
        float(used_sigma),
    )

################################################################################
# Inpaint masked samples in a 1D signal by interpolation.
################################################################################
def inpaint_row(y, mask):
    """
    Fill masked samples in a 1D signal using linear interpolation.

    Samples where `mask == 1` are treated as missing and replaced by linearly
    interpolated values based on neighbouring unmasked samples. Linear
    extrapolation is used at the ends if needed.

    Parameters
    ----------
    y : array-like
        Input 1D signal.
    mask : array-like
        Binary mask of the same length as `y`, where 1 marks samples to be
        inpainted and 0 marks known samples.

    Returns
    -------
    np.ndarray
        Copy of the signal with masked samples replaced by interpolated values.
    """

    x = np.arange(len(y))

    known_x = x[mask == 0]
    known_y = y[mask == 0]

    f = interp1d(known_x, known_y, kind='linear', fill_value=\
                 cast(Any, "extrapolate"))
    y_filled = y.copy()
    y_filled[mask == 1] = f(x[mask == 1])

    return y_filled

################################################################################
# Refine and tighten the bounds by checking where original signal crosses over
# or "touches" the inpainted signal
################################################################################
def refine_bounds_by_background_crossing(
    y: np.ndarray,
    y_bg: np.ndarray,
    bounds: np.ndarray,
    peak_indices: np.ndarray | list | None = None,
    peak_values: np.ndarray | list | None = None,
    margin: int | np.ndarray | list = 15,
    smooth_sigma: float = 1.0,
    thresh: float = 0.0,
    min_width: int = 3,
    dominance_ratio: float = 1.5,      # 50% taller
    dominant_frac: float = 0.05,       # tighten until 5% of local peak
):
    """
    Refine coarse peak bounds using crossings between the signal and its
    estimated background.

    For each coarse bound, the function examines the background-subtracted
    signal `d = y - y_bg` in a local search window and finds the contiguous
    region around the local maximum where the signal remains above a threshold.
    This produces a tighter estimate of the peak extent.

    Optionally, if exactly two peaks are provided and one is substantially
    stronger than the other, the dominant peak can be tightened further by
    shrinking its bounds until the signal falls to a chosen fraction of that
    peak's local height above background.

    Parameters
    ----------
    y : np.ndarray
        Original 1D signal.
    y_bg : np.ndarray
        Estimated background signal, same length as `y`.
    bounds : np.ndarray
        Array of shape (N, 2) containing coarse peak bounds.
    peak_indices : array-like or None, optional
        Indices of detected peaks. Required only for optional dominant-peak
        tightening.
    peak_values : array-like or None, optional
        Signal values at the detected peak indices. Required only for optional
        dominant-peak tightening.
    margin : int or array-like, optional
        Search margin applied around each coarse bound. May be a single integer
        for all bounds or one value per bound.
    smooth_sigma : float, optional
        Gaussian smoothing sigma applied to `y - y_bg` before refinement.
    thresh : float, optional
        Threshold used to define where the signal is considered above
        background.
    min_width : int, optional
        Minimum allowed refined width. If the refined region is narrower than
        this, the original coarse bound is kept.
    dominance_ratio : float, optional
        Minimum height ratio required for one peak to be considered dominant.
    dominant_frac : float, optional
        Fraction of dominant peak height used for the optional extra
        tightening step.

    Returns
    -------
    np.ndarray
        Array of shape (N, 2) containing refined peak bounds.
    """

    # Convert inputs to flat arrays
    y = np.asarray(y, float).ravel()
    y_bg = np.asarray(y_bg, float).ravel()
    bounds = np.asarray(bounds, int)

    # Signal and background signal should be same size.
    if y.size != y_bg.size:
        raise ValueError(f"y and y_bg must have same length. Got {y.size} vs {y_bg.size}")

    n = y.size

    # If no bounds provided, nothing to refine.
    if bounds.size == 0:
        return bounds

    # Ensure bounds has correct shape (N, 2)
    if bounds.ndim == 1:
        bounds = bounds.reshape(-1, 2)

    # Allow either one shared margin or one margin per bound.
    if np.isscalar(margin):
        margins = np.full(bounds.shape[0], margin, dtype=int)
    else:
        margins = np.asarray(margin, int).ravel()
        if margins.size != bounds.shape[0]:
            raise ValueError(
                f"If margin is array-like, it must have one value per bound. "
                f"Got {margins.size} margins for {bounds.shape[0]} bounds."
            )

    # Prevent negative search margins.
    margins = np.maximum(margins, 0)

    # Work with the signal above background.
    d = y - y_bg
    if smooth_sigma and smooth_sigma > 0:
        d = gaussian_filter1d(d, sigma=smooth_sigma, mode="nearest")

    refined = []

    ############################################################################
    # Stage 1: existing crossing/touching logic
    ############################################################################
    for k, (L, R) in enumerate(bounds):
        margin_i = int(margins[k])

        # Clip coarse
        L0 = int(np.clip(L, 0, n - 1))
        R0 = int(np.clip(R, 0, n - 1))
        if R0 < L0:
            L0, R0 = R0, L0

        # Search window
        a = max(0, L0 - margin_i)
        b = min(n - 1, R0 + margin_i)

        dw = d[a:b + 1]

        # If everything is below threshold, can't refine -> keep coarse
        if np.all(dw <= thresh):
            refined.append((L0, R0))
            continue

        # Pick an anchor peak inside the original coarse region if possible,
        # otherwise within the whole window
        cL = max(a, L0)
        cR = min(b, R0)
        if cR >= cL:
            peak_idx = cL + int(np.argmax(d[cL:cR + 1]))
        else:
            peak_idx = a + int(np.argmax(dw))

        # Expand left/right from peak_idx while d > thresh
        i = peak_idx
        while i > a and d[i - 1] > thresh:
            i -= 1
        j = peak_idx
        while j < b and d[j + 1] > thresh:
            j += 1

        # Safety: if the refined region is tiny, fall back to coarse
        if (j - i + 1) < min_width:
            refined.append((L0, R0))
            continue

        refined.append((i, j))

    refined = np.asarray(refined, dtype=int)

    ############################################################################
    # Stage 2: extra tightening for dominant peak
    ############################################################################
    if peak_indices is not None and peak_values is not None:
        peak_indices = np.asarray(peak_indices, int).ravel()
        peak_values = np.asarray(peak_values, float).ravel()

        if peak_indices.size != 2 or peak_values.size != 2:
            raise ValueError("peak_indices and peak_values must each have exactly 2 elements.")

        # Clip peak indices
        peak_indices = np.clip(peak_indices, 0, n - 1)

        # Local peak heights above background
        local_peaks = peak_values - y_bg[peak_indices]

        # Guard against weird negatives
        local_peaks = np.maximum(local_peaks, 0.0)

        # Determine if one peak is significantly larger
        if local_peaks[0] >= dominance_ratio * local_peaks[1]:
            dominant_peak_idx = 0
        elif local_peaks[1] >= dominance_ratio * local_peaks[0]:
            dominant_peak_idx = 1
        else:
            dominant_peak_idx = None

        if dominant_peak_idx is not None:
            p_idx = int(peak_indices[dominant_peak_idx])
            p_local = float(local_peaks[dominant_peak_idx])

            # Find which refined bound this peak belongs to
            bound_idx = None
            for k, (Lr, Rr) in enumerate(refined):
                if Lr <= p_idx <= Rr:
                    bound_idx = k
                    break

            # Fallback: choose nearest refined bound if peak is not inside one
            if bound_idx is None:
                centers = (refined[:, 0] + refined[:, 1]) / 2.0
                bound_idx = int(np.argmin(np.abs(centers - p_idx)))

            Lr, Rr = refined[bound_idx]

            # Tighten until signal above background drops to 10% of local peak
            level = dominant_frac * p_local

            # Move left from peak while still above level
            left = p_idx
            while left > Lr and d[left - 1] > level:
                left -= 1

            # Move right from peak while still above level
            right = p_idx
            while right < Rr and d[right + 1] > level:
                right += 1

            # For safety: don't allow collapse below min_width
            if (right - left + 1) >= min_width:
                refined[bound_idx] = (left, right)

    return refined

################################################################################
# Remove background illumination by signal-to-background division.
################################################################################
def elim_light(y: np.ndarray, approx_backgnd_illum: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Reduce multiplicative illumination effects by dividing the signal by an
    estimated background illumination profile.

    The input signals are first inverted using `255 - value` so that darker
    assay lines correspond to stronger responses. A small epsilon is added to
    avoid division by zero.

    Parameters
    ----------
    y : np.ndarray
        Original 1D signal.
    approx_backgnd_illum : np.ndarray
        Estimated background illumination signal.
    eps : float, optional
        Small positive constant used to avoid division by zero.

    Returns
    -------
    np.ndarray
        Background-normalised signal.
    """
    # Convert to float64 explicitly
    y = 255 - y
    approx_backgnd_illum = 255 - approx_backgnd_illum

    # Use direct ratio (more stable than log/exp roundtrip)
    result = (y + eps) / (approx_backgnd_illum + eps)

    return result


################################################################################
# Calculate ratio between the means of two regions.
################################################################################
def ratio_of_means(y_reflection_coeffs: np.ndarray, bounds: np.ndarray):
    """
    Calculate the ratio of the mean inverted signal between two bounded regions.

    The input reflection coefficients are clipped to the range [0, 1], inverted
    as `(1 - reflection)`, and then averaged over the two supplied regions.

    Parameters
    ----------
    y_reflection_coeffs : np.ndarray
        1D array of reflection coefficients or background-corrected signal
        values.
    bounds : np.ndarray
        Array of shape (2, 2) containing the inclusive bounds of the two
        regions: [[start1, end1], [start2, end2]].

    Returns
    -------
    ratio : float
        Mean of region 2 divided by mean of region 1.
    mean1 : float
        Mean value of region 1.
    mean2 : float
        Mean value of region 2.
    """

    # Clip reflection coefficients to [0, 1]
    y_clipped = np.clip(y_reflection_coeffs, 0.0, 1.0)

    # Convert to (1 - reflection)
    y_inverted = 1.0 - y_clipped

    # Extract the two regions
    start1, end1 = bounds[0]
    start2, end2 = bounds[1]

    region1 = y_inverted[start1:end1+1]
    region2 = y_inverted[start2:end2+1]

    # Avoid division by zero
    mean1 = np.mean(region1) if region1.size > 0 else np.nan
    mean2 = np.mean(region2) if region2.size > 0 else np.nan

    if np.isnan(mean1) or np.isnan(mean2):
        raise ValueError("Empty or invalid region(s) — check your bounds.")

    ratio = mean2 / mean1

    return ratio, mean1, mean2


################################################################################
# Compute the sum of the signal in each of two bounded regions.
################################################################################
def sums_of_regions(y_inverted, bounds):
    """
    Compute the sum of the signal in each of two bounded regions.

    Parameters
    ----------
    y_inverted : np.ndarray
        1D signal, typically an inverted reflectance-style signal where larger
        values correspond to stronger assay lines.
    bounds : np.ndarray
        Array of shape (2, 2) containing the inclusive bounds of the two
        regions.

    Returns
    -------
    sum1 : float
        Sum over region 1.
    sum2 : float
        Sum over region 2.
    """
    (L1, R1), (L2, R2) = bounds

    region1 = y_inverted[L1:R1 + 1]
    region2 = y_inverted[L2:R2 + 1]

    sum1 = np.sum(region1)
    sum2 = np.sum(region2)

    return sum1, sum2

################################################################################
# Calculate ratio of integrated signal between two bounded regions.
################################################################################
def ratio_of_sums(y_reflection_coeffs, bounds):
    """
    Calculate the ratio of integrated signal between two bounded regions.

    The input reflection coefficients are clipped to the range [0, 1], inverted
    as `(1 - reflection)`, summed over the two supplied regions, and returned
    as a ratio.

    Parameters
    ----------
    y_reflection_coeffs : np.ndarray
        1D array of reflection coefficients or background-corrected signal
        values.
    bounds : np.ndarray
        Array of shape (2, 2) containing the inclusive bounds of the two
        regions.

    Returns
    -------
    ratio : float
        Sum of region 2 divided by sum of region 1.
    sum1 : float
        Sum over region 1.
    sum2 : float
        Sum over region 2.
    """

    # Clip reflection coefficients to [0, 1]
    y_clipped = np.clip(y_reflection_coeffs, 0.0, 1.0)

    # Convert to (1 - reflection)
    y_inverted = 1.0 - y_clipped

    # Find ratio of the sums of regions.
    sum1, sum2 = sums_of_regions(y_inverted, bounds)
    ratio = sum2 / sum1
    return ratio, sum1, sum2