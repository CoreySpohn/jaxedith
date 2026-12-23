"""pyEDITH's detector term, in its own convention, for cross-code comparison."""


def detector_noise_rate(
    n_pix,
    dark_current,
    read_noise_e,
    t_read,
    clock_induced_charge,
    t_photon,
):
    """Detector noise count rate Cbd [e/s].

    Uses the variance trick from pyEDITH: ``RN_variance = read_noise_e^2``
    but keeps the same units as ``read_noise_e`` alone (i.e. RN x RN.value).

    With one read per frame, the read variance rate is the variance of one
    read divided by the frame duration (Howell, 2006, Handbook of CCD
    Astronomy, 2nd ed.).

    ``t_photon`` is the inverse of the photon arrival rate per pixel, used
    for the CIC timing term.

    Matches ``pyEDITH.exposure_time_calculator.calculate_CRbd``.

    Args:
        n_pix: number of detector pixels in photometric aperture.
        dark_current: dark current rate [e/pix/s].
        read_noise_e: read noise [e/pix/read].
        t_read: time per frame over which one read is taken [s].
        clock_induced_charge: clock-induced charge [e/pix/frame].
        t_photon: photon counting time [s/frame].
    """
    rn_variance = read_noise_e * read_noise_e
    return n_pix * (
        dark_current + rn_variance / t_read + clock_induced_charge / t_photon
    )


def photon_counting_time(det_CR, det_npix):
    """Frame time for a mean of 1/6.73 electrons per pixel [s].

    Used to compute the CIC timing in ``detector_noise_rate``.
    The factor 6.73 is the historical pyEDITH occupancy prescription.

    Args:
        det_CR: Total detector count rate [e/s] (summed over all sources).
        det_npix: Number of detector pixels.

    Returns:
        t_photon [s]: inverse of (6.73 x counts_per_second_per_pixel).
    """
    counts_per_pix_per_s = det_CR / det_npix
    # Historical occupancy rule, retained for comparison.
    PHOTON_COUNTING_FACTOR = 6.73
    return 1.0 / (PHOTON_COUNTING_FACTOR * counts_per_pix_per_s)


def legacy_pyedith_noise_rate(
    count_rate_per_pixel,
    *,
    n_pix,
    dark_current_e_per_pixel_s,
    read_noise_e_rms,
    read_frame_time_s,
    clock_induced_charge_e_per_pixel_frame,
):
    """Historical variance rate using separate read and occupancy CIC times.

    This is the legacy detector_noise_rate, in its original numerical
    convention, with the photon-counting time supplied by the 6.73 rule.
    It is not the shared detector's whole-frame count variance.
    """
    return detector_noise_rate(
        n_pix,
        dark_current_e_per_pixel_s,
        read_noise_e_rms,
        read_frame_time_s,
        clock_induced_charge_e_per_pixel_frame,
        photon_counting_time(count_rate_per_pixel, 1.0),
    )
