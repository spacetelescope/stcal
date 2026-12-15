import sys

import numpy as np
import pytest
from stcal.ramp_fitting.slope_fitter import ols_slope_fitter  # C extension

from stcal.multiprocessing import compute_num_cores
from stcal.ramp_fitting.ramp_fit import ramp_fit_data
from stcal.ramp_fitting.ramp_fit_class import RampData

DELIM = "=" * 70

dqflags = {
    "GOOD": 0,  # Good pixel.
    "DO_NOT_USE": 2**0,  # Bad pixel. Do not use.
    "SATURATED": 2**1,  # Pixel saturated during exposure.
    "JUMP_DET": 2**2,  # Jump detected during exposure.
    "PERSISTENCE": 2**5,  # Jump detected during exposure.
    "CHARGELOSS": 2**7,  # Charge migration (was RESERVED_4)
    "NO_GAIN_VALUE": 2**19,  # Gain cannot be measured.
    "UNRELIABLE_SLOPE": 2**24,  # Slope variance large (i.e., noisy pixel).
}

GOOD = dqflags["GOOD"]
DNU = dqflags["DO_NOT_USE"]
SAT = dqflags["SATURATED"]
JUMP = dqflags["JUMP_DET"]
PERS = dqflags["PERSISTENCE"]
CHRGL = dqflags["CHARGELOSS"]

DEFAULT_OLS = "OLS_C"


# -----------------------------------------------------------------------------
#                           Test Suite


def test_long_integration():
    nints, nrows, ncols = 1, 1, 1
    rnoise_val, gain_val = 0.1, 40.0
    nframes, gtime, ftime = 1, 3, 3
    tm = (nframes, gtime, ftime)
    num_grps1 = 301
    num_grps2 = 20

    ramp_data, rnoise_array, gain_array = create_test_2seg_obs(
        rnoise_val,
        nints,
        num_grps1,
        num_grps2,
        ncols,
        nrows,
        tm,
        rate=0,
        Poisson=True,
        grptime=gtime,
        gain=gain_val,
        bias=0,
    )

    ramp_data.data[0, 291:, 0, 0] = 320 * 3
    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise_array, gain_array, algo, wt, ncores)

    np.testing.assert_almost_equal(slopes["slope"], 0.65, 2)


def base_neg_med_rates_single_integration():
    """
    Creates single integration data for testing ensuring negative median rates.
    """
    nints, ngroups, nrows, ncols = 1, 10, 1, 1
    rnoise_val, gain_val = 10.0, 1.0
    nframes, gtime, dtime = 1, 1.0, 1

    dims = (nints, ngroups, nrows, ncols)
    var = (rnoise_val, gain_val)
    tm = (nframes, gtime, dtime)
    ramp_data, rnoise, gain = setup_inputs(dims, var, tm)

    # Set up negative ramp
    neg_ramp = np.array([k + 1 for k in range(ngroups)])
    nslope = -0.5
    neg_ramp = neg_ramp * nslope
    ramp_data.data[0, :, 0, 0] = neg_ramp

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    return slopes, cube, optional


def test_neg_med_rates_single_integration_slope():
    """
    Make sure the negative ramp has negative slope, the Poisson variance
    is zero, readnoise is non-zero  and the ERR array is a function of
    only RNOISE.
    """
    # Passes C extension
    slopes, cube, optional = base_neg_med_rates_single_integration()

    assert slopes["slope"][0, 0] < 0.0
    assert slopes["var_poisson"][0, 0] == 0.0
    assert slopes["var_rnoise"][0, 0] != 0.0
    assert np.sqrt(slopes["var_rnoise"][0, 0]) == slopes["err"][0, 0]


def test_neg_med_rates_single_integration_integ():
    """
    Make sure that for the single integration data the single integration
    is the same as the slope data.
    """
    # Passes C extension
    slopes, cube, optional = base_neg_med_rates_single_integration()

    tol = 1e-6

    for key in ["slope", "var_poisson", "var_rnoise", "err"]:
        np.testing.assert_allclose(cube[key][0, :, :], slopes[key], tol)


def test_neg_med_rates_single_integration_optional():
    """
    Make sure that for the single integration data the optional results
    is the same as the slope data.
    """
    slopes, cube, optional = base_neg_med_rates_single_integration()

    tol = 1e-6
    assert optional["slope"].shape[1] == 1  # Max segments is 1 because clean ramp
    np.testing.assert_allclose(optional["slope"][0, 0, :, :], slopes["slope"], tol)
    for key in ["var_poisson", "var_rnoise"]:
        np.testing.assert_allclose(optional[key][0, 0, :, :], slopes[key], tol)


def base_neg_med_rates_multi_integrations():
    """
    Creates multi-integration data for testing ensuring negative median rates.
    """
    nints, ngroups, nrows, ncols = 3, 10, 1, 1
    rnoise_val, gain_val = 10.0, 1.0
    nframes, gtime, dtime = 1, 1.0, 1

    dims = (nints, ngroups, nrows, ncols)
    var = (rnoise_val, gain_val)
    tm = (nframes, gtime, dtime)
    ramp_data, rnoise, gain = setup_inputs(dims, var, tm)

    # Set up negative ramp
    neg_ramp = np.array([k + 1 for k in range(ngroups)])
    nslope = -0.5
    neg_ramp = neg_ramp * nslope
    ramp_data.data[0, :, 0, 0] = neg_ramp
    for k in range(1, nints):
        n = k + 1
        ramp_data.data[k, :, 0, 0] = neg_ramp * n

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    return slopes, cube, optional, dims


def test_neg_med_rates_multi_integrations_slopes():
    """
    Test computing median rates of a ramp with multiple integrations.
    """
    # Passes C extension
    slopes, cube, optional, dims = base_neg_med_rates_multi_integrations()

    nints, ngroups, nrows, ncols = dims

    assert slopes["slope"][0, 0] < 0.0
    assert slopes["var_poisson"][0, 0] == 0.0
    assert slopes["var_rnoise"][0, 0] != 0.0
    np.testing.assert_allclose(np.sqrt(slopes["var_rnoise"][0, 0]), slopes["err"][0, 0])


def test_neg_med_rates_multi_integration_integ():
    """
    Make sure that for the multi-integration data with a negative slope
    results in zero Poisson info and the ERR array a function of only
    RNOISE.
    """
    # Passes C extension
    slopes, cube, optional, dims = base_neg_med_rates_multi_integrations()

    tol = 1e-6

    np.testing.assert_allclose(cube["var_poisson"][:, 0, 0], np.array([0.0, 0.0, 0.0]), tol)
    np.testing.assert_allclose(cube["err"], np.sqrt(cube["var_rnoise"]), tol)


def test_neg_med_rates_multi_integration_optional():
    """
    Make sure that for the multi-integration data with a negative slope with
    one segment has only one segment in the optional results product as well
    as zero Poisson variance.
    """
    slopes, cube, optional, dims = base_neg_med_rates_multi_integrations()

    tol = 1e-6
    assert optional["slope"].shape[1] == 1  # Max segments is 1 because clean ramp
    np.testing.assert_allclose(optional["var_poisson"][:, 0, 0, 0], np.zeros(3), tol)


def test_neg_med_rates_single_integration_multi_segment_optional():
    """
    Test a ramp with multiple segments to make sure the right number of
    segments are created and to make sure all Poisson segments are set to
    zero.

    Creates single integration, multi-segment data for testing ensuring
    negative median rates.
    """
    nints, ngroups, nrows, ncols = 1, 15, 2, 1
    rnoise_val, gain_val = 10.0, 1.0
    nframes, gtime, dtime = 1, 1.0, 1

    dims = (nints, ngroups, nrows, ncols)
    var = (rnoise_val, gain_val)
    tm = (nframes, gtime, dtime)
    ramp_data, rnoise, gain = setup_inputs(dims, var, tm)

    # Set up negative ramp
    neg_ramp = np.array([k + 1 for k in range(ngroups)])
    nslope = -0.5
    neg_ramp = neg_ramp * nslope
    ramp_data.data[0, :, 0, 0] = neg_ramp

    ramp_data.data[0, 5:, 1, 0] = ramp_data.data[0, 5:, 1, 0] + 50
    ramp_data.groupdq[0, 5, 1, 0] = dqflags["JUMP_DET"]
    ramp_data.data[0, 10:, 1, 0] = ramp_data.data[0, 10:, 1, 0] + 50
    ramp_data.groupdq[0, 10, 1, 0] = dqflags["JUMP_DET"]

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    neg_ramp_poisson = optional["var_poisson"][0, :, 0, 0]
    tol = 1e-6

    assert optional["var_poisson"].shape[1] == 3
    np.testing.assert_allclose(neg_ramp_poisson, np.zeros(3), tol)


def test_neg_with_avgdark():
    """
    In the case where an average dark current was provided, make sure the
    negative ramp has negative slope, the Poisson variance is the expected
    value, readnoise is non-zero  and the ERR array is bigger than the RNOISE.
    """
    nints, ngroups, nrows, ncols = 1, 10, 1, 1
    rnoise_val, gain_val = 10.0, 1.0
    nframes, gtime, dtime = 1, 1.0, 1
    dims = (nints, ngroups, nrows, ncols)
    var = (rnoise_val, gain_val)
    tm = (nframes, gtime, dtime)
    ramp_data, rnoise, gain = setup_inputs(dims, var, tm)

    # Set up negative ramp
    neg_ramp = np.array([k + 1 for k in range(ngroups)])
    nslope = -0.5
    neg_ramp = neg_ramp * nslope
    ramp_data.data[0, :, 0, 0] = neg_ramp
    ramp_data.average_dark_current[:] = 1.0

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    assert slopes["slope"][0, 0] < 0.0
    np.testing.assert_almost_equal(slopes["var_poisson"][0, 0], 0.11, 2)
    assert slopes["var_rnoise"][0, 0] != 0.0
    np.testing.assert_almost_equal(
        np.sqrt(slopes["var_poisson"][0, 0] + slopes["var_rnoise"][0, 0]), slopes["err"][0, 0], 2
    )


def test_utils_dq_compress_final():
    """
    If there is any integration that has usable data, the DO_NOT_USE flag
    should not be set in the final DQ flag, even if it is set for one or more
    integrations.

    Set up a multi-integration 3 pixel data array each ramp as the following:
    1. Both integrations having all groups saturated.
        - Since all groups are saturated in all integrations the final DQ value
          for this pixel should have the DO_NOT_USE flag set.  Ramp fitting
          will flag a pixel as DO_NOT_USE in an integration if all groups in
          that integration are saturated.
    2. Only one integration with all groups saturated.
        - Since all groups are saturated in only one integration the final DQ
          value for this pixel should not have the DO_NOT_USE flag set, even
          though it is set in one of the integrations.
    3. No group saturated in any integration.
        - This is a "normal" pixel where there is usable information in both
          integrations.  Neither integration should have the DO_NOT_SET flag
          set, nor should it be set in the final DQ.
    """
    nints, ngroups, nrows, ncols = 2, 5, 1, 3
    rnoise_val, gain_val = 10.0, 1.0
    nframes, gtime, dtime = 1, 1.0, 1

    dims = (nints, ngroups, nrows, ncols)
    var = (rnoise_val, gain_val)
    tm = (nframes, gtime, dtime)
    ramp_data, rnoise, gain = setup_inputs(dims, var, tm)

    ramp_data.groupdq[0, :, 0, 0] = np.array([dqflags["SATURATED"]] * ngroups)
    ramp_data.groupdq[1, :, 0, 0] = np.array([dqflags["SATURATED"]] * ngroups)

    ramp_data.groupdq[0, :, 0, 1] = np.array([dqflags["SATURATED"]] * ngroups)

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = False, DEFAULT_OLS, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    dq = slopes["dq"]  # Should be [[3 0 0]]
    idq = cube["dq"]  # Should be [[[3 3 0]], [[3 0 0 ]]]

    # Make sure DO_NOT_USE is set in the expected integrations.
    assert idq[0, 0, 0] & dqflags["DO_NOT_USE"]
    assert idq[1, 0, 0] & dqflags["DO_NOT_USE"]

    assert idq[0, 0, 1] & dqflags["DO_NOT_USE"]
    assert not (idq[1, 0, 1] & dqflags["DO_NOT_USE"])

    assert not (idq[0, 0, 2] & dqflags["DO_NOT_USE"])
    assert not (idq[1, 0, 2] & dqflags["DO_NOT_USE"])

    # Make sure DO_NOT_USE is set in the expected final DQ.
    assert dq[0, 0] & dqflags["DO_NOT_USE"]
    assert not (dq[0, 1] & dqflags["DO_NOT_USE"])
    assert not (dq[0, 2] & dqflags["DO_NOT_USE"])


def jp_2326_test_setup():
    """
    Sets up data for MIRI testing DO_NOT_USE flags at the beginning of ramps.
    """
    # Set up ramp data
    ramp = np.array(
        [
            120.133545,
            117.85222,
            87.38832,
            66.90588,
            51.392555,
            41.65941,
            32.15081,
            24.25277,
            15.955284,
            9.500946,
        ]
    )
    dnu = dqflags["DO_NOT_USE"]
    dq = np.array([dnu, 0, 0, 0, 0, 0, 0, 0, 0, dnu])

    nints, ngroups, nrows, ncols = 1, len(ramp), 1, 1

    data = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.float32)
    gdq = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.uint8)
    pdq = np.zeros(shape=(nrows, ncols), dtype=np.uint32)
    dark_current = np.zeros((nrows, ncols), dtype=np.float32)

    data[0, :, 0, 0] = ramp.copy()
    gdq[0, :, 0, 0] = dq.copy()

    ramp_data = RampData()
    ramp_data.set_arrays(data=data, groupdq=gdq, pixeldq=pdq, average_dark_current=dark_current)
    ramp_data.set_meta(
        name="MIRI", frame_time=2.77504, group_time=2.77504, groupgap=0, nframes=1, drop_frames1=None
    )
    ramp_data.set_dqflags(dqflags)

    # Set up gain and read noise
    gain = np.ones(shape=(nrows, ncols), dtype=np.float32) * 5.5
    rnoise = np.ones(shape=(nrows, ncols), dtype=np.float32) * 1000.0

    return ramp_data, gain, rnoise


def test_miri_ramp_dnu_at_ramp_beginning():
    """
    Tests a MIRI ramp with DO_NOT_USE in the first two groups and last group.
    This test ensures these groups are properly excluded.
    """
    ramp_data, gain, rnoise = jp_2326_test_setup()
    ramp_data.groupdq[0, 1, 0, 0] = dqflags["DO_NOT_USE"]

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes1, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    s1 = slopes1["slope"]
    tol = 1e-5
    answer = -4.1035075

    assert abs(s1[0, 0] - answer) < tol


def test_miri_ramp_dnu_and_jump_at_ramp_beginning():
    """
    Tests a MIRI ramp with DO_NOT_USE in the first and last group, with a
    JUMP_DET in the second group. This test ensures the DO_NOT_USE groups are
    properly excluded, while the JUMP_DET group is included.
    """
    ramp_data, gain, rnoise = jp_2326_test_setup()
    ramp_data.groupdq[0, 1, 0, 0] = dqflags["JUMP_DET"]

    # Run ramp fit on RampData
    save_opt, algo, wt, ncores = True, DEFAULT_OLS, "optimal", "none"
    slopes2, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    s2 = slopes2["slope"]
    tol = 1e-6
    answer = -4.9032097

    assert abs(s2[0, 0] - answer) < tol


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_2_group_cases(algo):
    """
    Tests the special cases of 2 group ramps.  Create multiple pixel ramps
    with two groups to test the various DQ cases.
    """
    base_group = [-12328.601, -4289.051]
    gain_val = 0.9699
    rnoise_val = 9.4552

    possibilities = [
        # Both groups are good
        [GOOD, GOOD],
        # Both groups are bad.  Note saturated 0th group kills group 1.
        [SAT, GOOD],
        [DNU | SAT, GOOD],
        [DNU, SAT],
        # One group is bad, while the other group is good.
        [DNU, GOOD],
        [GOOD, DNU],
        [GOOD, DNU | SAT],
    ]
    nints, ngroups, nrows, ncols = 1, 2, 1, len(possibilities)
    dims = nints, ngroups, nrows, ncols
    npix = nrows * ncols

    # Create the ramp data with a pixel for each of the possibilities above.
    # Set the data to the base data of 2 groups and set up the group DQ flags
    # are taken from the 'possibilities' list above.

    # Resize gain and read noise arrays.
    rnoise = np.ones((1, npix), dtype=np.float32) * rnoise_val
    gain = np.ones((1, npix), dtype=np.float32) * gain_val
    pixeldq = np.zeros((1, npix), dtype=np.uint32)
    dark_current = np.zeros((nrows, ncols), dtype=np.float32)

    data = np.zeros(dims, dtype=np.float32)  # Science data
    for k in range(npix):
        data[0, :, 0, k] = np.array(base_group)

    groupdq = np.zeros(dims, dtype=np.uint8)  # Group DQ
    for k in range(npix):
        groupdq[0, :, 0, k] = np.array(possibilities[k])

    # Setup the RampData class to run ramp fitting on.
    ramp_data = RampData()

    ramp_data.set_arrays(data, groupdq, pixeldq, average_dark_current=dark_current)

    ramp_data.set_meta(
        name="NIRSPEC", frame_time=14.58889, group_time=14.58889, groupgap=0, nframes=1, drop_frames1=None
    )

    ramp_data.set_dqflags(dqflags)

    # Run ramp fit on RampData
    save_opt, wt, ncores = True, "optimal", "none"
    slopes, cube, optional = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, wt, ncores)

    # Check the outputs

    # The LIKELY algorithm fits group differences, so ramps with fewer than
    # two good groups have no data, are NaN, and are flagged DO_NOT_USE.
    # OLS instead estimates a slope from a single good group.  This means
    # that OLS_C and likelihood fitting require separate checks.
    tol = 1.0e-6
    if algo == DEFAULT_OLS:
        check = np.array([[551.0735, np.nan, np.nan, np.nan, -293.9943, -845.0678, -845.0677]])
    else:  # LIKELY
        check = np.array([[551.0735, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(slopes["slope"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[GOOD, DNU | SAT, DNU | SAT, DNU | SAT, GOOD, GOOD, SAT]])
    else:  # LIKELY
        check = np.array([[GOOD, DNU | SAT, DNU | SAT, DNU | SAT, DNU, DNU, DNU | SAT]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[38.945766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    else:  # LIKELY
        check = np.array([[38.945766, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.420046, 0.0, 0.0, 0.0, 0.420046, 0.420046, 0.420046]])
    else:  # LIKELY
        check = np.array([[0.420046, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[6.274218, 0.0, 0.0, 0.0, 0.6481096, 0.6481096, 0.6481096]])
    else:  # LIKELY
        check = np.array([[6.274218, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(slopes["err"], check, tol)


def run_one_group_ramp_suppression(nints, suppress, algo=DEFAULT_OLS):
    """
    Forms the base of the one group suppression tests.  Create three ramps
    using three pixels with two integrations.  In the first integration:
        The first ramp has no good groups.
        The second ramp has one good groups.
        The third ramp has all good groups.

    In the second integration all pixels have all good groups.
    """
    # Define the data.
    ngroups, nrows, ncols = 5, 1, 3
    dims = (nints, ngroups, nrows, ncols)
    rnoise, gain = 10, 1
    nframes, frame_time, groupgap = 1, 1.0, 0
    var = rnoise, gain
    group_time = (nframes + groupgap) * frame_time
    tm = nframes, group_time, frame_time

    # Using the above create the classes and arrays.
    ramp_data, rnoise2d, gain2d = setup_inputs(dims, var, tm)

    arr = np.array([k + 1 for k in range(ngroups)], dtype=float)

    sat = ramp_data.flags_saturated
    sat_dq = np.array([sat] * ngroups, dtype=ramp_data.groupdq.dtype)
    zdq = np.array([0] * ngroups, dtype=ramp_data.groupdq.dtype)

    ramp_data.data[0, :, 0, 0] = arr
    ramp_data.data[0, :, 0, 1] = arr
    ramp_data.data[0, :, 0, 2] = arr

    ramp_data.groupdq[0, :, 0, 0] = sat_dq  # All groups sat
    ramp_data.groupdq[0, :, 0, 1] = sat_dq  # 0th good, all others sat
    ramp_data.groupdq[0, 0, 0, 1] = 0
    ramp_data.groupdq[0, :, 0, 2] = zdq  # All groups good

    if nints > 1:
        ramp_data.data[1, :, 0, 0] = arr
        ramp_data.data[1, :, 0, 1] = arr
        ramp_data.data[1, :, 0, 2] = arr

        # All good ramps
        ramp_data.groupdq[1, :, 0, 0] = zdq
        ramp_data.groupdq[1, :, 0, 1] = zdq
        ramp_data.groupdq[1, :, 0, 2] = zdq

    ramp_data.suppress_one_group_ramps = suppress

    save_opt, ncores = False, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp_data, save_opt, rnoise2d, gain2d, algo, "optimal", ncores)

    return slopes, cube, dims


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_one_group_ramp_suppressed_one_integration(algo):
    """
    Tests one group ramp fitting where suppression turned on.
    """
    slopes, cube, dims = run_one_group_ramp_suppression(1, True, algo=algo)
    nints, ngroups, nrows, ncols = dims
    tol = 1e-5

    # Check slopes information

    check = np.array([[np.nan, np.nan, 1.0000001]])
    np.testing.assert_allclose(slopes["slope"], check, tol)

    check = np.array([[DNU | SAT, DNU | SAT, GOOD]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.0, 0.0, 0.25]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 0.259842]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.0, 0.0, 4.999999]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 5.000079]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.0, 0.0, 2.2912877]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 2.293452]])
    np.testing.assert_allclose(slopes["err"], check, tol)

    # Check slopes information

    check = np.array([[[np.nan, np.nan, 1.0000001]]])
    np.testing.assert_allclose(cube["slope"], check, tol)

    check = np.array([[[DNU | SAT, DNU | SAT, GOOD]]])
    np.testing.assert_equal(cube["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 0.0, 0.25]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 0.259842]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 0.0, 4.999999]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 5.000079]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 0.0, 2.291288]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 2.293452]]])
    np.testing.assert_allclose(cube["err"], check, tol)


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_one_group_ramp_not_suppressed_one_integration(algo):
    """
    Tests one group ramp fitting where suppression turned off.
    """
    slopes, cube, dims = run_one_group_ramp_suppression(1, False, algo=algo)
    nints, ngroups, nrows, ncols = dims
    tol = 1e-5

    # Check slopes information

    if algo == DEFAULT_OLS:
        check = np.array([[np.nan, 1.0, 1.0000001]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 1]])
    np.testing.assert_allclose(slopes["slope"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[DNU | SAT, SAT, GOOD]])
    else:  # LIKELY
        check = np.array([[DNU | SAT, DNU | SAT, GOOD]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.0, 1.0, 0.25]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 0.259842]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.0, 100.0, 5.0000005]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 5.000079]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.0, 10.049875, 2.291288]])
    else:  # LIKELY
        check = np.array([[np.nan, np.nan, 2.293452]])
    np.testing.assert_allclose(slopes["err"], check, tol)

    # Check slopes information

    if algo == DEFAULT_OLS:
        check = np.array([[[np.nan, 1.0, 1.0000001]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 1]]])
    np.testing.assert_allclose(cube["slope"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[DNU | SAT, SAT, GOOD]]])
    else:  # LIKELY
        check = np.array([[[DNU | SAT, DNU | SAT, GOOD]]])
    np.testing.assert_equal(cube["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 1, 0.25]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 0.259842]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 100.0, 5.0000005]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 5.000079]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 10.049875, 2.291288]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 2.293452]]])
    np.testing.assert_allclose(cube["err"], check, tol)


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_one_group_ramp_suppressed_two_integrations(algo):
    """
    Test one good group ramp and two integrations with
    suppression suppression turned on.
    """
    slopes, cube, dims = run_one_group_ramp_suppression(2, True, algo=algo)
    nints, ngroups, nrows, ncols = dims
    tol = 1e-5

    # Check slopes information

    check = np.array([[1.0000001, 1.0000001, 1.0000001]])
    np.testing.assert_allclose(slopes["slope"], check, tol)

    check = np.array([[SAT, SAT, GOOD]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.125, 0.125, 0.125]])
    else:  # LIKELY
        check = np.array([[0.259842, 0.259842, 0.129921]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[4.999998, 4.999998, 2.4999995]])
    else:  # LIKELY
        check = np.array([[5.000079, 5.000079, 2.500039]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[2.263846, 2.263846, 1.620185]])
    else:  # LIKELY
        check = np.array([[2.293452, 2.293452, 1.621715]])
    np.testing.assert_allclose(slopes["err"], check, tol)

    # Check slopes information

    check = np.array([[[np.nan, np.nan, 1.0000001]], [[1.0000001, 1.0000001, 1.0000001]]])
    np.testing.assert_allclose(cube["slope"], check, tol)

    check = np.array([[[DNU | SAT, DNU | SAT, GOOD]], [[GOOD, GOOD, GOOD]]])
    np.testing.assert_equal(cube["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 0.0, 0.25]], [[0.125, 0.125, 0.25]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 0.259842]], [[0.259842, 0.259842, 0.259842]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 0.0, 4.999999]], [[4.999999, 4.999999, 4.999999]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 5.000079]], [[5.000079, 5.000079, 5.000079]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 0.0, 2.291288]], [[2.2638464, 2.2638464, 2.291288]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 2.293452]], [[2.293452, 2.293452, 2.293452]]])
    np.testing.assert_allclose(cube["err"], check, tol)


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_one_group_ramp_not_suppressed_two_integrations(algo):
    """
    Test one good group ramp and two integrations with
    suppression suppression turned off.
    """
    slopes, cube, dims = run_one_group_ramp_suppression(2, False, algo=algo)
    nints, ngroups, nrows, ncols = dims
    tol = 1e-5

    # Check slopes information

    check = np.array([[1.0000001, 1.0000001, 1.0000001]])
    np.testing.assert_allclose(slopes["slope"], check, tol)

    check = np.array([[SAT, SAT, GOOD]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.125, 0.2, 0.125]])
    else:  # LIKELY
        check = np.array([[0.259842, 0.259842, 0.129921]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[5.0, 4.7619047, 2.5000002]])
    else:  # LIKELY
        check = np.array([[5.000079, 5.000079, 2.500039]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[2.2638464, 2.2275333, 1.6201853]])
    else:  # LIKELY
        check = np.array([[2.293452, 2.293452, 1.621715]])
    np.testing.assert_allclose(slopes["err"], check, tol)

    # Check slopes information

    if algo == DEFAULT_OLS:
        check = np.array([[[np.nan, 1.0, 1.0000001]], [[1.0000001, 1.0000001, 1.0000001]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 1]], [[1, 1, 1]]])
    np.testing.assert_allclose(cube["slope"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[DNU | SAT, SAT, GOOD]], [[GOOD, GOOD, GOOD]]])
    else:  # LIKELY
        check = np.array([[[DNU | SAT, DNU | SAT, GOOD]], [[GOOD, GOOD, GOOD]]])
    np.testing.assert_equal(cube["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 1.0, 0.25]], [[0.125, 0.25, 0.25]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 0.259842]], [[0.259842, 0.259842, 0.259842]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 100.0, 5.0000005]], [[5.0000005, 5.0000005, 5.0000005]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 5.000079]], [[5.000079, 5.000079, 5.000079]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.0, 10.049875, 2.291288]], [[2.2638464, 2.291288, 2.291288]]])
    else:  # LIKELY
        check = np.array([[[np.nan, np.nan, 2.293452]], [[2.293452, 2.293452, 2.293452]]])
    np.testing.assert_allclose(cube["err"], check, tol)


def create_zero_frame_data():
    """
    A two integration three pixel image.

    The first integration:
    1. Good first group with the remainder of the ramp being saturated.
    2. Saturated ramp.
    3. Saturated ramp with ZEROFRAME data used for the first group.

    The second integration has all good groups with half the data values.
    """
    # Create meta data.
    frame_time, nframes, groupgap = 10.736, 4, 1
    group_time = (nframes + groupgap) * frame_time
    nints, ngroups, nrows, ncols = 2, 5, 1, 3
    rnval, gval = 10.0, 5.0

    # Create arrays for RampData.
    data = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.float32)
    pixdq = np.zeros(shape=(nrows, ncols), dtype=np.uint32)
    gdq = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.uint8)
    zframe = np.ones(shape=(nints, nrows, ncols), dtype=np.float32)
    dark_current = np.zeros((nrows, ncols), dtype=np.float32)

    # Create base ramps for each pixel in each integration.
    base_slope = 2000.0
    base_arr = [8000.0 + k * base_slope for k in range(ngroups)]
    base_ramp = np.array(base_arr, dtype=np.float32)

    data[0, :, 0, 0] = base_ramp
    data[0, :, 0, 1] = base_ramp
    data[0, :, 0, 2] = base_ramp
    data[1, :, :, :] = data[0, :, :, :] / 2.0

    # ZEROFRAME data.
    fdn = (data[0, 1, 0, 0] - data[0, 0, 0, 0]) / (nframes + groupgap)
    dummy = data[0, 0, 0, 2] - (fdn * 2.5)
    zframe[0, 0, :] *= dummy
    zframe[0, 0, 1] = 0.0  # ZEROFRAME is saturated too.
    fdn = (data[1, 1, 0, 0] - data[1, 0, 0, 0]) / (nframes + groupgap)
    dummy = data[1, 0, 0, 2] - (fdn * 2.5)
    zframe[1, 0, :] *= dummy

    # Set up group DQ array.
    gdq[0, :, :, :] = dqflags["SATURATED"]
    gdq[0, 0, 0, 0] = dqflags["GOOD"]

    # Create RampData for testing.
    ramp_data = RampData()
    ramp_data.set_arrays(
        data=data,
        groupdq=gdq,
        pixeldq=pixdq,
        average_dark_current=dark_current,
        zeroframe=zframe,
    )
    ramp_data.set_meta(
        name="NIRCam",
        frame_time=frame_time,
        group_time=group_time,
        groupgap=groupgap,
        nframes=nframes,
        drop_frames1=None,
    )
    ramp_data.set_dqflags(dqflags)
    ramp_data.suppress_one_group_ramps = False

    # Create variance arrays
    gain = np.ones((nrows, ncols), np.float32) * gval
    rnoise = np.ones((nrows, ncols), np.float32) * rnval

    return ramp_data, gain, rnoise


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_zeroframe(algo):
    """
    A two integration three pixel image.

    The first integration:

    1. Good first group with the remainder of the ramp being saturated.
    2. Saturated ramp.
    3. Saturated ramp with ZEROFRAME data used for the first group.

    The second integration has all good groups with half the data values.
    """
    ramp_data, gain, rnoise = create_zero_frame_data()

    save_opt, ncores = False, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1.0e-5

    # Check slopes information

    if algo == DEFAULT_OLS:
        check = np.array([[22.07871, 18.628912, 18.945446]])
    else:  # LIKELY
        check = np.array([[22.101093, 18.628912, 18.628912]])
    np.testing.assert_allclose(slopes["slope"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[SAT, SAT, SAT]])
    else:  # LIKELY
        check = np.array([[SAT | JUMP, SAT | JUMP, SAT | JUMP]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.13110262, 0.00867591, 0.29745975]])
    else:  # LIKELY
        check = np.array([[0.022977, 0.021125, 0.021125]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.00042844, 0.0004338, 0.00043358]])
    else:  # LIKELY
        check = np.array([[0.001787, 0.001021, 0.001021]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.36267212, 0.09544477, 0.54579604]])
    else:  # LIKELY
        check = np.array([[0.157366, 0.148817, 0.148817]])
    np.testing.assert_allclose(slopes["err"], check, tol, tol)

    # Check slopes information

    # The third pixel in integration zero has good data
    # because the zeroframe has good data, so the ramp
    # is not fully saturated.
    if algo == DEFAULT_OLS:
        check = np.array([[[298.0626, np.nan, 652.01196]], [[18.62891, 18.62891, 18.62891]]])
    else:  # LIKELY
        check = np.array([[[62.09636, np.nan, np.nan]], [[18.628912, 18.628912, 18.628912]]])
    np.testing.assert_allclose(cube["slope"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[SAT, DNU | SAT, SAT]], [[GOOD, GOOD, GOOD]]])
    else:  # LIKELY
        check = np.array([[[SAT, DNU | SAT, DNU | SAT]], [[JUMP, JUMP, JUMP]]])
    np.testing.assert_equal(cube["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[[1.1799237, 0.0, 6.246655]], [[0.14749046, 0.00867591, 0.31233275]]])
    else:  # LIKELY
        check = np.array([[[0.449862, np.nan, np.nan]], [[0.021125, 0.021125, 0.021125]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.03470363, 0.0, 0.8675909]], [[0.0004338, 0.0004338, 0.0004338]]])
    else:  # LIKELY
        check = np.array([[[0.144598, np.nan, np.nan]], [[0.001021, 0.001021, 0.001021]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[1.1021013, 0.0, 2.6672542]], [[0.38460922, 0.09544477, 0.55925536]]])
    else:  # LIKELY
        check = np.array([[[0.771013, np.nan, np.nan]], [[0.148817, 0.148817, 0.148817]]])
    np.testing.assert_allclose(cube["err"], check, tol, tol)


def create_only_good_0th_group_data():
    """
    Create three ramps to the the good 0th group.

    1. An all good ramp.
    2. A saturated ramp starting at group 2 with the first two groups good.
    3. A saturated ramp starting at group 1 with only group 0 good.
    """
    # Create meta data.
    frame_time, nframes, groupgap = 10.736, 2, 3
    group_time = (nframes + groupgap) * frame_time
    nints, ngroups, nrows, ncols = 1, 5, 1, 3
    rnval, gval = 10.0, 5.0

    # Create arrays for RampData.
    data = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.float32)
    pixdq = np.zeros(shape=(nrows, ncols), dtype=np.uint32)
    gdq = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.uint8)
    dark_current = np.zeros((nrows, ncols), dtype=np.float32)

    # Create base ramps for each pixel in each integration.
    base_slope = 2000.0
    base_arr = [8000.0 + k * base_slope for k in range(ngroups)]
    base_ramp = np.array(base_arr, dtype=np.float32)

    data[0, :, 0, 0] = base_ramp
    data[0, :, 0, 1] = base_ramp
    data[0, :, 0, 2] = base_ramp

    # Set up group DQ array.
    gdq[0, :, 0, 0] = np.array([GOOD] * ngroups)

    gdq[0, :, 0, 1] = np.array([SAT] * ngroups)
    gdq[0, 0, 0, 1] = GOOD
    gdq[0, 1, 0, 1] = GOOD

    gdq[0, :, 0, 2] = np.array([SAT] * ngroups)
    gdq[0, 0, 0, 2] = GOOD

    # Create RampData for testing.
    ramp_data = RampData()
    ramp_data.set_arrays(data=data, groupdq=gdq, pixeldq=pixdq, average_dark_current=dark_current)
    ramp_data.set_meta(
        name="NIRCam",
        frame_time=frame_time,
        group_time=group_time,
        groupgap=groupgap,
        nframes=nframes,
        drop_frames1=None,
    )
    ramp_data.set_dqflags(dqflags)

    ramp_data.suppress_one_group_ramps = False

    # Create variance arrays
    gain = np.ones((nrows, ncols), np.float32) * gval
    rnoise = np.ones((nrows, ncols), np.float32) * rnval

    return ramp_data, gain, rnoise


def create_zeroframe_nframes_data(nframes):
    """
    A one integration, two pixel image with ten groups.

    The first pixel is saturated in every group, so its slope comes from the
    ZEROFRAME.  The second pixel is a normal ramp, so the fit does not exit early.
    """
    frame_time = 2.5
    data = np.zeros((1, 10, 1, 2), dtype=np.float32)
    data[0, :, 0, 1] = np.arange(10) * 100.0
    gdq = np.zeros(data.shape, dtype=np.uint8)
    gdq[0, :, 0, 0] = SAT
    pixdq = np.zeros((1, 2), dtype=np.uint32)
    dark_current = np.zeros((1, 2), dtype=np.float32)
    zframe = np.full((1, 1, 2), 12.5, dtype=np.float32)

    ramp_data = RampData()
    ramp_data.set_arrays(
        data=data, groupdq=gdq, pixeldq=pixdq, average_dark_current=dark_current, zeroframe=zframe
    )
    ramp_data.set_meta(
        name="NIRCAM",
        frame_time=frame_time,
        group_time=frame_time * nframes,
        groupgap=0,
        nframes=nframes,
        drop_frames1=None,
    )
    ramp_data.set_dqflags(dqflags)
    ramp_data.suppress_one_group_ramps = False

    gain = np.full((1, 2), 2.0, dtype=np.float32)
    rnoise = np.full((1, 2), 10.0, dtype=np.float32)
    return ramp_data, gain, rnoise


def test_zeroframe_non_native_byte_order():
    """OLS_C must interpret a non-native ZEROFRAME without changing the input buffer."""
    ramp_data, gain, rnoise = create_zeroframe_nframes_data(nframes=2)
    zero = ramp_data.zeroframe.astype(ramp_data.zeroframe.dtype.newbyteorder("S"))
    zero.flags.writeable = False
    ramp_data.zeroframe = zero

    slopes, cube, _ = ramp_fit_data(ramp_data, False, rnoise, gain, DEFAULT_OLS, "optimal", "none")

    # The saturated pixel uses 12.5 DN / 2.5 s. The other ramp gains 100 DN per 5 s.
    np.testing.assert_allclose(slopes["slope"], [[5.0, 20.0]])
    np.testing.assert_allclose(cube["slope"], [[[5.0, 20.0]]])
    np.testing.assert_array_equal(zero, 12.5)


@pytest.mark.parametrize("nframes", [1, 2, 4, 8])
def test_zeroframe_var_rnoise_independent_of_nframes(nframes):
    """
    Call ramp_fit_data with OLS_C on a pixel saturated in every group, so its slope comes
    from the ZEROFRAME, for several values of nframes.  The pixel's var_rnoise is 16
    (the nframes=1 value) for all of them, since the ZEROFRAME is a single frame.
    Used to be divided by nframes.
    """
    ramp_data, gain, rnoise = create_zeroframe_nframes_data(nframes)

    slopes, _, _ = ramp_fit_data(ramp_data, False, rnoise, gain, DEFAULT_OLS, "optimal", "none")

    np.testing.assert_allclose(slopes["var_rnoise"][0, 0], 16.0, rtol=1.0e-5)


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_only_good_0th_group(algo):
    """
    Tests three ramps to the the good 0th group.

    1. An all good ramp.
    2. A saturated ramp starting at group 2 with the first two groups good.
    3. A saturated ramp starting at group 1 with only group 0 good.
    """
    # Dimensions are (1, 5, 1, 3)
    ramp_data, gain, rnoise = create_only_good_0th_group_data()

    save_opt, ncores = False, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp_data, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1.0e-5

    # Check slopes information

    # The slopes for the first two ramps should be the same, including
    # for the rateints directory.  The last ramp will be different
    # because a different time is used as the denominator for the slope.
    # Because the number of groups used in the first two ramps are different
    # the variances are expected to be different, even though the slopes
    # should be the same.
    if algo == DEFAULT_OLS:
        check = np.array([[37.257824, 37.257824, 496.77103]])
    else:  # LIKELY
        check = np.array([[37.257824, 37.257824, np.nan]])
    np.testing.assert_allclose(slopes["slope"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[GOOD, SAT, SAT]])
    else:  # LIKELY
        check = np.array([[GOOD, SAT, DNU | SAT]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.03470363, 0.13881457, 6.169534]])
    else:  # LIKELY
        check = np.array([[0.033848, 0.124933, np.nan]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.00086759, 0.01735182, 0.19279794]])
    else:  # LIKELY
        check = np.array([[0.001072, 0.017352, np.nan]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.18860336, 0.39517894, 2.5223665]])
    else:  # LIKELY
        check = np.array([[0.186867, 0.377207, np.nan]])
    np.testing.assert_allclose(slopes["err"], check, tol, tol)

    # Cube checks ignored because the data has only one integration.


def test_all_sat():
    """
    Test all ramps in all integrations saturated.
    """
    nints, ngroups, nrows, ncols = 2, 5, 1, 3
    rnval, gval = 10.0, 5.0
    frame_time, nframes, groupgap = 10.736, 4, 1

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)
    ramp.groupdq[:, 0, :, :] = ramp.flags_saturated

    algo, save_opt, ncores = DEFAULT_OLS, False, "none"

    with pytest.raises(ValueError, match=r".* completely saturated .*"):
        slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)


def test_all_nan():
    """Test ramps that yield all NaN for slopes."""
    nints, ngroups, nrows, ncols = 1, 10, 2, 5
    rnval, gval = 7.1426696, 0.0
    frame_time, nframes, groupgap = 1.06904, 1, 0

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)
    ramp.instrument_name = "NIRCAM"

    # fmt: off
    ramp.data[0, :, 0, 0] = np.array( [-13.56, -9.09, -5.16, -13.39,  0.49, -14.44, -6.20, -18.72, -8.43,  1.01,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 0, 1] = np.array( [-12.11, -11.31, -11.26, -2.62, -7.44, -3.77, -16.42, -10.91, -20.39, -15.67,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 0, 2] = np.array( [-14.65, -9.01, -7.87, -7.23, -15.77, -7.66, -16.00, -3.09, -3.10, -11.76,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 0, 3] = np.array( [-7.71, -20.23, -7.36, -9.60, -16.16, -17.90, -14.51, -16.92, -16.95, -17.47,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 0, 4] = np.array( [-22.29, -27.68, -20.51, -9.87, -11.66, -6.00, -12.32, -3.51, -17.82, -14.11,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 1, 0] = np.array( [-11.05, -7.62, -15.60, -5.75, -22.49, -5.76, -9.92, -11.16, -18.90, -11.14,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 1, 1] = np.array( [-16.65, -7.55, -7.15, -9.12, -11.35, -14.40, -15.58, -8.51, -12.08, -11.87,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 1, 2] = np.array( [-2.79, -14.96, -17.99, -10.92, -17.10, -16.19, -9.86, -0.16, -11.68, -18.23,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 1, 3] = np.array( [-8.23, -2.87, -11.58, -8.86, -19.00, -16.81, -10.73, -10.49, -15.92, -8.84,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)

    ramp.data[0, :, 1, 4] = np.array( [-10.16, -8.08, -15.79, -18.36, -13.35, -6.12, -13.87,  1.71, -7.39, -9.07,] , dtype=np.float32)
    np.array( [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] , dtype=np.uint8)
    # fmt: on

    algo, save_opt, ncores = DEFAULT_OLS, False, "none"

    with pytest.raises(ValueError, match=r".* computed as NaN.*"):
        slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)


def test_dq_multi_int_dnu():
    """
    Tests to make sure that integration DQ flags get set when all groups
    in an integration are set to DO_NOT_USE.
    """
    nints, ngroups, nrows, ncols = 2, 5, 1, 1
    rnval, gval = 10.0, 5.0
    frame_time, nframes, groupgap = 10.736, 4, 1

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)
    base_arr = [(k + 1) * 100 for k in range(ngroups)]
    dq_arr = [ramp.flags_do_not_use] * ngroups

    ramp.data[0, :, 0, 0] = np.array(base_arr)
    ramp.data[1, :, 0, 0] = np.array(base_arr)
    ramp.groupdq[0, :, 0, 0] = np.array(dq_arr)

    algo, save_opt, ncores = DEFAULT_OLS, False, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1.0e-5

    # Check slopes information

    check = np.array([[1.8628913]])
    np.testing.assert_allclose(slopes["slope"], check, tol, tol)

    check = np.array([[0]])
    np.testing.assert_allclose(slopes["dq"], check, tol, tol)

    check = np.array([[0.00086759]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol, tol)

    check = np.array([[0.0004338]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol, tol)

    check = np.array([[0.03607474]])
    np.testing.assert_allclose(slopes["err"], check, tol, tol)

    # Check slopes information
    # cdata, cdq, cvp, cvr, cerr = cube

    check = np.array([[[np.nan]], [[1.8628913]]])
    np.testing.assert_allclose(cube["slope"], check, tol, tol)

    check = np.array([[[dqflags["DO_NOT_USE"]]], [[0]]])
    np.testing.assert_allclose(cube["dq"], check, tol, tol)

    check = np.array([[[0.0]], [[0.00086759]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol, tol)

    check = np.array([[[0.0]], [[4.3379547e-04]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol, tol)

    check = np.array([[[0.0]], [[0.03607474]]])
    np.testing.assert_allclose(cube["err"], check, tol, tol)


def test_multi_more_cores_than_rows():
    """
    This tests a (1, 10, 1, 2) dimensional dataset with multi-
    processing using "all" to force all available processors to
    be selected.  The data is divided by row.  Since there is
    only one row, the number of processors actually used should
    only be one.  Otherwise, there would be a crash as an empty
    slice of the data would be sent through ramp fitting.
    """
    nints, ngroups, nrows, ncols = 2, 10, 1, 2
    rnval, gval = 10.0, 5.0
    frame_time, nframes, groupgap = 10.736, 5, 0

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    requested_slices = "8"
    max_available_cores = 10
    requested_slices = compute_num_cores(requested_slices, nrows, max_available_cores)
    assert requested_slices == 1

    # NOTE: The following is useful only on computers with more than
    #       one available processor.  Running this test on one
    #       processor does NOT test the safety features of multi-
    #       processing preventing the number of processors used
    #       being no more than the number of processors requested.
    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)
    bramp = np.array(
        [
            150.4896,
            299.7697,
            449.0971,
            600.6752,
            749.6968,
            900.9771,
            1050.1395,
            1199.9658,
            1349.9163,
            1499.8358,
        ]
    )
    factor = 1.05
    for integ in range(nints):
        for row in range(nrows):
            for col in range(ncols):
                ramp.data[integ, :, row, col] = bramp
                bramp = bramp * factor

    algo, save_opt, ncores = DEFAULT_OLS, False, "all"
    ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)
    # This part of the test is simply to make sure ramp fitting
    # doesn't crash.  No asserts are necessary here.


def get_new_saturation():
    """
    Three columns (pixels) with two integrations each.

    1. One integ good, one partially saturated.
    2. One integ partially saturated, one fully saturated.
    2. Both integrations fully saturated.
    """
    nints, ngroups, nrows, ncols = 2, 20, 1, 3
    rnval, gval = 10.0, 5.0
    frame_time, nframes, groupgap = 10.736, 4, 1

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)

    bramp = [
        149.3061,
        299.0544,
        449.9949,
        599.7617,
        749.7327,
        900.117,
        1049.314,
        1200.6003,
        1350.0906,
        1500.7772,
        1649.3098,
        1799.8952,
        1949.1304,
        2100.1875,
        2249.85,
        2399.1154,
        2550.537,
        2699.915,
        2850.0734,
        2999.7891,
    ]

    # Set up ramp data.
    for integ in range(nints):
        for col in range(ncols):
            ramp.data[integ, :, 0, col] = np.array(bramp)

    #                    Set up DQ's.
    # Set up col 0
    # One integ no sat, one with jump and saturated
    dq = [
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
    ]
    ramp.groupdq[0, :, 0, 0] = np.array(dq)
    dq = [
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        JUMP,
        JUMP,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        SAT,
        SAT,
        SAT,
        SAT,
        SAT,
    ]
    ramp.groupdq[1, :, 0, 0] = np.array(dq)

    # Set up col 1
    # One integ with jump and saturated, one fully saturated
    dq = [
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        JUMP,
        JUMP,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        GOOD,
        SAT,
        SAT,
        SAT,
        SAT,
        SAT,
    ]
    ramp.groupdq[0, :, 0, 1] = np.array(dq)
    dq = [SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT, SAT]
    ramp.groupdq[1, :, 0, 1] = np.array(dq)

    # Set up col 2
    # One integ fully saturated
    ramp.groupdq[0, :, 0, 2] = np.array(dq)
    ramp.groupdq[1, :, 0, 2] = np.array(dq)

    return ramp, gain, rnoise


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_new_saturation(algo):
    """
    Test the updated saturation flag setting implemented
    in JP-2988.  Integration level saturation is now only
    set if all groups in the integration are saturated.
    The saturation flag is set for the pixel only if all
    integrations are saturated.  If the pixel is flagged
    as saturated, then it must also be marked as do not
    use.
    """
    ramp, gain, rnoise = get_new_saturation()

    save_opt, ncores = False, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1.0e-5

    # Check slopes information

    if algo == DEFAULT_OLS:
        check = np.array([[2.794969, 2.795479, np.nan]])
    else:  # LIKELY
        check = np.array([[2.794573, 2.793989, np.nan]])
    np.testing.assert_allclose(slopes["slope"], check, tol, tol)

    check = np.array([[JUMP | SAT, JUMP | SAT, DNU | SAT]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[0.00033543, 0.00043342, 0.0]])
    else:  # LIKELY
        check = np.array([[0.000343, 0.000919, np.nan]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[5.9019785e-06, 6.1970772e-05, 0.0000000e00]])
    else:  # LIKELY
        check = np.array([[2.159041e-05, 1.161445e-04, np.nan]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[0.01847528, 0.02225729, 0.0]])
    else:  # LIKELY
        check = np.array([[0.019085, 0.032173, np.nan]])
    np.testing.assert_allclose(slopes["err"], check, tol, tol)

    # Check slopes information
    # cdata, cdq, cvp, cvr, cerr = cube

    if algo == DEFAULT_OLS:
        check = np.array([[[2.7949154, 2.795479, np.nan]], [[2.795479, np.nan, np.nan]]])
    else:  # LIKELY
        check = np.array([[[2.794889, 2.793989, np.nan]], [[2.793989, np.nan, np.nan]]])
    np.testing.assert_allclose(cube["slope"], check, tol, tol)

    check = np.array([[[GOOD, JUMP | SAT, DNU | SAT]], [[JUMP | SAT, DNU | SAT, DNU | SAT]]])
    np.testing.assert_allclose(cube["dq"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.00054729, 0.00043342, 0.0]], [[0.00086654, 0.0, 0.0]]])
    else:  # LIKELY
        check = np.array([[[0.000545, 0.000919, np.nan]], [[0.000919, np.nan, np.nan]]])
    np.testing.assert_allclose(cube["var_poisson"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[6.5232398e-06, 6.1970772e-05, 0.0]], [[6.1970772e-05, 0.0, 0.0]]])
    else:  # LIKELY
        check = np.array([[[1.717069e-05, 1.161445e-04, np.nan]], [[1.161445e-04, np.nan, np.nan]]])
    np.testing.assert_allclose(cube["var_rnoise"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[[0.02353317, 0.02258242, 0.0]], [[0.03073696, 0.0, 0.0]]])
    else:  # LIKELY
        check = np.array([[[0.023707, 0.032173, np.nan]], [[0.032173, np.nan, np.nan]]])
    np.testing.assert_allclose(cube["err"], check, tol, tol)


@pytest.mark.parametrize("algo", [DEFAULT_OLS, "LIKELY"])
def test_invalid_integrations(algo):
    """
    Tests a multi-integration data set with bad data in multiple integrations
    to ensure these integrations to do not contribute to the final slope
    calculation for the image.

    The data and group DQ flags were taken from data used for JP-3004.  The
    suppress_one_group is defaulted to True.  With this data and flag set
    there are only two good integrations.
    """
    # Ken: The C code runs different than the python code. The variances are
    #      computed differently and have been accounted for.
    nints, ngroups, nrows, ncols = 8, 5, 1, 1
    rnval, gval = 6.097407, 5.5
    frame_time, nframes, groupgap = 2.77504, 1, 0

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)
    int_data = [
        [17343.719, 32944.32, 48382.062, 63066.062, 58844.7],
        [19139.965, 34863.45, 50415.816, 52806.453, 59525.01],
        [19020.926, 34759.785, 50351.984, 52774.695, 59533.586],
        [19060.592, 34772.496, 50247.75, 52781.04, 59509.086],
        [19011.01, 34768.832, 50247.547, 52829.46, 59557.85],
        [18939.426, 34680.39, 50175.406, 52685.527, 59486.184],
        [19009.908, 34748.207, 50274.14, 52723.406, 59523.812],
        [19072.715, 34844.24, 50421.906, 52781.83, 59527.06],
    ]
    int_dq = [
        [DNU, GOOD, JUMP, GOOD, DNU | SAT],
        [DNU, GOOD, JUMP, SAT, DNU | SAT],
        [DNU, GOOD, JUMP, SAT, DNU | SAT],
        [DNU, GOOD, GOOD, SAT, DNU | SAT],
        [DNU, GOOD, JUMP, SAT, DNU | SAT],
        [DNU, GOOD, JUMP, SAT, DNU | SAT],
        [DNU, GOOD, JUMP, SAT, DNU | SAT],
        [DNU, GOOD, JUMP, SAT, DNU | SAT],
    ]

    for integ in range(nints):
        ramp.data[integ, :, 0, 0] = np.array(int_data[integ], dtype=np.float32)
        ramp.groupdq[integ, :, 0, 0] = np.array(int_dq[integ], dtype=np.uint8)

    ramp.suppress_one_group_ramps = True

    save_opt, ncores = False, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1.0e-5

    # Check slopes information

    if algo == DEFAULT_OLS:
        check = np.array([[5434.022]])
    else:  # LIKELY
        check = np.array([[5576.588]])
    np.testing.assert_allclose(slopes["slope"], check, tol, tol)

    check = np.array([[JUMP | SAT]])
    np.testing.assert_equal(slopes["dq"], check)

    if algo == DEFAULT_OLS:
        check = np.array([[44.503918]])
    else:  # LIKELY
        check = np.array([[365.37314]])
    np.testing.assert_allclose(slopes["var_poisson"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[2.4139147]])
    else:  # LIKELY
        check = np.array([[4.827829]])
    np.testing.assert_allclose(slopes["var_rnoise"], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([[6.8496594]])
    else:  # LIKELY
        check = np.array([[19.240606]])
    np.testing.assert_allclose(slopes["err"], check, tol, tol)

    # Check slopes information
    # cdata, cdq, cvp, cvr, cerr = cube

    if algo == DEFAULT_OLS:
        check = np.array(
            [5291.4556, np.nan, np.nan, 5576.588, np.nan, np.nan, np.nan, np.nan], dtype=np.float32
        )
    else:  # LIKELY
        check = np.array([np.nan, np.nan, np.nan, 5576.588, np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
    np.testing.assert_allclose(cube["slope"][:, 0, 0], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array(
            [JUMP, JUMP | DNU, JUMP | DNU, GOOD, JUMP | DNU, JUMP | DNU, JUMP | DNU, JUMP | DNU],
            dtype=np.uint8,
        )
    else:  # LIKELY
        check = np.array(
            [JUMP | DNU, JUMP | DNU, JUMP | DNU, GOOD, JUMP | DNU, JUMP | DNU, JUMP | DNU, JUMP | DNU],
            dtype=np.uint8,
        )
    check |= SAT
    np.testing.assert_equal(cube["dq"][:, 0, 0], check)

    if algo == DEFAULT_OLS:
        check = np.array([89.007835, 0.0, 0.0, 89.007835, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:  # LIKELY
        check = np.array([np.nan, np.nan, np.nan, 365.37314, np.nan, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(cube["var_poisson"][:, 0, 0], check, tol, tol)

    if algo == DEFAULT_OLS:
        check = np.array([4.8278294, 0.0, 0.0, 4.8278294, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:  # LIKELY
        check = np.array([np.nan, np.nan, np.nan, 4.827829, np.nan, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(cube["var_rnoise"][:, 0, 0], check, tol, tol)

    # Ken: This needs to be verified for the two group ramp special case.
    if algo == DEFAULT_OLS:
        check = np.array([9.686893, 0.0, 0.0, 9.686893, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    else:  # LIKELY
        check = np.array([np.nan, np.nan, np.nan, 19.240606, np.nan, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(cube["err"][:, 0, 0], check, tol, tol)


def test_one_group():
    """
    Test ngroups = 1
    """
    nints, ngroups, nrows, ncols = 1, 1, 1, 1
    rnval, gval = 10.0, 5.0
    frame_time, nframes, groupgap = 10.736, 4, 1

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)

    ramp.data[0, 0, 0, 0] = 105.31459

    save_opt, ncores, algo = False, "none", DEFAULT_OLS
    slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1e-5

    # JP-3121: 1.9618962 was the value from python, which may not be correct
    chk_data = 3.923792

    chk_dq = 0
    chk_var_p = 0.02923839
    chk_var_r = 0.03470363
    chk_var_e = 0.2528676

    assert abs(slopes["slope"][0, 0] - chk_data) < tol
    assert slopes["dq"][0, 0] == chk_dq
    assert abs(slopes["var_poisson"][0, 0] - chk_var_p) < tol
    assert abs(slopes["var_rnoise"][0, 0] - chk_var_r) < tol
    assert abs(slopes["err"][0, 0] - chk_var_e) < tol

    # cdata, cdq, cvp, cvr, cerr = cube
    assert abs(slopes["slope"][0, 0] - cube["slope"][0, 0, 0]) < tol
    assert slopes["dq"][0, 0] == cube["dq"][0, 0, 0]
    assert abs(slopes["var_poisson"][0, 0] - cube["var_poisson"][0, 0, 0]) < tol
    assert abs(slopes["var_rnoise"][0, 0] - cube["var_rnoise"][0, 0, 0]) < tol
    assert abs(slopes["err"][0, 0] - cube["err"][0, 0, 0]) < tol


def test_refcounter():
    """
    Get reference of objects before and after C-extension to ensure
    they are the same.
    """
    nints, ngroups, nrows, ncols = 1, 1, 1, 1
    rnval, gval = 10.0, 5.0
    frame_time, nframes, groupgap = 10.736, 4, 1

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)

    ramp.data[0, 0, 0, 0] = 105.31459

    b_data = sys.getrefcount(ramp.data)
    b_dq = sys.getrefcount(ramp.groupdq)
    b_pdq = sys.getrefcount(ramp.pixeldq)
    b_dc = sys.getrefcount(ramp.average_dark_current)

    wt, opt = "optimal", False
    ols_slope_fitter(ramp, gain, rnoise, wt, opt)

    a_data = sys.getrefcount(ramp.data)
    a_dq = sys.getrefcount(ramp.groupdq)
    a_pdq = sys.getrefcount(ramp.pixeldq)
    a_dc = sys.getrefcount(ramp.average_dark_current)

    # Verify reference counts are not affected by the C-extension, indicating
    # memory will be properly managed.
    assert b_data == a_data
    assert b_dq == a_dq
    assert b_pdq == a_pdq
    assert b_dc == a_dc


@pytest.mark.parametrize("i", range(10))
def test_cext_chargeloss(i):
    """
    Testing the recomputation of read noise due to CHARGELOSS.  Wherever
    the CHARGELOSS flag is set, ramp fitting is run using the CHARGELOSS
    flag as a segmenter.  Once ramp fitting is run, the CHARGELOSS and the
    DO_NOT_USE flags are removed and each integration is re-segmented.  With
    the resegmentation, the readnoise is recalculated.

    There are four pixels:

    0. A clean ramp.
    1. A jump at group 3 (zero based) and CHARGELOSS starting at group 7.
    2. A jump at group 3 (zero based) and SATURATED starting at group 7.
    3. A jump at group 3 (zero based).

    The slope should be the same for all pixels.  Variances differ.
    """
    nints, ngroups, nrows, ncols = 1, 10, 1000, 4000
    rnval, gval = 0.7071, 1.0
    frame_time, nframes, groupgap = 10.6, 1, 0

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap
    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)

    base = 15.0
    arr = [(k + 1) * base for k in range(ngroups)]

    # Populate ramps with a variety of flags
    # (0, 0)
    ramp.data[0, :, 0, 0] = np.array(arr)
    # (0, 1)
    ramp.data[0, :, 0, 1] = np.array(arr)
    ramp.groupdq[0, 7:, 0, 1] = DNU + CHRGL
    ramp.groupdq[0, 3, 0, 1] = JUMP
    # (0, 2)
    ramp.data[0, :, 0, 2] = np.array(arr)
    ramp.groupdq[0, 7:, 0, 2] = SAT
    ramp.groupdq[0, 3, 0, 2] = JUMP
    # (0, 3)
    ramp.data[0, :, 0, 3] = np.array(arr)
    ramp.groupdq[0, 3, 0, 3] = JUMP

    ramp.orig_gdq = ramp.groupdq.copy()
    ramp.flags_chargeloss = dqflags["CHARGELOSS"]

    save_opt, ncores, algo = False, "none", "OLS_C"
    slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)

    # Compare slopes
    assert slopes["slope"][0, 1] == slopes["slope"][0, 0]
    assert slopes["slope"][0, 1] == slopes["slope"][0, 2]
    assert slopes["slope"][0, 1] == slopes["slope"][0, 3]

    # Compare Poisson variances
    assert slopes["var_poisson"][0, 1] != slopes["var_poisson"][0, 0]
    assert slopes["var_poisson"][0, 1] == slopes["var_poisson"][0, 2]
    assert slopes["var_poisson"][0, 1] != slopes["var_poisson"][0, 3]

    # Compare total variances
    assert slopes["err"][0, 1] != slopes["err"][0, 0]
    assert slopes["err"][0, 1] == slopes["err"][0, 2]
    assert slopes["err"][0, 1] != slopes["err"][0, 3]

    # Readnoise comparisons
    assert slopes["var_rnoise"][0, 1] != slopes["var_rnoise"][0, 0]
    assert slopes["var_rnoise"][0, 1] != slopes["var_rnoise"][0, 2]
    assert slopes["var_rnoise"][0, 1] == slopes["var_rnoise"][0, 3]


def test_crmag():
    """
    A basic test with two ramps, one with jumps and one without, then
    test to make sure the ramp with jumps has non-zero entries in the
    'crmag' array in the optional results product, while the ramp with
    no jumps is all zeros.
    """
    nints, ngroups, nrows, ncols = 1, 10, 1, 2
    rnval, gval = 0.7071, 1.0
    frame_time, nframes, groupgap = 10.6, 1, 0

    dims = nints, ngroups, nrows, ncols
    var = rnval, gval
    tm = frame_time, nframes, groupgap

    ramp, gain, rnoise = create_blank_ramp_data(dims, var, tm)

    # Define data
    base = 13.67
    arr = np.array([(k + 1) * base for k in range(ngroups)])
    ramp.data[0, :, 0, 0] = arr
    ramp.data[0, :, 0, 1] = arr * 1.34

    # Add jumps
    ramp.data[0, 3:, 0, 0] += 165.855
    ramp.data[0, 7:, 0, 0] += 430.543
    ramp.groupdq[0, 3, 0, 0] = JUMP
    ramp.groupdq[0, 7, 0, 0] = JUMP

    algo = DEFAULT_OLS
    save_opt, ncores = True, "none"
    slopes, cube, ols_opt = ramp_fit_data(ramp, save_opt, rnoise, gain, algo, "optimal", ncores)

    tol = 1.0e-4
    check = np.array([179.52501, 444.213], dtype=np.float32)
    np.testing.assert_allclose(ols_opt["crmag"][0, :, 0, 0], check, tol)

    check = np.array([0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(ols_opt["crmag"][0, :, 0, 1], check, tol)


# -----------------------------------------------------------------------------
#                           Set up functions


def create_blank_ramp_data(dims, var, tm):
    """
    Create empty RampData classes, as well as gain and read noise arrays,
    based on dimensional, variance, and timing input.
    """
    nints, ngroups, nrows, ncols = dims
    rnval, gval = var
    frame_time, nframes, groupgap = tm
    group_time = (nframes + groupgap) * frame_time

    data = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.float32)
    pixdq = np.zeros(shape=(nrows, ncols), dtype=np.uint32)
    gdq = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.uint8)
    dark_current = np.zeros(shape=(nrows, ncols), dtype=np.float32)

    ramp_data = RampData()
    ramp_data.set_arrays(data=data, groupdq=gdq, pixeldq=pixdq, average_dark_current=dark_current)
    ramp_data.set_meta(
        name="NIRSpec",
        frame_time=frame_time,
        group_time=group_time,
        groupgap=groupgap,
        nframes=nframes,
        drop_frames1=None,
    )
    ramp_data.set_dqflags(dqflags)

    gain = np.ones(shape=(nrows, ncols), dtype=np.float32) * gval
    rnoise = np.ones(shape=(nrows, ncols), dtype=np.float32) * rnval

    return ramp_data, gain, rnoise


def setup_inputs(dims, var, tm):
    """
    Given dimensions, variances, and timing data, this creates test data to
    be used for unit tests.
    """
    nints, ngroups, nrows, ncols = dims
    rnoise, gain = var
    nframes, gtime, dtime = tm

    data = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.float32)
    pixdq = np.zeros(shape=(nrows, ncols), dtype=np.uint32)
    gdq = np.zeros(shape=(nints, ngroups, nrows, ncols), dtype=np.uint8)
    dark_current = np.zeros(shape=(nrows, ncols), dtype=np.float32)

    base_array = np.array([k + 1 for k in range(ngroups)])
    base, inc = 1.5, 1.5
    for row in range(nrows):
        for col in range(ncols):
            data[0, :, row, col] = base_array * base
            base = base + inc

    for c_int in range(1, nints):
        data[c_int, :, :, :] = data[0, :, :, :].copy()

    ramp_data = RampData()
    ramp_data.set_arrays(data=data, groupdq=gdq, pixeldq=pixdq, average_dark_current=dark_current)
    ramp_data.set_meta(
        name="MIRI", frame_time=dtime, group_time=gtime, groupgap=0, nframes=nframes, drop_frames1=None
    )
    ramp_data.set_dqflags(dqflags)

    gain = np.ones(shape=(nrows, ncols), dtype=np.float32) * gain
    rnoise = np.full((nrows, ncols), rnoise, dtype=np.float32)

    return ramp_data, rnoise, gain


def create_test_2seg_obs(
    readnoise,
    num_ints,
    num_grps1,
    num_grps2,
    ncols,
    nrows,
    tm,
    rate=0,
    Poisson=True,
    grptime=2.77,
    gain=4.0,
    bias=3000,
    sat_group=0,
    sat_value=100000.0,
):
    # Set up data
    nframes, gtime, dtime = tm
    rng = np.random.default_rng()

    dims = (num_ints, num_grps1 + num_grps2, ncols, nrows)
    outcube1a = np.zeros(shape=dims, dtype=np.float32)

    scale = readnoise / np.sqrt(2)
    dims = (num_ints, num_grps1 + num_grps2 + 1, ncols, ncols)
    outcube1 = np.random.normal(loc=0.0, scale=scale, size=dims)

    size = (num_ints, num_grps1 + num_grps2, ncols, nrows)
    if rate > 0:
        rng = rng.poisson(lam=gain * rate * grptime, size=size)
        pvalues = grptime * rate + (rng - gain * rate * grptime) / gain
        for intg in range(num_ints):
            outcube1a[intg, 0, :, :] = outcube1[intg, 0, :, :]
            for grp in range(1, num_grps1 + num_grps2):
                outcube1a[intg, grp, :, :] = outcube1[intg, grp, :, :] + np.sum(
                    pvalues[intg, 0:grp, :, :], axis=0
                )
        outcube1f = outcube1a
    else:
        outcube1f = outcube1
    outdata = outcube1f + bias
    outdata = outdata.astype(np.float32)

    # Set up group DQ array
    outgdq = np.zeros_like(outdata, dtype=np.uint8)
    outgdq[:, 0, :, :] = DNU
    outgdq[:, -1, :, :] = DNU
    if num_grps2 > 0:
        outgdq[:, num_grps1, :, :] = JUMP
    if sat_group > 0:
        outgdq[:, sat_group:, :, :] = SAT
        outdata[:, sat_group:, :, :] = sat_value

    # Set up pixel DQ array
    pixdq = np.zeros(shape=(ncols, nrows), dtype=np.uint32)

    # Set up RampData class
    ramp_data = RampData()
    dark_current = np.zeros((nrows, ncols), dtype=np.float32)
    ramp_data.set_arrays(data=outdata, groupdq=outgdq, pixeldq=pixdq, average_dark_current=dark_current)
    ramp_data.set_meta(
        name="MIRI", frame_time=dtime, group_time=gtime, groupgap=0, nframes=nframes, drop_frames1=None
    )
    ramp_data.set_dqflags(dqflags)

    # Set up variance arrays
    dims = (nrows, ncols)
    readnoise_array = np.ones(shape=dims, dtype=np.float32) * readnoise
    gain_array = np.ones(shape=dims, dtype=np.float32) * gain

    return ramp_data, readnoise_array, gain_array


###############################################################################
# The functions below are only used for DEBUGGING tests and developing tests. #
###############################################################################


def dbg_print(string):
    """
    Print string with line number and filename.
    """
    import inspect
    import os

    cf = inspect.currentframe()
    line_number = cf.f_back.f_lineno
    finfo = inspect.getframeinfo(cf.f_back)
    fname = os.path.basename(finfo.filename)
    print(f"[{fname}:{line_number}] {string}")  # noqa: T201


def print_real_check(real, check, label=None):
    import inspect

    cf = inspect.currentframe()
    line_number = cf.f_back.f_lineno
    print("=" * 80)  # noqa: T201
    print(f"----> Line = {line_number} <----")  # noqa: T201
    if label:
        base_print(label, real)
    else:
        base_print("real", real)
    print("=" * 80)  # noqa: T201
    base_print("check", check)
    print("=" * 80)  # noqa: T201


def print_arr_str(arr):
    return np.array2string(arr, max_line_width=np.nan, separator=", ")


def base_print(label, arr):
    arr_str = np.array2string(arr, max_line_width=np.nan, separator=", ")
    print(label)  # noqa: T201
    print(arr_str)  # noqa: T201


def print_slope_data(slopes):
    base_print("Slope Data:", slopes["slope"])


def print_slope_dq(slopes):
    base_print("Data Quality:", slopes["dq"])


def print_slope_poisson(slopes):
    base_print("Poisson:", slopes["var_poisson"])


def print_slope_readnoise(slopes):
    base_print("Readnoise:", slopes["var_rnoise"])


def print_slope_err(slopes):
    base_print("Err:", slopes["err"])


def print_slopes(slopes):
    print(DELIM)  # noqa: T201
    print("**** SLOPES")  # noqa: T201
    print(DELIM)  # noqa: T201
    print_slope_data(slopes)

    print(DELIM)  # noqa: T201
    print_slope_dq(slopes)

    print(DELIM)  # noqa: T201
    print_slope_poisson(slopes)

    print(DELIM)  # noqa: T201
    print_slope_readnoise(slopes)

    print(DELIM)  # noqa: T201
    print_slope_err(slopes)

    print(DELIM)  # noqa: T201


def print_integ_data(integ_info):
    base_print("Integration data:", integ_info["slope"])


def print_integ_dq(integ_info):
    base_print("Integration DQ:", integ_info["dq"])


def print_integ_poisson(integ_info):
    base_print("Integration Poisson:", integ_info["var_poisson"])


def print_integ_rnoise(integ_info):
    base_print("Integration read noise:", integ_info["var_rnoise"])


def print_integ_err(integ_info):
    base_print("Integration err:", integ_info["err"])


def print_integ(integ_info):
    print(DELIM)  # noqa: T201
    print("**** INTEGRATIONS")  # noqa: T201
    print(DELIM)  # noqa: T201
    print_integ_data(integ_info)

    print(DELIM)  # noqa: T201
    print_integ_dq(integ_info)

    print(DELIM)  # noqa: T201
    print_integ_poisson(integ_info)

    print(DELIM)  # noqa: T201
    print_integ_rnoise(integ_info)

    print(DELIM)  # noqa: T201
    print_integ_err(integ_info)

    print(DELIM)  # noqa: T201


def print_optional_data(optional, key):
    print(f"Optional results {key}:")  # noqa: T201
    print(f"Dimensions: {optional[key].shape}")  # noqa: T201
    print(optional[key])  # noqa: T201


def print_optional(optional):
    print(DELIM)  # noqa: T201
    print("**** OPTIONAL RESULTS")  # noqa: T201
    print(DELIM)  # noqa: T201
    print_optional(optional, "slope")

    print(DELIM)  # noqa: T201
    print_optional(optional, "var_poisson")

    print(DELIM)  # noqa: T201
    print_optional(optional, "var_rnoise")

    print(DELIM)  # noqa: T201


def print_all_info(slopes, cube, optional):
    print(" ")  # noqa: T201
    print_slopes(slopes)
    print_integ(cube)
    print_optional(optional)
