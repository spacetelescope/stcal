import math
import warnings

import numpy as np
import pytest
from drizzle.utils import calc_pixmap

from stcal.alignment.util import compute_s_region_imaging, wcs_from_sregions
from stcal.resample import Resample
from stcal.resample.utils import (
    _resample_range,
    build_driz_weight,
)

from .helpers import (
    JWST_DQ_FLAG_DEF,
    make_gwcs,
    make_input_model,
    make_output_model,
)


class _CustomResample(Resample):
    def add_model_hook(self, model, pixmap, pixel_scale_ratio, iscale, weight_map, xmin, xmax, ymin, ymax):
        data = model["data"]
        wcs = model["wcs"]
        iscale_ref = self._get_intensity_scale(model)

        pixmap_ref = calc_pixmap(
            wcs,
            self.output_model["wcs"],
            data.shape,
        )

        weight_ref = build_driz_weight(
            model, weight_type=self.weight_type, good_bits=self.good_bits, flag_name_map=self.dq_flag_name_map
        )

        xyrange = _resample_range(data.shape, wcs.bounding_box)

        assert np.allclose(pixmap_ref, pixmap)
        assert np.allclose(weight_ref, weight_map)
        assert np.allclose(xyrange, (xmin, xmax, ymin, ymax))
        assert abs(iscale - iscale_ref) < 1.0e-6

        raise RuntimeError("raised by subclass' add_model_hook")


@pytest.mark.parametrize("weight_type", ["ivm", "exptime", "ivm-sky"])
def test_resample_mostly_defaults(weight_type):
    crval = (150.0, 2.0)
    crpix = (500.0, 500.0)
    shape = (1000, 1000)
    pscale = 0.06 / 3600

    w = make_gwcs(crpix=(600, 600), crval=crval, pscale=pscale, shape=(1200, 1200))
    output_wcs = {
        "wcs": w,
        "pixel_scale": pscale * 3600,
    }

    nmodels = 4

    resample = Resample(n_input_models=nmodels, output_wcs=output_wcs, weight_type=weight_type)
    resample.dq_flag_name_map = JWST_DQ_FLAG_DEF

    influx = 0.0
    ttime = 0.0

    for k in range(nmodels):
        exptime = k + 1
        im = make_input_model(
            shape=shape,
            crpix=tuple(i - 6 * k for i in crpix),
            crval=crval,
            pscale=pscale,
            group_id=k + 1,
            exptime=exptime,
        )
        data_val = k + 0.5
        im["data"][:, :] = data_val

        influx += data_val * (exptime if weight_type == "exptime" else 1)
        ttime += exptime

        resample.add_model(im)

    resample.finalize()

    # test cannot add another model after finalize():
    with pytest.raises(RuntimeError):
        resample.add_model(im)

    odata = resample.output_model["data"]
    oweight = resample.output_model["wht"]

    assert resample.output_model["pointings"] == nmodels
    assert resample.output_model["exposure_time"] == ttime
    assert resample.output_model["level"] == None
    assert resample.output_model["subtracted"] is False

    # next assert assumes constant IVM
    assert np.allclose(
        np.sum(odata * oweight, dtype=float),
        influx * np.prod(shape),
        atol=0,
        rtol=1e-6,
    )

    assert np.nansum(resample.output_model["var_flat"]) > 0.0
    assert np.nansum(resample.output_model["var_poisson"]) > 0.0
    assert np.nansum(resample.output_model["var_rnoise"]) > 0.0


@pytest.mark.parametrize("compute_err", ["from_var", "driz_err"])
def test_resample_compute_error_mode(compute_err):
    crval = (150.0, 2.0)
    crpix = (500.0, 500.0)
    shape = (1000, 1000)
    out_shape = (1200, 1200)
    pscale = 0.06 / 3600

    nmodels = 4

    output_model = make_output_model(
        crpix=(600, 600),
        crval=crval,
        pscale=pscale,
        shape=out_shape,
    )
    output_model["wht"] = np.zeros(out_shape, dtype=np.float32)

    resample = Resample(
        n_input_models=nmodels,
        output_wcs=output_model,
        weight_type="ivm",
        compute_err=compute_err,
    )
    resample.dq_flag_name_map = JWST_DQ_FLAG_DEF

    influx = 0.0
    ttime = 0.0

    for k in range(nmodels):
        exptime = k + 1
        im = make_input_model(
            shape=shape,
            crpix=tuple(i - 6 * k for i in crpix),
            crval=crval,
            pscale=pscale,
            group_id=k + 1,
            exptime=exptime,
        )
        data_val = k + 0.5
        im["data"][:, :] = data_val

        ttime += exptime
        influx += data_val

        resample.add_model(im)

    resample.finalize()

    odata = resample.output_model["data"]
    oweight = resample.output_model["wht"]

    assert resample.output_model["pointings"] == nmodels
    assert resample.output_model["exposure_time"] == ttime

    # next assert assumes constant IVM
    assert np.allclose(
        np.sum(odata * oweight, dtype=float),
        influx * np.prod(shape),
        atol=0,
        rtol=1e-6,
    )

    assert np.nansum(resample.output_model["var_flat"]) > 0.0
    assert np.nansum(resample.output_model["var_poisson"]) > 0.0
    assert np.nansum(resample.output_model["var_rnoise"]) > 0.0


@pytest.mark.parametrize("compute_err", [("from_var"), ("driz_err")])
def test_resample_error_scaling(compute_err):
    crval = (150.0, 2.0)
    crpix = (500.0, 500.0)
    shape = (1000, 1000)
    out_shape = (500, 500)
    weight_type = "exptime"
    pscale_in = 0.1 / 3600  # Input pixel scale 0.1 arcsec
    pscale_out = 0.2 / 3600  # Output pixel scale 0.2 arcsec
    sb_in = 1.0  # Input surface brightness
    sb_err_in = 0.1  # Input surface brightness error

    output_model = make_output_model(
        crpix=(250, 250),
        crval=crval,
        pscale=pscale_out,
        shape=out_shape,
    )

    resample = Resample(
        n_input_models=1,
        output_wcs=output_model,
        weight_type=weight_type,
        compute_err=compute_err,
    )
    resample.dq_flag_name_map = JWST_DQ_FLAG_DEF

    im = make_input_model(
        shape=shape, crpix=tuple(i - 6 for i in crpix), crval=crval, pscale=pscale_in, group_id=1
    )
    im["data"][:, :] = sb_in
    im["err"][:, :] = sb_err_in
    im["var_poisson"][:, :] = sb_err_in**2
    im["var_rnoise"][:, :] = 0
    im["var_flat"][:, :] = 0
    resample.add_model(im)

    resample.finalize()

    odata = resample.output_model["data"]
    oerr = resample.output_model["err"]

    # Surface brightness should be unchanged with new pixel scale
    assert np.allclose(np.nanmedian(odata), sb_in, atol=0, rtol=1e-6)
    # Surface brightness error should have scaled with pixel area
    assert np.allclose(np.nanmedian(oerr), sb_err_in * (pscale_in / pscale_out), atol=0, rtol=1e-6)


def test_resample_add_model_hook():
    crval = (150.0, 2.0)
    crpix = (500.0, 500.0)
    shape = (1000, 1000)
    pscale = 0.06 / 3600

    w = make_gwcs(crpix=(600, 600), crval=crval, pscale=pscale, shape=(1200, 1200))
    output_wcs = {
        "wcs": w,
        "pixel_scale": pscale * 3600,
    }

    nmodels = 1

    resample = _CustomResample(n_input_models=nmodels, output_wcs=output_wcs, weight_type="exptime")
    resample.dq_flag_name_map = JWST_DQ_FLAG_DEF

    im = make_input_model(shape=shape, crpix=crpix, crval=crval, pscale=pscale, group_id=1, exptime=10.0)

    with pytest.raises(RuntimeError, match="raised by subclass' add_model_hook"):
        resample.add_model(im)


@pytest.mark.parametrize("kernel", ["square", "turbo", "point"])
@pytest.mark.parametrize("pscale_ratio", [0.55, 1.0, 1.2])
@pytest.mark.parametrize("weight_type", ["exptime", "ivm", "ivm-sky"])
@pytest.mark.parametrize("propagate_dq_pars", [(True, None), (True, 0xBAAAAAAD), (False, None)])
def test_resample_photometry(nrcb5_many_fluxes, pscale_ratio, kernel, weight_type, propagate_dq_pars):
    """test surface-brightness photometry"""
    model = nrcb5_many_fluxes
    propagate_dq, fillval_dq = propagate_dq_pars

    wcs = model["wcs"]
    wcsinfo = model["wcsinfo"]
    stars = model["stars"]

    output_wcs = wcs_from_sregions(
        [compute_s_region_imaging(wcs)],
        wcs,
        wcsinfo,
        pscale_ratio=pscale_ratio,
    )

    good_bits = sum([2**i for i in range(3, 16)])

    weight = build_driz_weight(
        model,
        weight_type=weight_type,
        good_bits=good_bits,
        flag_name_map=JWST_DQ_FLAG_DEF,
    )

    resample = Resample(
        n_input_models=1,
        output_wcs={"wcs": output_wcs},
        weight_type=weight_type,
        good_bits=good_bits,
        enable_var=False,
        compute_err=False,
        fillval="NAN",
        fillval_dq=fillval_dq,
        kernel=kernel,
        propagate_dq=propagate_dq,
    )

    resample.dq_flag_name_map = JWST_DQ_FLAG_DEF
    resample.add_model(model)
    resample.finalize()

    # for efficiency, instead of doing this patch-by-patch,
    # multiply resampled data by resampled image weight
    out_wht = resample.output_model["wht"]
    out_wdata = resample.output_model["data"] * out_wht
    out_dq = resample.output_model["dq"]

    # test dq propagation
    if propagate_dq:
        assert out_dq is not None
        assert np.any(out_dq)

        mask = out_wht == 0.0
        assert np.any(mask)
        if fillval_dq is None:
            assert np.all(out_dq[mask] == 0)
        else:
            assert np.all((out_dq[mask] & fillval_dq) == fillval_dq)

        out_dq[mask] = 0
        assert np.bitwise_or.reduce(out_dq, axis=(0, 1)) == good_bits

    in_wdata = model["data"] * weight

    pixmap = calc_pixmap(
        wcs,
        output_wcs,
        model["data"].shape,
    )

    dim3 = (slice(None, None, None),)

    for _, _, sl in stars:
        wfin = in_wdata[sl].sum()
        xyout = pixmap[sl + dim3]
        xmin = math.floor(xyout[:, :, 0].min() - 0.5)
        xmax = math.ceil(xyout[:, :, 0].max() + 1.5)
        ymin = math.floor(xyout[:, :, 1].min() - 0.5)
        ymax = math.ceil(xyout[:, :, 1].max() + 1.5)
        wfout = np.nansum(out_wdata[ymin:ymax, xmin:xmax])

        assert np.allclose(wfin, wfout, rtol=1.0e-6, atol=0.0)


def test_resample_ivm_weight_overflow():
    crval = (150.0, 2.0)
    crpix = (500.0, 500.0)
    shape = (1000, 1000)
    out_shape = (500, 500)
    pscale_in = 0.1 / 3600  # Input pixel scale 0.1 arcsec
    pscale_out = 0.2 / 3600  # Output pixel scale 0.2 arcsec

    # Input flux density and error scaled to MJy
    # This is a typical level for NIRSpec point sources, which will trigger
    # floating point overflow if variances are not carefully handled.
    sb_in = 1e-13
    sb_err_in = 1e-14

    output_model = make_output_model(
        crpix=(250, 250),
        crval=crval,
        pscale=pscale_out,
        shape=out_shape,
    )

    weight_type = "ivm"
    compute_err = "from_var"
    resample = Resample(
        n_input_models=1,
        output_wcs=output_model,
        weight_type=weight_type,
        compute_err=compute_err,
    )

    im = make_input_model(
        shape=shape, crpix=tuple(i - 6 for i in crpix), crval=crval, pscale=pscale_in, group_id=1
    )
    im["data"][:, :] = sb_in
    im["err"][:, :] = sb_err_in
    im["var_poisson"][:, :] = 0
    im["var_rnoise"][:, :] = sb_err_in**2
    im["var_flat"][:, :] = 0
    resample.add_model(im)

    # No overflow warnings issued
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        resample.finalize()

    odata = np.nanmedian(resample.output_model["data"])
    oerr = np.nanmedian(resample.output_model["err"])
    ovar = np.nanmedian(resample.output_model["var_rnoise"])

    # Surface brightness should be unchanged with new pixel scale
    assert np.allclose(odata, sb_in, atol=0, rtol=1e-6)

    # Surface brightness error and variance should have scaled with pixel area.
    # They are not all zero.
    assert np.allclose(oerr, sb_err_in * (pscale_in / pscale_out), atol=0, rtol=1e-6)
    assert not np.allclose(oerr, 0, atol=0, rtol=1e-6)
    assert np.allclose(ovar, (sb_err_in * pscale_in / pscale_out) ** 2, atol=0, rtol=1e-6)
    assert not np.allclose(ovar, 0, atol=0, rtol=1e-6)


def input_image_with_variances(nmodels=2):
    crval = (150.0, 2.0)
    crpix = (500.0, 500.0)
    shape = (1000, 1000)
    pscale = 0.06 / 3600

    w = make_gwcs(crpix=(600, 600), crval=crval, pscale=pscale, shape=(1200, 1200))
    output_wcs = {
        "wcs": w,
        "pixel_scale": pscale * 3600,
    }

    images = []
    for k in range(nmodels):
        im = make_input_model(
            shape=shape,
            crpix=crpix,
            crval=crval,
            pscale=pscale,
            group_id=k + 1,
        )
        im["data"][:] = 1.0

        # all variances have different values
        im["var_rnoise"][:] = 1.0
        im["var_poisson"][:] = 2.0
        im["var_flat"][:] = 3.0
        im["var_sky"][:] = 4.0

        images.append(im)
    return images, output_wcs


@pytest.mark.parametrize("variances", [("var_rnoise",), ("var_rnoise", "var_poisson")])
def test_resample_optional_var_subset(variances):
    nmodels = 2
    images, output_wcs = input_image_with_variances(nmodels)
    resample = Resample(
        n_input_models=nmodels,
        output_wcs=output_wcs,
        variance_array_names=variances,
        compute_err="from_var",
    )
    for im in images:
        # rnoise and poisson present, flat var is None
        im["var_flat"] = None
        resample.add_model(im)
    resample.finalize()

    # data present
    assert np.nansum(resample.output_model["data"]) > 0.0
    # expected variances present
    sumvar = 0
    for var in variances:
        assert np.nansum(resample.output_model[var]) > 0.0
        sumvar += resample.output_model[var]

    # error is computed from expected variances only
    assert np.allclose(resample.output_model["err"], np.sqrt(sumvar), equal_nan=True)

    # optional variances not propagated to output model
    assert "var_flat" not in resample.output_model
    assert "var_sky" not in resample.output_model
    if "var_poisson" not in variances:
        assert "var_poisson" not in resample.output_model


def test_resample_bad_varname():
    nmodels = 1
    images, output_wcs = input_image_with_variances(nmodels)
    resample = Resample(
        n_input_models=nmodels,
        output_wcs=output_wcs,
        variance_array_names=["var_bad"],
        compute_err="from_var",
    )
    with pytest.raises(KeyError, match="Attempt to access non-existent key 'var_bad'"):
        resample.add_model(images[0])


def test_resample_unexpected_varname():
    nmodels = 2
    images, output_wcs = input_image_with_variances(nmodels)
    resample = Resample(
        n_input_models=nmodels,
        output_wcs=output_wcs,
        variance_array_names=["var_sky"],
        compute_err="from_var",
        weight_type="exptime",  # since var_rnoise is not propagated
    )
    for im in images:
        resample.add_model(im)
    resample.finalize()

    # data, var_sky present
    assert np.nansum(resample.output_model["data"]) > 0.0
    assert np.nansum(resample.output_model["var_sky"]) > 0.0

    # error is computed from var_sky only
    assert np.allclose(
        resample.output_model["err"], np.sqrt(resample.output_model["var_sky"]), equal_nan=True
    )

    # optional variances not propagated to output model
    assert "var_flat" not in resample.output_model
    assert "var_poisson" not in resample.output_model
    assert "var_rnoise" not in resample.output_model


def test_resample_error_from_missing_var():
    nmodels = 1
    images, output_wcs = input_image_with_variances(nmodels)

    class ResampleErrFromPoisson(Resample):
        variance_array_names = ["var_rnoise", "var_poisson", "var_sky"]
        error_from_variances = ["var_poisson"]

    with pytest.raises(ValueError, match=r"'error_from_variances' requires \['var_poisson'\]"):
        ResampleErrFromPoisson(
            n_input_models=nmodels,
            output_wcs=output_wcs,
            variance_array_names=["var_rnoise", "var_sky"],
            compute_err="from_var",
        )


def test_resample_empty_varname_err_from_var():
    nmodels = 1
    images, output_wcs = input_image_with_variances(nmodels)
    with pytest.raises(ValueError, match="variance_array_names must not be empty"):
        Resample(
            n_input_models=nmodels,
            output_wcs=output_wcs,
            variance_array_names=[],
            compute_err="from_var",
            weight_type="exptime",
        )


def test_resample_empty_varname_err_from_driz():
    nmodels = 1
    images, output_wcs = input_image_with_variances(nmodels)
    resample = Resample(
        n_input_models=nmodels,
        output_wcs=output_wcs,
        variance_array_names=[],
        compute_err="driz_err",
        weight_type="exptime",
    )
    resample.add_model(images[0])
    resample.finalize()
    assert np.nansum(resample.output_model["data"]) > 0.0
    assert np.nansum(resample.output_model["err"]) > 0.0


@pytest.mark.parametrize("bad_model", [None, [], "model", object()])
def test_validate_input_model_non_dict(wcs_gwcs, bad_model):
    resamp = Resample(
        {"wcs": wcs_gwcs, "pixel_scale": 0.06},
        enable_ctx=False,
        enable_var=False,
    )
    with pytest.raises(TypeError, match="Input model must be a dictionary"):
        resamp.validate_input_model(bad_model)


@pytest.mark.parametrize(
    ("weight_type", "drop_keys", "missing_key"),
    [
        # ivm-sky requires var_sky, not var_rnoise
        ("ivm-sky", ("var_sky",), "var_sky"),
        ("ivm-sky", ("var_rnoise",), None),
        # ivm requires var_rnoise, not var_sky
        ("ivm", ("var_rnoise",), "var_rnoise"),
        ("ivm", ("var_sky",), None),
        # exptime requires neither
        ("exptime", ("var_rnoise", "var_sky"), None),
    ],
)
def test_validate_input_model_weight_type_no_var(
    wcs_gwcs, nrcb5_many_fluxes, weight_type, drop_keys, missing_key
):
    resamp = Resample(
        {"wcs": wcs_gwcs, "pixel_scale": 0.06},
        weight_type=weight_type,
        enable_ctx=False,
        enable_var=False,
    )

    model = {k: v for k, v in nrcb5_many_fluxes.items() if k not in drop_keys}

    if missing_key is not None:
        with pytest.raises(KeyError, match=f"non-existent key '{missing_key}'"):
            resamp.validate_input_model(model)
    else:
        resamp.validate_input_model(model)


def test_deprecated_resample_methods(nrcb5_many_fluxes):
    model = nrcb5_many_fluxes
    resamp = Resample(
        {"wcs": model["wcs"]},
        good_bits="~1",
        enable_ctx=False,
        enable_var=True,
    )
    resamp.add_model(model)

    ny, nx = model["data"].shape
    y, x = np.indices((ny, nx), dtype=np.float64)
    pixmap = np.stack((x, y), axis=-1)
    weight_map = np.ones((ny, nx), dtype=np.float32)

    with pytest.warns(DeprecationWarning, match="init_variance_arrays"):
        resamp.init_variance_arrays()

    with pytest.warns(DeprecationWarning, match="resample_variance_arrays"):
        resamp.resample_variance_arrays(
            model=model,
            pixmap=pixmap,
            pixel_scale_ratio=1.0,
            iscale=1.0,
            weight_map=weight_map,
            xmin=0,
            xmax=min(31, nx - 1),
            ymin=0,
            ymax=min(31, ny - 1),
        )

    with pytest.warns(DeprecationWarning, match="finalize_resample_variance"):
        resamp.finalize_resample_variance(resamp.output_model)

    assert np.any(resamp.output_model["var_rnoise"][:32, :32] > 0)

    with pytest.warns(DeprecationWarning, match="init_time_counters"):
        resamp.init_time_counters()

    with pytest.warns(DeprecationWarning, match="update_time"):
        resamp.update_time({**model, "group_id": f"{model['group_id']}_2"})

    with pytest.warns(DeprecationWarning, match="finalize_time_info"):
        resamp.finalize_time_info()

    assert np.isclose(resamp.output_model["exposure_time"], model["exposure_time"])
