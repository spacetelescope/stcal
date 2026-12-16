import logging
import math
import sys
import warnings
from collections import defaultdict

import numpy as np
from drizzle.resample import Drizzle
from numpy.typing import DTypeLike

from stcal.resample.utils import (
    _get_tmeasure,
    _resample_range,
    build_driz_weight,
    calc_pixmap,
    is_flux_density,
    is_imaging_wcs,
)
from stcal.resample.utils import (
    compute_mean_pixel_area as _compute_mean_pixel_area,
)

log = logging.getLogger(__name__)


__all__ = [
    "Resample",
    "UnsupportedWCSError",
    "compute_mean_pixel_area",
]


def compute_mean_pixel_area(wcs, shape=None):
    """Compute mean pixel area.

    .. deprecated:: 1.23.0
        Importing ``compute_mean_pixel_area`` from ``stcal.resample`` is
        deprecated since version 1.23.0 and will be removed in a future
        release. Use :func:`stcal.resample.utils.compute_mean_pixel_area`
        instead.
    """
    warnings.warn(
        "Importing 'compute_mean_pixel_area' from 'stcal.resample' is "
        "deprecated since version 1.23.0 and will be removed in a future "
        "release. Use 'stcal.resample.utils.compute_mean_pixel_area' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _compute_mean_pixel_area(wcs, shape=shape)


class UnsupportedWCSError(RuntimeError):
    """
    Unsupported WCS Error.

    Raised when provided output WCS has an unexpected number of axes
    or has an unsupported structure.
    """


class Resample:
    """Base class for resampling images.

    The main purpose of this class is to resample and add input images
    (data, variance array) to an output image defined by an output WCS.

    In particular, this class performs the following operations:

    1. Sets up output arrays based on arguments used at initialization.
    2. Based on information about the input images and user arguments, computes
       scale factors needed to convert resampled counts to fluxes.
    3. For each input image, computes coordinate transformations (``pixmap``)
       from the coordinate system of the input image to the coordinate system
       of the output image.
    4. Computes the weight image for each input image.
    5. Calls :py:class:`~drizzle.resample.Drizzle` methods to resample and
       combine input images and their variance/error arrays.
    6. Keeps track of total exposure time and other time-related quantities.

    Parameters
    ----------
    output_wcs : dict
        Specifies output WCS as a dictionary
        with keys ``'wcs'`` (WCS object) and ``'pixel_scale'``
        (pixel scale in arcseconds). ``'pixel_scale'``, when provided,
        will be used for computation of drizzle scaling factor. When it is
        not provided, output pixel scale will be *estimated* from the
        provided WCS object.

    n_input_models : int or None, optional
        Number of input models expected to be resampled. When provided,
        this is used to estimate memory requirements and optimize memory
        allocation for the context array.

    pixfrac : float, optional
        The fraction of a pixel that the pixel flux is confined to. The
        default value of 1 has the pixel flux evenly spread across the
        image. A value of 0.5 confines it to half a pixel in the linear
        dimension, so the flux is confined to a quarter of the pixel area
        when the square kernel is used.

    kernel : str, optional
        The name of the kernel used to combine the input:
        "square", "gaussian", "point", "turbo", "lanczos2", or "lanczos3".
        The choice of
        kernel controls the distribution of flux over the kernel.
        The square kernel is the default.

        .. warning::
            The "gaussian" and "lanczos2/3" kernels **DO NOT**
            conserve flux.

    fillval : float, None, or str, optional
        The value of output pixels that did not have contributions from
        input images' pixels. When ``fillval`` is either `None` or
        ``"INDEF"`` and ``out_img`` is provided, the values of ``out_img``
        will not be modified. When ``fillval`` is either `None` or
        ``"INDEF"`` and ``out_img`` is **not provided**, the values of
        ``out_img`` will be initialized to `numpy.nan`. If ``fillval``
        is a string that can be converted to a number, then the output
        pixels with no contributions from input images will be set to this
        ``fillval`` value.

    fillval_dq : int, None, optional
        The value assigned to output DQ pixels that received no
        contributions from any input image (pixels with zero output
        weight). It must be an integer in the range ``[0, 2**32 - 1]``
        and is typically a bit flag indicating "no data" or "do not use".
        The fill value replaces the existing DQ value of such pixels
        rather than being combined with it using bitwise-OR.

        If `None`, these pixels will not be modified and will take their
        default value, which is zero.

    weight_type : str, optional
        The weighting type ("ivm", "exptime", or "ivm-sky") for adding
        models' data. For ``weight_type="ivm"`` (the default), the weighting
        will be determined per-pixel using the inverse of the read noise
        (VAR_RNOISE) array stored in each input image. If the
        ``VAR_RNOISE`` array does not exist, the variance is set to 1 for
        all pixels (i.e., equal weighting). If ``weight_type="ivm-sky"``,
        the weighting will be determined per-pixel using the inverse of
        the sky variance (``VAR_SKY``) array stored in each input image. If the
        ``VAR_SKY`` array does not exist, the variance is set to 0 for
        all pixels (i.e., equal weighting). If ``weight_type="exptime"``,
        the weight will be set equal to the measurement time
        when available and to the exposure time otherwise.

    good_bits : int, str, or None, optional
        An integer bit mask, `None`, a Python list of bit flags, a comma-,
        or ``'|'``-separated, ``'+'``-separated string list of integer
        bit flags or mnemonic flag names that indicate what bits in models'
        DQ bitfield array should be *ignored* (i.e., zeroed).
        When co-adding models using :py:meth:`add_model`, any pixels with
        a non-zero DQ values are assigned a weight of zero and therefore
        they do not contribute to the output (resampled) data.
        ``good_bits`` provides a mean to ignore some of the DQ bitflags.

        When ``good_bits`` is an integer, it must be
        the sum of all the DQ bit values from the input model's
        DQ array that should be considered "good" (or ignored). For
        example, if pixels in the DQ array can be
        combinations of 1, 2, 4, and 8 flags and one wants to consider DQ
        "defects" having flags 2 and 4 as being acceptable, then
        ``good_bits`` should be set to 2+4=6. Then a pixel with DQ values
        2,4, or 6 will be considered a good pixel, while a pixel with
        DQ value, e.g., 1+2=3, 4+8=12, etc. will be flagged as
        a "bad" pixel.

        Alternatively, when ``good_bits`` is a string, it can be a
        comma-separated or '+' separated list of integer bit flags that
        should be summed to obtain the final "good" bits. For example,
        both "4,8" and "4+8" are equivalent to integer ``good_bits=12``.

        Finally, instead of integers, ``good_bits`` can be a string of
        comma-separated mnemonics. For example, for JWST, all the following
        specifications are equivalent::

            "12" == "4+8" == "4, 8" == "JUMP_DET, DROPOUT"

        In order to "translate" mnemonic code to integer bit flags,
        ``dq_flag_name_map`` attribute must be set to either
        a dictionary (with keys being mnemonic codes and the values being
        integer flags) or a `~astropy.nddata.BitFlagNameMap`.

        In order to reverse the meaning of the flags
        from indicating values of the "good" DQ flags
        to indicating the "bad" DQ flags, prepend '~' to the string
        value. For example, in order to exclude pixels with
        DQ flags 4 and 8 for computations and to consider
        as "good" all other pixels (regardless of their DQ flag),
        use a value of ``~4+8``, or ``~4,8``. A string value of
        ``~0`` would be equivalent to a setting of `None`.

        Default value (0) will make *all* pixels with non-zero DQ
        values be considered "bad" pixels, and the corresponding data
        pixels will be assigned zero weight and thus these pixels
        will not contribute to the output resampled data array.

        Set ``good_bits`` to `None` to turn off the use of model's DQ
        array.

        For more details, see documentation for
        `astropy.nddata.bitmask.extend_bit_flag_map`.

    enable_ctx : bool, optional
        Indicates whether to create a context image. If ``disable_ctx``
        is set to `True`, parameters ``out_ctx``, ``begin_ctx_id``, and
        ``max_ctx_id`` will be ignored.

    enable_var : bool, optional
        Indicates whether to resample variance arrays.

    compute_err : str or None, optional
        Options are "from_var" or "driz_err":

        - ``"from_var"``: compute output model's error array from
          all (Poisson, flat, readout) resampled variance arrays.
          Setting ``compute_err`` to ``"from_var"`` will assume
          ``enable_var`` was set to `True` regardless of actual
          value of the parameter ``enable_var``.
        - ``"driz_err"``: compute output model's error array by drizzling
          together all input models' error arrays.

        Error array will be assigned to ``'err'`` key of the output model.

        .. note::
            At this time, output error array is not equivalent to
            error propagation results.

    variance_array_names : list or tuple or None, optional
        List of variance array names to propagate when ``enable_var`` is
        True. If not specified, a default list of variances will be used.
        Any specified variance names must be present in the input data
        models.

    propagate_dq : bool, optional
        Indicates whether to propagate DQ flags from input models to the
        output model. DQ flags are propagated by bitwise OR of all input DQ
        flags that contribute to a given output pixel. If `True`, output
        model will have a DQ array with the same shape as the output data
        array. If `False`, output model will not have a DQ array.

    pixmap_stepsize : int, optional
        If ``pixmap_stepsize>1``, when computing pixel map used for
        resampling, perform the full WCS calculation on a sparser grid
        and use interpolation to fill in the rest of the pixels. This
        option speeds up pixel map computation by reducing the number of
        WCS calls, though at the cost of reduced pixel map accuracy.
        The loss of accuracy is typically negligible if the underlying
        distortion correction is smooth, but if the distortion is
        non-smooth, ``pixmap_stepsize>1`` is not recommended.
        Large ``pixmap_stepsize`` values are automatically reduced to
        no more than 1/10 of image size.
        Default 1.

    pixmap_order : int, optional
        Order of the 2D spline to interpolate the sparse pixel mapping
        if ``pixmap_stepsize>1``.  Supported values are: 1 (bilinear) or
        3 (bicubic). This parameter is ignored when
        ``pixmap_stepsize <= 1``.
        Default 1.

    """

    # supported output arrays (subclasses can add more):
    # add default of float32 to support generic variances conveniently
    output_array_types: defaultdict[str, DTypeLike] = defaultdict(lambda: np.float32)
    output_array_types.update(
        {
            "data": np.float32,
            "wht": np.float32,
            "con": np.int32,
            "var_rnoise": np.float32,
            "var_flat": np.float32,
            "var_poisson": np.float32,
            "err": np.float32,
        }
    )

    # default variance array names; subclasses can choose something else
    variance_array_names = ("var_rnoise", "var_flat", "var_poisson")

    # variances to include in output 'err'
    # default None means all of variance_array_names
    error_from_variances = None

    dq_flag_name_map = None

    def __init__(
        self,
        output_wcs,
        n_input_models=None,
        pixfrac=1.0,
        kernel="square",
        fillval=0.0,
        fillval_dq=None,
        weight_type="ivm",
        good_bits=0,
        enable_ctx=True,
        enable_var=True,
        compute_err=None,
        variance_array_names=None,
        propagate_dq=False,
        pixmap_stepsize=1,
        pixmap_order=1,
    ):
        # to see if setting up arrays and drizzle is needed
        self._finalized = False
        self._n_res_models = 0

        self._enable_ctx = enable_ctx
        self._enable_var = enable_var
        self._compute_err = compute_err
        self._propagate_dq = propagate_dq

        # these attributes are used only for informational purposes
        # and are added to created the output_model only if they are
        # not already present there:
        self._pixel_scale_ratio = None
        self._output_pixel_scale = None  # in arcsec

        # resample parameters
        self.pixfrac = pixfrac
        self.kernel = kernel
        self.fillval = fillval
        self.fillval_dq = fillval_dq
        self.good_bits = good_bits

        # variances to propagate
        if variance_array_names is None:
            self.propagated_variance_names = tuple(self.variance_array_names)
        else:
            self.propagated_variance_names = tuple(variance_array_names)

        if self.error_from_variances is not None and enable_var and compute_err == "from_var":
            missing_var = set(self.error_from_variances).difference(self.propagated_variance_names)
            if missing_var:
                raise ValueError(
                    f"'error_from_variances' requires {sorted(missing_var)}, "
                    "which are not selected in 'variance_array_names'."
                )
        if enable_var and compute_err == "from_var" and len(self.propagated_variance_names) == 0:
            raise ValueError("variance_array_names must not be empty if compute_err='from_var'")

        if weight_type.startswith("ivm") or weight_type == "exptime":
            self.weight_type = weight_type
        else:
            raise ValueError("Unexpected weight type: '{self.weight_type}'")

        self._output_wcs = output_wcs

        self._group_ids = []

        # determine output WCS and set up output model if needed:
        if output_wcs is None:
            raise ValueError(
                "Output WCS must be provided either through the "
                "'output_wcs' parameter or the 'output_model' parameter. "
            )
        else:
            self._output_pixel_scale = output_wcs.get("pixel_scale")
            self._pixel_scale_ratio = output_wcs.get("pixel_scale_ratio")
            self._output_wcs = output_wcs.get("wcs")
            self.check_output_wcs(self._output_wcs)

        if self._output_pixel_scale is None:
            self._output_pixel_scale = 3600.0 * np.rad2deg(
                math.sqrt(self.get_output_model_pixel_area({"wcs": self._output_wcs}))
            )
            log.info(f"Computed output pixel scale: {self._output_pixel_scale} arcsec.")
        else:
            log.info(f"Output pixel scale: {self._output_pixel_scale} arcsec.")

        self._output_array_shape = self._output_wcs.array_shape
        self.pixmap_stepsize = pixmap_stepsize
        self.pixmap_order = pixmap_order

        # Check that the output data shape has no zero-length dimensions
        npix = np.prod(self._output_array_shape)
        if not npix:
            raise ValueError(f"Invalid output frame shape: {tuple(self._output_array_shape)}")

        log.info(f"Driz parameter kernel: {self.kernel}")
        log.info(f"Driz parameter pixfrac: {self.pixfrac}")
        log.info(f"Driz parameter fillval: {self.fillval}")
        log.info(f"Driz parameter fillval_dq: {self.fillval_dq}")
        log.info(f"Driz parameter weight_type: {self.weight_type}")
        if self.pixmap_stepsize > 1:
            log.info(f"Evaluating the full pixel map every {self.pixmap_stepsize} pixels")
            log.info(f"Interpolating the rest with order {self.pixmap_order} bivariate splines")
        log.debug(f"Output mosaic size (nx, ny): {self._output_wcs.pixel_shape}")

        # set up an empty output model (don't allocate arrays at this time):
        self.reset_arrays(n_input_models=n_input_models)

    def get_input_model_pixel_area(self, model, prefer_mean=True):
        """
        Compute input pixel area.

        Computes or retrieves pixel area of an input model. By default,
        this is the average pixel area of the input model's pixels within
        either the bounding box (if available) or the entire data array.
        Alternatively, this is the "nominal" pixel area as provided by the
        ``"pixelarea_steradians"`` keyword of the input model.

        Subclasses can override this method to return the most appropriate
        pixel area value.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines. In particular, it
            must have a keyword "wcs" and a WCS associated with it.

        prefer_mean : bool, optional
            If `True`, computes the mean pixel area of the model's pixels
            within either the bounding box (if available) or the entire data
            array. If this fails, it will fall back to the value of the
            ``"pixelarea_steradians"`` keyword of the input model.
            If `False`, returns the "nominal" pixel area as provided by the
            ``"pixelarea_steradians"`` keyword of the input model and if this
            is `None`, it will return mean pixel area.

        Returns
        -------
        pix_area : float
            Pixel area in steradians.

        """
        if prefer_mean:
            pixel_area = _compute_mean_pixel_area(model["wcs"], shape=model["data"].shape)
            if pixel_area is None or pixel_area <= 0:
                log.warning(
                    "Unable to compute mean pixel area of input model "
                    f"'{model['filename']}'. "
                    'Using "nominal" pixel area instead.'
                )
        else:
            pixel_area = model["pixelarea_steradians"]
            if pixel_area is None or pixel_area <= 0:
                log.warning(
                    "Input model does not have 'pixelarea_steradians' set. Using mean pixel area instead."
                )
                pixel_area = _compute_mean_pixel_area(model["wcs"], shape=model["data"].shape)
        if pixel_area is None or pixel_area <= 0:
            log.error("Unable to determine pixel area of the input model.")
        return pixel_area

    def get_output_model_pixel_area(self, model):
        """
        Compute output pixel area.

        Computes or retrieves pixel area of the output model. Currently,
        this is the average pixel area of the model's pixels within either
        the bounding box (if available) or the entire data array.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines. In particular, it
            must have a keyword "wcs" and a WCS associated with it.

        Returns
        -------
        pix_area : float
            Pixel area in steradians.

        """
        pixel_area = _compute_mean_pixel_area(model["wcs"])
        return pixel_area

    def check_output_wcs(self, output_wcs, estimate_output_shape=True):
        """
        Check output WCS.

        Check that provided WCS has expected properties and that its
        ``array_shape`` property is defined. May modify ``output_wcs``.

        Parameters
        ----------
        output_wcs : `~gwcs.wcs.WCS`
            A WCS object corresponding to the output (resampled) image.

        estimate_output_shape : bool, optional
            Indicates whether to *estimate* output image shape of the
            ``output_wcs`` from other available attributes such as
            ``bounding_box`` when ``output_wcs.array_shape`` is `None`.
            If ``estimate_output_shape`` is `True` and
            ``output_wcs.array_shape`` is `None`, upon return
            ``output_wcs.array_shape`` will be assigned an estimated value.

        """
        naxes = output_wcs.output_frame.naxes
        if "SPECTRAL" in output_wcs.output_frame.axes_type:
            if naxes != 3:
                raise UnsupportedWCSError(
                    f"Output spectral WCS needs 3 coordinate axes but the supplied WCS has {naxes} axes."
                )
            return

        if naxes != 2:
            raise UnsupportedWCSError(
                f"Output WCS needs 2 coordinate axes but the supplied WCS has {naxes} axes."
            )

        # make sure array_shape and pixel_shape are set:
        if output_wcs.array_shape is None and estimate_output_shape:
            if output_wcs.bounding_box:
                halfpix = 0.5 + sys.float_info.epsilon
                output_wcs.array_shape = (
                    int(output_wcs.bounding_box[1][1] + halfpix),
                    int(output_wcs.bounding_box[0][1] + halfpix),
                )
            else:
                # TODO: In principle, we could compute footprints of all
                # input models, convert them to image coordinates using
                # `output_wcs`, and then take max(x_i), max(y_i) as
                # output image size.
                raise ValueError("Unable to infer output image size from provided inputs.")

    def create_output_model(self):
        """Create a new "output model": a dictionary of data and meta fields.

        Returns
        -------
        output_model : dict
            A dictionary of data model attributes and values.

        """
        assert self._output_wcs is not None  # noqa: S101
        assert np.array_equiv(self._output_wcs.array_shape, self._output_array_shape)  # noqa: S101
        assert self._output_pixel_scale  # noqa: S101

        pix_area = self._output_pixel_scale**2

        output_model = {
            # WCS:
            "wcs": self._output_wcs,
            # main arrays:
            "data": None,
            "wht": None,
            "con": None,
            "dq": None,
            # resample parameters:
            "pixfrac": self.pixfrac,
            "kernel": self.kernel,
            "fillval": self.fillval,
            "fillval_dq": self.fillval_dq,
            "weight_type": self.weight_type,
            # pixel scale:
            "pixelarea_steradians": pix_area / np.rad2deg(3600) ** 2,
            "pixelarea_arcsecsq": pix_area,
            "pixel_scale_ratio": self._pixel_scale_ratio,
            # drizzle info:
            "pointings": 0,
            # exposure time:
            "exposure_time": 0.0,
            "measurement_time": None,
            "start_time": None,
            "end_time": None,
            "duration": 0.0,
            # background level
            "level": None,
            "subtracted": False,
        }

        if self._enable_var:
            for varname in self.propagated_variance_names:
                output_model[varname] = None

        if self._compute_err is not None:
            output_model["err"] = None

        return output_model

    @property
    def output_model(self):
        """Output (resampled) model."""
        return self._output_model

    @property
    def output_array_shape(self):
        """Shape of the output model arrays."""
        return self._output_array_shape

    @property
    def output_wcs(self):
        """WCS of the output (resampled) model."""
        return self._output_wcs

    @property
    def pixel_scale_ratio(self):
        """Get the ratio of the output pixel scale to the input pixel scale."""
        return self._pixel_scale_ratio

    @property
    def output_pixel_scale(self):
        """Get pixel scale of the output model in arcsec."""
        return self._output_pixel_scale  # in arcsec

    @property
    def group_ids(self):
        """List of all group IDs of models resampled and added to the output model."""
        return self._group_ids

    @property
    def enable_ctx(self):
        """Indicates whether context array is enabled."""
        return self._enable_ctx

    @property
    def enable_var(self):
        """Indicates whether variance arrays are resampled."""
        return self._enable_var

    @property
    def compute_err(self):
        """Indicates whether error array is computed and how it is computed."""
        return self._compute_err

    @property
    def propagate_dq(self):
        """Indicates whether DQ flags are propagated and output model has DQ array."""
        return self._propagate_dq

    def _get_intensity_scale(self, model):
        """
        Compute intensity scale.

        Compute an intensity scale from the input and output pixel area.
        For imaging data, the scaling is used to account for differences
        between the nominal pixel area and the average pixel area for
        the input data.
        For spectral data, the scaling is used to account for flux
        conservation with non-unity pixel scale ratios, when the
        data units are flux density.

        Parameters
        ----------
        model : dict
            The input data model.

        Returns
        -------
        iscale : float
            The scale to apply to the input data before drizzling.

        """
        photom_pixel_area = model["pixelarea_steradians"]
        wcs = model["wcs"]

        if (
            photom_pixel_area
            and "SPECTRAL" in wcs.output_frame.axes_type
            and is_flux_density(model["bunit_data"])
        ):
            # If input image is in flux density units, correct the
            # flux for the user-specified change to the spatial dimension
            iscale = 1.0 / self.pixel_scale_ratio

        else:
            iscale = 1.0

        return iscale

    def _compute_pixel_scale_ratio(self, model):
        if self._pixel_scale_ratio is None and is_imaging_wcs(model["wcs"]):
            photom_pixel_area = self.get_input_model_pixel_area(
                model,
                prefer_mean=False,
            )

            if photom_pixel_area is None or photom_pixel_area <= 0:
                log.error("Unable to determine pixel area of the input model.")
                return

            input_pscale = 3600.0 * np.rad2deg(math.sqrt(photom_pixel_area))

            self._pixel_scale_ratio = self._output_pixel_scale / input_pscale

            # update output model if "pixel_scale_ratio" was never
            # set previously:
            if self._output_model is not None and self._output_model.get("pixel_scale_ratio") is None:
                self._output_model["pixel_scale_ratio"] = self._pixel_scale_ratio

    def reset_arrays(self, n_input_models=None):
        """
        Reset intermediate arrays.

        Initialize/reset `~drizzle.resample.Drizzle` objects, output model and arrays,
        and time counters and clears the "finalized" flag. Output WCS and shape
        are not modified from `~stcal.resample.Resample` object initialization. This method
        needs to be called before calling :py:meth:`~stcal.resample.Resample.add_model` for the first
        time after :py:meth:`~stcal.resample.Resample.finalize` was called.

        Parameters
        ----------
        n_input_models : int or None, optional
            Number of input models expected to be resampled. When provided,
            this is used to estimate memory requirements and optimize memory
            allocation for the context array.

        """
        # set up an empty output model (don't allocate arrays at this time):
        if not hasattr(self, "_output_model") or self.is_finalized():
            self._output_model = self.create_output_model()

        if n_input_models is None:
            max_ctx_id = None
        else:
            max_ctx_id = n_input_models - 1

        self._driz = Drizzle(
            kernel=self.kernel,
            fillval=self.fillval,
            fillval_dq=self.fillval_dq,
            out_shape=self._output_array_shape,
            out_img=self._output_model["data"],
            out_wht=self._output_model["wht"],
            out_ctx=self._output_model["con"],
            out_dq=self._output_model["dq"] if self._propagate_dq else None,
            exptime=self._output_model["exposure_time"],
            begin_ctx_id=0,
            max_ctx_id=max_ctx_id,
            disable_ctx=not self._enable_ctx,
        )

        # Also make a temporary model to hold error data
        if self._compute_err == "driz_err":
            self._driz_error = Drizzle(
                kernel=self.kernel,
                fillval=self.fillval,
                fillval_dq=None,
                out_shape=self._output_array_shape,
                out_img=self._output_model["err"],
                exptime=self._output_model["exposure_time"],
                disable_ctx=True,
            )

        if self._enable_var:
            self._init_variance_arrays()

        self._init_time_counters()

        self._finalized = False

    def validate_input_model(self, model):
        """
        Validate input model.

        Checks that ``model`` has all the required keywords needed for
        processing based on settings used during initialisation if the
        `~stcal.resample.Resample` object.

        Subclasses can override this method to implement custom validation
        logic and they should call the base class implementation,
        ``super().validate_input_model(model)`` to ensure that the minimum
        required attributes are checked.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines.

        Raises
        ------
        KeyError
            The ``model`` does not have a required keyword.

        TypeError
            The ``model`` is not a dictionary.

        """
        if not isinstance(model, dict):
            raise TypeError("Input model must be a dictionary.")
        min_attributes = [
            # arrays:
            "data",
            "dq",
            # meta:
            "filename",
            "group_id",
            "wcs",
            "exposure_time",
            "start_time",
            "end_time",
            "duration",
            "measurement_time",
            "pixelarea_steradians",
            # "pixelarea_arcsecsq",
            "level",  # sky level
            "subtracted",
        ]

        if "SPECTRAL" in model["wcs"].output_frame.axes_type:
            min_attributes.append("bunit_data")

        if self._enable_var:
            min_attributes += self.propagated_variance_names

        if self._compute_err == "driz_err":
            min_attributes.append("err")

        if not self._enable_var and self.weight_type is not None:
            if self.weight_type == "ivm-sky" and "var_sky" not in min_attributes:
                min_attributes.append("var_sky")
            elif self.weight_type.startswith("ivm") and "var_rnoise" not in min_attributes:
                min_attributes.append("var_rnoise")

        for attr in min_attributes:
            if attr not in model:
                raise KeyError(f"Attempt to access non-existent key '{attr}' in a data model.")

    def add_model(self, model):
        """
        Resample a model.

        Resamples model image, variance data (if ``enable_var``
        is `True`) , and error data (if ``enable_err`` is `True`), and adds
        them to the corresponding
        arrays of the output model using appropriate weighting.
        It also updates the weight array and context array (if ``enable_ctx``
        is `True`) of the resampled data, as well as relevant metadata.

        Whenever ``model`` has a unique group ID that was never processed
        before, the "pointings" value of the output model is incremented and
        the "group_id" attribute is updated. Also, time counters are updated
        with new values from the input ``model``.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines.

        """
        if self._finalized:
            raise RuntimeError(
                "Resampling has been finalized and no new models can be added "
                "to the resampled output model. Call 'reset_arrays' "
                "to initialize a new output model and associated arrays."
            )

        self.validate_input_model(model)
        self._n_res_models += 1

        data = model["data"]
        wcs = model["wcs"]

        # Check that input models are 2D images
        if data.ndim != 2:
            raise RuntimeError(f"Input model '{_get_model_name(model)}' is not a 2D image.")

        # compute pixel scale ratio:
        #   - this is done only once using the first image
        #   - this is currently used only to scale error arrays
        self._compute_pixel_scale_ratio(model)

        iscale = self._get_intensity_scale(model)
        log.debug(f"Using intensity scale iscale={iscale}")

        pixmap = calc_pixmap(
            wcs,
            self.output_model["wcs"],
            data.shape,
            stepsize=self.pixmap_stepsize,
            order=self.pixmap_order,
        )

        log.info("Resampling science and variance data")

        weight = build_driz_weight(
            model,
            weight_type=self.weight_type,
            good_bits=self.good_bits,
            flag_name_map=self.dq_flag_name_map,
        )

        # apply sky subtraction
        blevel = model["level"]
        if not model["subtracted"] and blevel is not None:
            data = data - blevel

        xmin, xmax, ymin, ymax = _resample_range(data.shape, wcs.bounding_box)

        add_image_kwargs = {
            "exptime": model["exposure_time"],
            "pixmap": pixmap,
            "pixel_scale_ratio": self.pixel_scale_ratio,
            "iscale": iscale,
            "weight_map": weight,
            "wht_scale": 1.0,
            "pixfrac": self.pixfrac,
            "in_units": "cps",
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax,
        }

        if self._propagate_dq:
            self._driz.add_image(data, dq=model["dq"], **add_image_kwargs)
        else:
            self._driz.add_image(data, **add_image_kwargs)

        self.add_model_hook(
            model=model,
            pixmap=pixmap,
            pixel_scale_ratio=self.pixel_scale_ratio,
            iscale=iscale,
            weight_map=weight,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )

        if (group_id := model["group_id"]) not in self._group_ids:
            self._update_time(model)
            self._group_ids.append(group_id)
            self._output_model["pointings"] += 1

        if self._compute_err == "driz_err":
            self._driz_error.add_image(model["err"], **add_image_kwargs)

        if self._enable_var:
            self._resample_variance_arrays(
                model=model,
                pixmap=pixmap,
                pixel_scale_ratio=self.pixel_scale_ratio,
                iscale=iscale,
                weight_map=weight,
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
            )

        # update output model (variance is too expensive so it's omitted)
        self._output_model["data"] = self._driz.out_img
        self._output_model["wht"] = self._driz.out_wht
        if self._driz.out_ctx is not None:
            self._output_model["con"] = self._driz.out_ctx

        if self._propagate_dq:
            self._output_model["dq"] = self._driz.out_dq

        if self._compute_err == "driz_err":
            # use resampled error
            self._output_model["err"] = self._driz_error.out_img

    def add_model_hook(self, model, pixmap, pixel_scale_ratio, iscale, weight_map, xmin, xmax, ymin, ymax):
        """Perform additional processing while resampling.

        A hook method called by the :py:meth:`~~stcal.resample.Resample.add_model` method.
        It allows subclasses perform additional processing at the time the
        ``model["data"]`` array is resampled.

        This method is called immediately after ``model["data"]`` is resampled.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines.

        pixmap : np.ndarray
            A mapping (3D array) from input image (``data``) coordinates to resampled
            (``out_img``) coordinates. ``pixmap`` must be an array of shape
            ``(Ny, Nx, 2)`` where ``(Ny, Nx)`` is the shape of the input image.
            ``pixmap[..., 0]`` forms a 2D array of X-coordinates of input
            pixels in the output frame and ``pixmap[..., 1]`` forms a 2D array
            of Y-coordinates of input pixels in the output coordinate frame.

        pixel_scale_ratio : float
            Pixel scale ratio defined as the ratio of the output pixel scale
            to the first input model's pixel scale computed from ``model``
            WCS at the fiducial point (taken as the ``ref_ra`` and
            ``ref_dec`` from the ``wcsinfo`` meta attribute of the first input
            image).

        iscale : float
            The scale to apply to the input variance data before drizzling.

        weight_map : np.ndarray or None, optional
            A 2D array containing the pixel by pixel weighting.
            Must have the same dimensions as ``data``.

            When ``weight_map`` is `None`, the weight of input data pixels will
            be assumed to be 1.

        xmin : float, optional
            This and the following three parameters set a bounding rectangle
            on the input image. Only pixels on the input image inside this
            rectangle will have their flux added to the output image. Xmin
            sets the minimum value of the x dimension. The x dimension is the
            dimension that varies quickest on the image. If the value is zero,
            no minimum will be set in the x dimension. All four parameters are
            zero based, counting starts at zero.

        xmax : float, optional
            Sets the maximum value of the x dimension on the bounding box
            of the input image. If the value is zero, no maximum will
            be set in the x dimension, the full x dimension of the output
            image is the bounding box.

        ymin : float, optional
            Sets the minimum value in the y dimension on the bounding box. The
            y dimension varies less rapidly than the x and represents the line
            index on the input image. If the value is zero, no minimum  will be
            set in the y dimension.

        ymax : float, optional
            Sets the maximum value in the y dimension. If the value is zero, no
            maximum will be set in the y dimension, the full x dimension
            of the output image is the bounding box.

        """
        pass

    def is_finalized(self):
        """
        Check if ``output_model`` has been finalized.

        Indicates whether all attributes of the ``output_model`` have been
        computed from intermediate (running) values.
        """
        return self._finalized

    def finalize(self):
        """
        Finalize computations.

        Performs final computations from any intermediate values,
        sets output model values, and optionally frees temporary/intermediate
        objects.

        In particular, ``finalize`` computes the final resampled variance
        arrays (when variance propagation is enabled), the output error
        array (when ``compute_err`` is set), and the total exposure time
        and other time-related values of the output model.

        .. warning::
            Once the resample process has been finalized, adding new models to
            the output resampled model is not allowed.

        """
        if self._finalized:
            # can't finalize twice
            return

        self._finalized = True

        self._output_model["pointings"] = len(self.group_ids)

        # assign resampled arrays to the output model dictionary:
        self._output_model["data"] = self._driz.out_img
        self._output_model["wht"] = self._driz.out_wht
        if self._driz.out_ctx is not None:
            # Since the context array is dynamic, it must be re-assigned
            # back to the product's `con` attribute.
            self._output_model["con"] = self._driz.out_ctx

        if self._propagate_dq:
            self._output_model["dq"] = self._driz.out_dq

        del self._driz

        # compute final variances:
        if self._enable_var:
            self._finalize_resample_variance(self._output_model)

        # If imaging, pixel scale ratio is (output scale / input scale)
        # and the error should be divided by this ratio
        # If spectroscopy, pixel scale ratio is (input scale / output scale)
        # and the error should be multiplied by the square root of this ratio
        if self.pixel_scale_ratio is None:
            scaling = 1.0
        else:
            if is_imaging_wcs(self.output_wcs):
                scaling = self.pixel_scale_ratio
            else:
                scaling = 1.0 / np.sqrt(self.pixel_scale_ratio)

        if self._compute_err == "driz_err":
            # use resampled error
            self.output_model["err"] = self._driz_error.out_img / scaling
            del self._driz_error

        elif self._enable_var and (self._compute_err == "from_var"):
            # compute error from variance arrays:
            if self.error_from_variances is None:
                include_var = self.propagated_variance_names
            else:
                include_var = self.error_from_variances
            var_components = [self._output_model[x] for x in include_var]
            self.output_model["err"] = np.sqrt(np.nansum(var_components, axis=0))

            # nansum returns zero for input that is all NaN -
            # set those values to NaN instead
            all_nan = np.all(np.isnan(var_components), axis=0)
            self._output_model["err"][all_nan] = np.nan
            del all_nan
            del var_components

        self._finalize_time_info()
        return

    def init_variance_arrays(self):
        """Allocate arrays that hold co-added resampled variances and their weights.

        .. deprecated:: 1.23.0
            ``init_variance_arrays`` is deprecated since version 1.23.0 as a
            public method and will be removed in a future release.
        """
        warnings.warn(
            "'Resample.init_variance_arrays' is deprecated since version "
            "1.23.0 and will be removed from the public API in a future "
            "release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._init_variance_arrays()

    def _init_variance_arrays(self):
        """Allocate arrays that hold co-added resampled variances and their weights."""
        shape = self.output_array_shape

        self._variance_info = {}
        for noise_type in self.propagated_variance_names:
            # note: output_array_types is a defaultdict, so this will succeed
            # even when noise_type is not in output_array_types
            var_dtype = self.output_array_types[noise_type]
            self._variance_info[noise_type] = {
                "wsum": np.full(shape, np.nan, dtype=var_dtype),
                "wt": np.zeros(shape, dtype=var_dtype),
            }

    def resample_variance_arrays(
        self, model, pixmap, pixel_scale_ratio, iscale, weight_map, xmin, xmax, ymin, ymax
    ):
        """Resample variance arrays.

        .. deprecated:: 1.23.0
            ``resample_variance_arrays`` is deprecated since version 1.23.0 as
            a public method and will be removed in a future release.
        """
        warnings.warn(
            "'Resample.resample_variance_arrays' is deprecated since version "
            "1.23.0 and will be removed from the public API in a future "
            "release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._resample_variance_arrays(
            model=model,
            pixmap=pixmap,
            pixel_scale_ratio=pixel_scale_ratio,
            iscale=iscale,
            weight_map=weight_map,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )

    def _resample_variance_arrays(
        self, model, pixmap, pixel_scale_ratio, iscale, weight_map, xmin, xmax, ymin, ymax
    ):
        """Resample variance arrays.

        Resample and co-add variance arrays using appropriate weights
        and update total weights.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines.

        pixmap : np.ndarray
            A mapping (3D array) from input image (``data``) coordinates to resampled
            (``out_img``) coordinates. ``pixmap`` must be an array of shape
            ``(Ny, Nx, 2)`` where ``(Ny, Nx)`` is the shape of the input image.
            ``pixmap[..., 0]`` forms a 2D array of X-coordinates of input
            pixels in the output frame and ``pixmap[..., 1]`` forms a 2D array
            of Y-coordinates of input pixels in the output coordinate frame.

        pixel_scale_ratio : float
            Pixel scale ratio defined as the ratio of the output
            pixel scale to the first input model's pixel scale computed from this
            model's WCS at the fiducial point (taken as the ``ref_ra`` and
            ``ref_dec`` from the ``wcsinfo`` meta attribute of the first input
            image).

        iscale : float
            The scale to apply to the input variance data before drizzling.

        weight_map : np.ndarray or None, optional
            A 2D array containing the pixel by pixel weighting.
            Must have the same dimensions as ``data``.

            When ``weight_map`` is `None`, the weight of input data pixels will
            be assumed to be 1.

        xmin : float, optional
            This and the following three parameters set a bounding rectangle
            on the input image. Only pixels on the input image inside this
            rectangle will have their flux added to the output image. Xmin
            sets the minimum value of the x dimension. The x dimension is the
            dimension that varies quickest on the image. If the value is zero,
            no minimum will be set in the x dimension. All four parameters are
            zero based, counting starts at zero.

        xmax : float, optional
            Sets the maximum value of the x dimension on the bounding box
            of the input image. If the value is zero, no maximum will
            be set in the x dimension, the full x dimension of the output
            image is the bounding box.

        ymin : float, optional
            Sets the minimum value in the y dimension on the bounding box. The
            y dimension varies less rapidly than the x and represents the line
            index on the input image. If the value is zero, no minimum will be
            set in the y dimension.

        ymax : float, optional
            Sets the maximum value in the y dimension. If the value is zero, no
            maximum will be set in the y dimension, the full x dimension
            of the output image is the bounding box.

        """
        # Do the read noise variance first, so it can be
        # used for weights if needed
        pars = {
            "pixmap": pixmap,
            "pixel_scale_ratio": pixel_scale_ratio,
            "iscale": iscale,
            "weight_map": weight_map,
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax,
        }

        for varname in self.propagated_variance_names:
            if self._check_var_array(model, varname):
                var = self._resample_one_variance_array(
                    varname,
                    model=model,
                    **pars,
                )
                self._variance_info[varname]["var"] = var

        # Set the weight for the image from the weight type
        if self.weight_type.startswith("ivm"):
            rn_var_info = self._variance_info.get("var_rnoise", {})
            rn_var = rn_var_info.get("var", None)
            weight = np.zeros(self.output_array_shape)
            if rn_var is not None:
                mask = (rn_var > 0) & np.isfinite(rn_var)
                weight[mask] = np.reciprocal(rn_var[mask])

        elif self.weight_type == "exptime":
            t, _ = _get_tmeasure(model)
            weight = np.full(self.output_array_shape, t)

        else:
            raise ValueError("unrecognized weight type")

        for varname in self.propagated_variance_names:
            if not self._check_var_array(model, varname):
                continue
            var = self._variance_info[varname]["var"]
            wsum = self._variance_info[varname]["wsum"]
            mask = (var >= 0) & np.isfinite(var) & (weight > 0)
            with warnings.catch_warnings():
                # Multiplying the weights separately should avoid overflow in
                # most situations. Catch the warning for extreme cases.
                warnings.filterwarnings("ignore", "overflow encountered", RuntimeWarning)
                wsum[mask] = np.nansum([wsum[mask], var[mask] * weight[mask] * weight[mask]], axis=0)
            self._variance_info[varname]["wt"][mask] += weight[mask]

    def finalize_resample_variance(self, output_model):
        """Finalize variance calculations.

        .. deprecated:: 1.23.0
            ``finalize_resample_variance`` is deprecated since version 1.23.0
            as a public method and will be removed in a future release.
        """
        warnings.warn(
            "'Resample.finalize_resample_variance' is deprecated since "
            "version 1.23.0 and will be removed  from the public API in a "
            "future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._finalize_resample_variance(output_model)

    def _finalize_resample_variance(self, output_model):
        """
        Finalize variance calculations.

        Compute variance for the resampled image from running sums and
        weights. Free memory that holds these running sums and weights arrays.

        Parameters
        ----------
        output_model : dict
            A dictionary containing data arrays and other attributes that
            will be used to add new models to.
            When ``accumulate`` is `False`,
            only the WCS object of the model will be used. When ``accumulate``
            is `True`, new models will be added to the existing data in the
            ``output_model``.

        """
        # Divide by the total weights, squared, and set in the output model.
        # Zero weight and missing values are NaN in the output.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "invalid value*", RuntimeWarning)
            warnings.filterwarnings("ignore", "divide by zero*", RuntimeWarning)

            # If imaging, pixel scale ratio is (output scale / input scale)
            # and the variance should be divided by this ratio squared
            # If spectroscopy, pixel scale ratio is (input scale / output scale)
            # and the variance should be multiplied by this ratio
            if self.pixel_scale_ratio is None:
                scaling = 1.0
            else:
                if is_imaging_wcs(self.output_wcs):
                    scaling = 1.0 / self.pixel_scale_ratio**2
                else:
                    scaling = self.pixel_scale_ratio

            for varname in self.propagated_variance_names:
                varwsum = self._variance_info[varname]["wsum"]
                weight = self._variance_info[varname]["wt"]
                # Divide weights separately instead of multiplying them together
                # before division to avoid floating point overflow
                output_model[varname] = (varwsum * scaling / weight / weight).astype(
                    dtype=self.output_array_types[varname]
                )
            del self._variance_info
            self._finalized = True

    def _resample_one_variance_array(
        self,
        name,
        model,
        pixel_scale_ratio,
        iscale,
        weight_map,
        pixmap,
        xmin=None,
        xmax=None,
        ymin=None,
        ymax=None,
    ):
        """Resample one variance image from an input model.

        The error image is passed to drizzle instead of the variance in order
        to better match kernel overlap and user weights to the data during the
        pixel averaging process. The drizzled error image is squared before
        returning.

        """
        variance = model.get(name)
        if variance is None or variance.size == 0:
            log.debug(f"No data for '{name}' for model {repr(_get_model_name(model))}. Skipping ...")
            return

        elif variance.shape != model["data"].shape:
            log.warning(
                f"Data shape mismatch for '{name}' for model {repr(_get_model_name(model))}. Skipping ..."
            )
            return

        output_shape = self.output_array_shape

        # Resample the error array. Fill "unpopulated" pixels with NaNs.
        driz = Drizzle(
            out_shape=output_shape,
            kernel=self.kernel,
            fillval=np.nan,
            fillval_dq=None,
            disable_ctx=True,
        )

        # Call 'drizzle' to perform image combination
        log.info(f"Drizzling {variance.shape} --> {output_shape}")

        driz.add_image(
            data=np.sqrt(variance),
            exptime=model["exposure_time"],
            pixmap=pixmap,
            iscale=iscale,
            pixel_scale_ratio=pixel_scale_ratio,
            weight_map=weight_map,
            wht_scale=1.0,
            pixfrac=self.pixfrac,
            in_units="cps",
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )

        return driz.out_img**2

    def init_time_counters(self):
        """Initialize variables/arrays needed to process exposure time.

        .. deprecated:: 1.23.0
            ``init_time_counters`` is deprecated as a public method and will be
            removed in a future release.
        """
        warnings.warn(
            "'Resample.init_time_counters' is deprecated since version 1.23.0 "
            "and will be removed from the public API in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._init_time_counters()

    def _init_time_counters(self):
        """Initialize variables/arrays needed to process exposure time."""
        self._total_exposure_time = 0
        self._duration = 0
        self._total_measurement_time = 0
        if self._total_measurement_time is None:
            self._total_measurement_time = 0.0

        if (start_time := self.output_model.get("start_time", None)) is None:
            self._exptime_start = []
        else:
            self._exptime_start = [start_time]

        if (end_time := self.output_model.get("end_time", None)) is None:
            self._exptime_end = []
        else:
            self._exptime_end = [end_time]

        self._measurement_time_success = []

    def update_time(self, model):
        """Update time calculations.

        .. deprecated:: 1.23.0
            ``update_time`` is deprecated since version 1.23.0 as a public
            method and will be removed in a future release.
        """
        warnings.warn(
            "'Resample.update_time' is deprecated since version 1.23.0 and "
            "will be removed from the public API in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._update_time(model)

    def _update_time(self, model):
        """
        Update time calculations.

        Whenever ``model`` has a unique group ID that was never processed
        before, the "pointings" value of the output model is incremented,
        the group ID is recorded, and the model's time attributes are added
        to the running exposure time totals.

        Parameters
        ----------
        model : dict
            A dictionary containing data arrays and other meta attributes
            and values of actual models used by pipelines.

        """
        if model["group_id"] in self._group_ids:
            return

        self._exptime_start.append(model["start_time"])
        self._exptime_end.append(model["end_time"])

        if (exposure_time := model["exposure_time"]) is not None:
            self._total_exposure_time += exposure_time

        t, success = _get_tmeasure(model)
        self._measurement_time_success.append(success)
        if t is not None:
            self._total_measurement_time += t

        if (duration := model["duration"]) is not None:
            self._duration += duration

    def finalize_time_info(self):
        """Perform final computations for total time and update the output model.

        .. deprecated:: 1.23.0
            ``finalize_time_info`` is deprecated since version 1.23.0 as
            a public method and will be removed in a future release.
        """
        warnings.warn(
            "'Resample.finalize_time_info' is deprecated since version 1.23.0 "
            "and will be removed from the public API in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._finalize_time_info()

    def _finalize_time_info(self):
        """Perform final computations for the total time and update relevant fields of the output model."""
        assert self._n_res_models  # noqa: S101
        # basic exposure time attributes:
        self._output_model["exposure_time"] = self._total_exposure_time
        self._output_model["start_time"] = min(self._exptime_start)
        self._output_model["end_time"] = max(self._exptime_end)
        # Update other exposure time keywords:
        # DURATION (identical to elapsed time)
        self._output_model["duration"] = self._duration
        self._output_model["elapsed_exposure_time"] = self._duration

        if all(self._measurement_time_success):
            self._output_model["measurement_time"] = self._total_measurement_time

    def _check_var_array(self, model, array_name):
        """Check that a variance array has the same shape as the model's data array."""
        array_data = model.get(array_name, None)
        sci_data = model["data"]
        model_name = _get_model_name(model)

        if array_data is None or array_data.size == 0:
            log.debug(f"No data for '{array_name}' for model {repr(model_name)}. Skipping ...")
            return False

        elif array_data.shape != sci_data.shape:
            log.warning(f"Data shape mismatch for '{array_name}' for model {repr(model_name)}. Skipping ...")
            return False

        return True


def _get_model_name(model):
    """
    Get model filename or "Unknown".

    Return the value of ``"filename"`` from the model dictionary or
    ``"Unknown"`` when ``"filename"`` is either not present or it is `None`.

    """
    model_name = model.get("filename")
    if model_name is None or not model_name.strip():
        model_name = "Unknown"
    return model_name
