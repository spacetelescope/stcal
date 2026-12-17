import warnings

from .resample import (
    Resample,
    UnsupportedWCSError,
)

__all__ = [
    "Resample",
    "UnsupportedWCSError",
]


def __getattr__(name):
    if name == "compute_mean_pixel_area":
        warnings.warn(
            "Importing 'compute_mean_pixel_area' from 'stcal.resample' is "
            "deprecated since version 1.23.0 and will be removed in a future "
            "release. Use 'stcal.resample.utils.compute_mean_pixel_area' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .utils import compute_mean_pixel_area

        return compute_mean_pixel_area

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
