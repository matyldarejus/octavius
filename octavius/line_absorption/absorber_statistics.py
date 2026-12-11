"""

Calculate the statistics of the fitted absorbers: path lengths and CDDF.

"""

# other packages
import numpy as np

# internal imports
from .spectrum_processing import C_KMS


def path_length(*, velocity_width: float | np.ndarray, redshift: float, e_z: float) -> float | np.ndarray:
    """

    Absorption path length dX of a stretch of sightline velocity_width (km/s) wide:

    dX = (1+z)^2 H0 / H(z) dz, where dz = (1+z) dv / c and E(z) = H(z) / H0

    as defined in Bahcall & Peebles (1969) (doi: 10.1086/180337).

    """
    return (1.0 + redshift) ** 3 * velocity_width / (C_KMS * e_z)


def sightline_path_lengths(
    *, gal_velocity: np.ndarray, vbox: float, half_width: float | None, redshift: float, e_z: float
) -> np.ndarray:
    """

    Path length searched along each sightline: a window of +- half_width around its galaxy, or the whole box
    for sightlines with no galaxy (gal_velocity NaN) or no window (half_width is None). Windows wider than the
    box are capped at the box.

    """
    width = np.full(len(gal_velocity), vbox if half_width is None else min(2.0 * half_width, vbox))
    width[np.isnan(gal_velocity)] = vbox
    return path_length(velocity_width=width, redshift=redshift, e_z=e_z)
