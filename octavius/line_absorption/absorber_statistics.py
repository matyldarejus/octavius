"""

Calculate the statistics of the fitted absorbers: path lengths and CDDF.

"""

# other packages
import numpy as np

# internal imports
from .spectrum_processing import C_KMS
from .absorption_helpers import (
    AbsorberSystems,
    ColumnDensityDistribution,
    SightlineLineLists,
)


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


def absorber_systems(
    *, line_lists: SightlineLineLists, gal_velocity: np.ndarray, vbox: float, half_width: float | None
) -> AbsorberSystems:
    """

    Sums the fitted components of each absorption region into one system at the column-weighted mean velocity of
    its components, and keeps the systems within the half_width window of their sightline's galaxy (all of them on
    sightlines with no galaxy, or with no window). A system is considered as saturated if any of its components is.


    """
    # build the key for each sightline + region pair
    sightline = np.repeat(np.arange(len(line_lists.n_components)), line_lists.n_components)
    key = sightline * int(line_lists.n_regions.max(initial=1)) + line_lists.region  # one value per region
    _, first, group = np.unique(key, return_index=True, return_inverse=True)

    # get the components and handle periodic wrapping
    column = 10.0 ** line_lists.components[:, 0]
    v = line_lists.components[:, 2]
    total = np.bincount(group, weights=column)
    offset = _periodic_offset(v - v[first][group], vbox)  # unwrap each region around its first component
    v_system = (v[first] + np.bincount(group, weights=column * offset) / total) % vbox
    saturated = np.bincount(group, weights=line_lists.saturated.astype(float)) > 0
    sightline = sightline[first]

    keep = np.ones(len(first), dtype=bool)
    if half_width is not None:
        galaxy = gal_velocity[sightline]
        keep = np.isnan(galaxy) | (np.abs(_periodic_offset(v_system - galaxy, vbox)) <= half_width)

    return AbsorberSystems(
        log_column=np.log10(total[keep]), v=v_system[keep], sightline=sightline[keep], saturated=saturated[keep]
    )


def column_density_distribution(
    *, systems: AbsorberSystems, path_lengths: np.ndarray, selection: np.ndarray, log_column_bins: list[float]
) -> ColumnDensityDistribution:
    """

    CDDF f(N) = d^2 n / dN dX of the systems on the selected sightlines: the number of systems in each column
    density bin, divided by the bin width in N and the total path length of the selected sightlines (including
    those with no systems), with Poisson errors. Systems outside the bins are not counted.


    """
    if not np.any(selection):
        raise ValueError("No sightlines are selected.")

    bins = np.asarray(log_column_bins, dtype=np.float64)
    chosen = selection[systems.sightline]  # switch from looking up sightlines to looking up systems
    counts, _ = np.histogram(systems.log_column[chosen], bins=bins)
    n_saturated, _ = np.histogram(systems.log_column[chosen & systems.saturated], bins=bins)

    path_length = float(np.sum(path_lengths[selection]))
    norm = np.diff(10.0**bins) * path_length  # dN dX of each bin
    return ColumnDensityDistribution(
        log_column_bins=bins,
        counts=counts,
        n_saturated=n_saturated,
        path_length=path_length,
        f=counts / norm,
        f_error=np.sqrt(counts) / norm,
    )


def jackknife_groups(*, galaxy_idx: np.ndarray, pos: np.ndarray, boxsize: float, n_cells: int = 4) -> np.ndarray:
    """

    Groups of sightlines for the jackknife; the sightlines around each galaxy form one group, labelled by the
    galaxy, and sightlines with no galaxy are grouped into (n_cells x n_cells) sized cells of the plane of the sky,
    labelled -1, -2, ... etc.

    """
    cell = np.clip((pos / boxsize * n_cells).astype(np.int64), 0, n_cells - 1)
    return np.where(galaxy_idx >= 0, galaxy_idx, -1 - (cell[:, 0] * n_cells + cell[:, 1]))


def jackknife_error(
    *,
    systems: AbsorberSystems,
    path_lengths: np.ndarray,
    selection: np.ndarray,
    log_column_bins: list[float],
    groups: np.ndarray,
) -> np.ndarray:
    """

    Jacknife error on the CDDF of the selected sightlines, leaving out one group of sightlines at a time:

    sigma^2 = (n - 1) / n * sum_k (f_k - mean f)^2 over the n groups among the selected sightlines.


    """
    labels = np.unique(groups[selection])
    if len(labels) < 2:
        raise ValueError("The jackknife needs at least two groups of sightlines.")

    f = np.array(
        [
            column_density_distribution(
                systems=systems,
                path_lengths=path_lengths,
                selection=selection & (groups != label),
                log_column_bins=log_column_bins,
            ).f
            for label in labels
        ]
    )
    n_groups = len(labels)
    return np.sqrt((n_groups - 1) / n_groups * np.sum((f - f.mean(axis=0)) ** 2, axis=0))


def _periodic_offset(dv: np.ndarray, vbox: float) -> np.ndarray:
    """

    Velocity differences taken the short way round the box, in [-vbox / 2, vbox /2].

    """
    return (dv + 0.5 * vbox) % vbox - 0.5 * vbox
