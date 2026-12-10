"""Comparison plots for the TNG100, EAGLE, and SIMBA subhalo catalogues."""

from pathlib import Path

import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.ndimage import gaussian_filter

_CATALOGUES = {
    "TNG100": "TNG100cat.hdf5",
    "EAGLE": "EAGLEcat.hdf5",
    "SIMBA": "SIMBAcat.hdf5",
}


# ------------------- { PRIVATE FUNCTIONS } ---------------------


def _validate_binning(minimum_mass, bin_width):
    if not np.isfinite(minimum_mass) or minimum_mass <= 0:
        raise ValueError("minimum mass must be finite and positive")
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("bin_width must be finite and positive")


# reading catalogue data is split into _read_catalogues, which contains the relevant data
# for the project, and _read_subhalo_positions, which is for data visualization

def _read_catalogues(data_dir):
    """Read the fields shared by the three subhalo catalogues in physical units."""
    data_dir = Path(data_dir)
    catalogues = {}
    for name, filename in _CATALOGUES.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Catalogue not found: {path}")

        with h5py.File(path, "r") as catalogue:
            header = catalogue["Header"].attrs
            parameters = catalogue["Parameters"].attrs
            subhalos = catalogue["Subhalo"]

            h = float(header["HubbleParam"])
            mass_factor = (float(parameters["UnitMass_in_g"]) * u.g / h).to_value(u.M_sun)
            length_factor = (
                float(parameters["UnitLength_in_cm"]) * u.cm / h
            ).to_value(u.Mpc)
            box_size = float(header["BoxSize"]) * length_factor

            # PARTICLE MASSES
            # baryonic types: gas=0, stars=4, and black holes=5
            mass_types = np.asarray(
                subhalos["SubhaloMassType"][:, [0, 4, 5]], dtype=np.float64
            ) * mass_factor # mass of bounded particles
            aperture_mass_types = np.asarray(
                subhalos["SubhaloMassInMaxRadType"][:, [0, 4, 5]], dtype=np.float64
            ) * mass_factor # mass below vcirc peak
            total_mass = np.asarray(
                subhalos["SubhaloMass"], dtype=np.float64
            ) * mass_factor

            group_number = np.asarray(subhalos["SubhaloGrNr"], dtype=np.int64)
            valid = np.isfinite(total_mass) & (total_mass > 0)
            if "SubhaloFlag" in subhalos:
                valid &= np.asarray(subhalos["SubhaloFlag"], dtype=bool)

            catalogue_data = {
                "box_size": box_size,
                "volume": box_size**3,
                "total_mass": total_mass[valid],
                "gas_mass": mass_types[valid, 0],
                "stellar_mass": mass_types[valid, 1],
                "black_hole_mass": mass_types[valid, 2],
                "aperture_gas_mass": aperture_mass_types[valid, 0],
                "aperture_stellar_mass": aperture_mass_types[valid, 1],
                "aperture_black_hole_mass": aperture_mass_types[valid, 2],
                "group_number": group_number[valid],
                "cosmic_baryon_fraction": float(parameters["OmegaBaryon"])
                / float(parameters["Omega0"]),
            }

            catalogues[name] = catalogue_data

    return catalogues


def _read_subhalo_positions(path):
    """Read valid subhalo positions and the box size from one catalogue."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Catalogue not found: {path}")

    with h5py.File(path, "r") as catalogue:
        header = catalogue["Header"].attrs
        parameters = catalogue["Parameters"].attrs
        subhalos = catalogue["Subhalo"]

        h = float(header["HubbleParam"])
        length_factor = (
            float(parameters["UnitLength_in_cm"]) * u.cm / h
        ).to_value(u.Mpc)
        box_size = float(header["BoxSize"]) * length_factor
        total_mass = np.asarray(subhalos["SubhaloMass"], dtype=np.float64)
        valid = np.isfinite(total_mass) & (total_mass > 0)
        if "SubhaloFlag" in subhalos:
            valid &= np.asarray(subhalos["SubhaloFlag"], dtype=bool)

        positions = np.asarray(subhalos["SubhaloPos"], dtype=np.float32)[valid]
        if not np.isfinite(positions).all():
            raise ValueError(f"Catalogue contains non-finite positions: {path}")
        positions *= np.float32(length_factor)

    return box_size, positions


# sum of bounded masses in a group (halo) and group indices
def _group_mass_sums(group_number, total_mass):
    """Sum subhalo-bound masses for each group, ordered by group number."""
    _, group_index = np.unique(group_number, return_inverse=True) # index for each GrNr
    group_total_mass = np.bincount(group_index, weights=total_mass)
    return group_index, group_total_mass


def _save_figure(fig, output):
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight")


# COLORBAR STUFF ----------->
def _make_density_norm(densities, name):
    positive = [
        density[density > 0]
        for density in densities
        if np.any(density > 0)
    ]
    if not positive:
        raise ValueError(f"{name} has no positive column densities to plot")

    positive = np.concatenate(positive)
    vmin, vmax = np.percentile(positive, (20, 99.8))
    if vmax <= vmin:
        vmin, vmax = positive.min(), positive.max()
        if vmax <= vmin:
            vmax = np.nextafter(vmin, np.inf)
    return LogNorm(vmin=vmin, vmax=vmax)


def _dark_cold_colormap():
    cmap = LinearSegmentedColormap.from_list(
        "dark_cold",
        [
            "#030b1c",
            "#08294d",
            "#065a8e",
            "#008fb3",
            "#2ed3c0",
            "#a3e635",
            "#fff176",
        ],
    )
    cmap.set_bad("#02040a")
    cmap.set_under("#02040a")
    cmap.set_over("#fff176")
    return cmap
# <-------------


# ------------------- { PUBLIC FUNCTIONS } ---------------------


def plot_subhalo_column_density_comparison(
    data_dir="data", n_bins=512, output=None
):
    """Compare smoothed XY, XZ, and YZ densities with per-suite contrast scaling."""
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    data_dir = Path(data_dir)
    projections = ((0, 1), (0, 2), (1, 2))
    coordinates = ("x", "y", "z")
    densities_by_simulation = [] # (name, box_size, projections_for_simulation)

    for name, filename in _CATALOGUES.items():
        box_size, positions = _read_subhalo_positions(data_dir / filename)
        if len(positions) == 0:
            raise ValueError(f"{name} has no valid subhalo positions to plot")

        np.mod(positions, box_size, out=positions)
        projections_for_simulation = []
        for axis_x, axis_y in projections:
            counts, x_edges, y_edges = np.histogram2d(
                positions[:, axis_x],
                positions[:, axis_y],
                bins=n_bins,
                range=((0, box_size), (0, box_size)),
            )
            pixel_areas = np.diff(x_edges)[:, None] * np.diff(y_edges)[None, :]
            projections_for_simulation.append(
                (
                    gaussian_filter(counts, sigma=1.0, mode="wrap") # smoothing filter
                    / pixel_areas,
                    x_edges,
                    y_edges,
                )
            )
        densities_by_simulation.append(
            (name, box_size, projections_for_simulation)
        )
        del positions

    # cmap stuff
    norms = [
        _make_density_norm(
            [density for density, _, _ in projections_for_simulation], name
        )
        for name, _, projections_for_simulation in densities_by_simulation
    ]
    cmap = _dark_cold_colormap()

    fig, axs = plt.subplots(
        nrows=len(densities_by_simulation),
        ncols=len(projections),
        figsize=(14, 12),
        constrained_layout=True,
    )
    for row, ((name, box_size, projections_for_simulation), norm) in enumerate(
        zip(densities_by_simulation, norms)
    ):
        for column, ((axis_x, axis_y), (density, x_edges, y_edges)) in enumerate(
            zip(projections, projections_for_simulation)
        ):
            ax = axs[row, column]
            mesh = ax.pcolormesh(
                x_edges,
                y_edges,
                np.ma.masked_equal(density.T, 0),
                shading="auto",
                norm=norm,
                cmap=cmap,
            )
            ax.set_xlim(0, box_size)
            ax.set_ylim(0, box_size)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(f"${coordinates[axis_x]}$ [cMpc]")
            ax.set_ylabel(f"${coordinates[axis_y]}$ [cMpc]")
            ax.set_title(
                f"{name}: {coordinates[axis_x].upper()}"
                f"{coordinates[axis_y].upper()} plane"
            )

            if column == len(projections) - 1:
                fig.colorbar(
                    mesh,
                    ax=axs[row, :].tolist(),
                    label=rf"{name} column density [$\mathrm{{cMpc}}^{{-2}}$]",
                    extend="both",
                )
    _save_figure(fig, output)




def plot_stellar_mass_function(
    data_dir="data", output=None, min_stellar_mass=1e9, bin_width=0.2
):
    """Plot differential and cumulative z=0 stellar mass functions.

    The differential function is number density per dex per comoving Mpc^3;
    the cumulative function is n(>M_star). The default lower limit of 1e9 Msun
    is a conservative common comparison range, not a formal completeness
    limit for each simulation.
    """
    _validate_binning(min_stellar_mass, bin_width)

    catalogues = _read_catalogues(data_dir)
    lower_edge = np.log10(min_stellar_mass)
    selected_masses = {
        name: catalogue["stellar_mass"][catalogue["stellar_mass"] >= min_stellar_mass]
        for name, catalogue in catalogues.items()
    }
    nonempty_masses = [masses for masses in selected_masses.values() if len(masses)]
    if not nonempty_masses:
        raise ValueError("No subhalos meet the minimum stellar-mass threshold")

    maximum_log_mass = max(np.log10(masses).max() for masses in nonempty_masses) # used for bins
    n_bins = max(1, int(np.ceil((maximum_log_mass - lower_edge) / bin_width)))
    edges = lower_edge + np.arange(n_bins + 1) * bin_width
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, axs = plt.subplots(ncols=2, figsize=(12, 5))
    for name, catalogue in catalogues.items():
        selected_mass = selected_masses[name]

        # DIFFERENTIAL MASS FUNCTION

        counts, _ = np.histogram(np.log10(selected_mass), bins=edges)
        density = counts / (catalogue["volume"] * np.diff(edges))
        nonzero = counts > 0
        axs[0].plot(10**centers[nonzero], density[nonzero], "o-", label=name)

        # CUMULATIVE MASS FUNCTION

        sorted_mass = np.sort(selected_mass) # bottleneck
        cumulative_density = np.arange(len(sorted_mass), 0, -1) / catalogue["volume"]
        axs[1].step(
            sorted_mass,
            cumulative_density,
            where="post",
            label=name,
        )

    for ax in axs:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$M_\star\ [M_\odot]$")
        ax.legend()

    axs[0].set_ylabel(
        r"$dn/d\log_{10}(M_\star / M_\odot) [\mathrm{cMpc}^{-3}]$"
    )
    axs[0].set_title("Stellar mass function")
    axs[1].set_ylabel(r"$n(>M_\star)\ [\mathrm{cMpc}^{-3}]$")
    axs[1].set_title("Cumulative stellar mass function")
    fig.tight_layout()
    _save_figure(fig, output)


def plot_stellar_to_halo_mass_relation(
    data_dir="data", output=None, min_stellar_mass=1e7, min_halo_mass=1e9, bin_width=0.2
):
    """Compare group stellar-to-halo ratios using two stellar-mass definitions.

    Both panels use the sum of total bound masses of valid member subhalos as
    the group-mass proxy. The left sums all member-subhalo stellar masses; the
    right sums stellar masses within each member subhalo's catalogue-defined
    aperture. The group-mass proxy is not a FoF virial mass because diffuse
    and unassigned halo material is not included. The minimum stellar-mass cut
    is applied to the summed stellar mass in each panel. Secondary axes use
    the mean cosmic baryon fraction over the different simulations, f_b =
    Omega_b/Omega_m.
    """
    _validate_binning(min_stellar_mass, bin_width)

    catalogues = _read_catalogues(data_dir)
    mean_cosmic_baryon_fraction = float(
        np.mean([catalogue["cosmic_baryon_fraction"] for catalogue in catalogues.values()]
        )
    )
    edges = np.arange(np.log10(min_halo_mass), 15.0 + bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, axs = plt.subplots(ncols=2, figsize=(12, 5), sharex=True, sharey=True)
    for name, catalogue in catalogues.items():
        # per group (halo), calculate the sum of masses
        group_index, group_mass = _group_mass_sums(
            catalogue["group_number"],
            catalogue["total_mass"],
        )
        group_stellar_mass = np.bincount(
            group_index, weights=catalogue["stellar_mass"]
        )
        group_aperature_stellar_mass = np.bincount(
            group_index, weights=catalogue["aperture_stellar_mass"]
        )

        for ax, halo_mass, stellar_mass in (
            (axs[0], group_mass, group_stellar_mass),
            (axs[1], group_mass, group_aperature_stellar_mass)
        ):
            stellar_to_halo_ratio = np.full(len(halo_mass), np.nan)
            np.divide(
                stellar_mass,
                halo_mass,
                out=stellar_to_halo_ratio,
                where=np.isfinite(halo_mass) & (halo_mass > 0),
            )
            selected = (
                (halo_mass >= min_halo_mass)
                & (stellar_mass >= min_stellar_mass)
                & np.isfinite(stellar_to_halo_ratio)
                & (stellar_to_halo_ratio > 0)
            )
            log_halo_mass = np.log10(halo_mass[selected])
            log_ratio = np.log10(stellar_to_halo_ratio[selected])

            # median ratio per log mass bin (instead of mean)
            median_ratio = np.full(len(centers), np.nan)
            for index in range(len(centers)):
                in_bin = (log_halo_mass >= edges[index]) & (
                    log_halo_mass < edges[index + 1]
                )
                if np.count_nonzero(in_bin) >= 3:
                    median_ratio[index] = np.median(log_ratio[in_bin])

            occupied = np.isfinite(median_ratio)
            ax.plot(
                10**centers[occupied],
                10**median_ratio[occupied],
                "o-",
                label=name,
            )

    axs[0].set_title("Bounded stellar masses")
    axs[1].set_title("Aperture stellar masses")
    fig.suptitle("Stellar-to-halo mass relation")

    for ax in axs:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(
            r"$M_{\rm halo}\ [M_\odot]$"
        )
        ax.legend()

        yaxis2 = ax.secondary_yaxis(
            "right",
            functions=(
                lambda ratio: ratio / mean_cosmic_baryon_fraction,
                lambda efficiency: efficiency * mean_cosmic_baryon_fraction,
            ),
        )

    axs[0].set_ylabel(
        r"median stellar - halo mass $M_{\star}/M_{\rm halo}$"
    )
    yaxis2.set_ylabel(
        r"galaxy formation efficiency $\epsilon_\star=M_{\star}/"
        r"f_b M_{\rm halo}$"
    )

    fig.tight_layout()
    _save_figure(fig, output)
    print(f"mean f_b: {mean_cosmic_baryon_fraction}")


def plot_baryon_fraction(
    data_dir="data", output=None, min_halo_mass=1e10, bin_width=0.2
):
    """Compare group baryon fractions using bound and aperture masses.

    The left panel uses gas, stellar, and black-hole masses bound to member
    subhalos over their summed total bound mass. The right replaces only the
    baryonic numerator with the sum of those components inside each member
    subhalo's catalogue-defined aperture; it keeps the same group-mass
    denominator. Neither includes diffuse or unassigned group material. A
    dotted line marks the mean cosmic Omega_b/Omega_m across the simulations.
    """
    _validate_binning(min_halo_mass, bin_width)

    catalogues = _read_catalogues(data_dir)
    lower_edge = np.log10(min_halo_mass)
    edges = np.arange(lower_edge, 15.0 + bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, axs = plt.subplots(
        ncols=2, figsize=(12, 5), sharex=True, sharey=True
    )
    cosmic_fractions = []
    for name, catalogue in catalogues.items():
        group_index, group_mass = _group_mass_sums(
            catalogue["group_number"],
            catalogue["total_mass"],
        )
        baryon_mass = (
            catalogue["gas_mass"]
            + catalogue["stellar_mass"]
            + catalogue["black_hole_mass"]
        )
        group_baryon_mass = np.bincount(
            group_index, weights=baryon_mass
        )
        aperature_baryon_mass = (
            catalogue["aperture_gas_mass"]
            + catalogue["aperture_stellar_mass"]
            + catalogue["aperture_black_hole_mass"]
        )
        group_aperature_baryon_mass = np.bincount(
            group_index, weights=aperature_baryon_mass
        )

        for ax, halo_mass, halo_baryon_mass in (
            (axs[0], group_mass, group_baryon_mass),
            (axs[1], group_mass, group_aperature_baryon_mass)
        ):
            fraction = np.full(len(halo_mass), np.nan)
            np.divide(
                halo_baryon_mass,
                halo_mass,
                out=fraction,
                where=np.isfinite(halo_mass) & (halo_mass > 0),
            )
            selected = (
                (halo_mass >= min_halo_mass)
                & np.isfinite(fraction)
                & (fraction >= 0)
            )
            log_halo_mass = np.log10(halo_mass[selected])
            fraction = fraction[selected]

            median = np.full(len(centers), np.nan)
            lower = np.full(len(centers), np.nan)
            upper = np.full(len(centers), np.nan)
            for index in range(len(centers)):
                in_bin = (log_halo_mass >= edges[index]) & (
                    log_halo_mass < edges[index + 1]
                )
                if np.count_nonzero(in_bin) >= 5:
                    values = fraction[in_bin]
                    lower[index], median[index], upper[index] = np.percentile(
                        values, [16, 50, 84]
                    )

            occupied = np.isfinite(median)
            line, = ax.plot(
                10**centers[occupied], median[occupied], "o-", label=name
            )
            ax.fill_between(
                10**centers[occupied],
                lower[occupied],
                upper[occupied],
                color=line.get_color(),
                edgecolor=None,
                alpha=0.15,
            )
        cosmic_fractions.append(catalogue["cosmic_baryon_fraction"])

    mean_cosmic_fraction = float(np.mean(cosmic_fractions))

    axs[0].set_title("Bounded baryonic masses")
    axs[1].set_title("Aperture baryonic masses")
    fig.suptitle("Baryon fraction")

    for ax in axs:
        ax.axhline(
            mean_cosmic_fraction,
            color="black",
            linestyle="--",
            label=rf"$f_b = {mean_cosmic_fraction:.3f}$",
        )
        ax.set_xscale("log")
        ax.set_xlabel(
            r"$M_{\rm halo}\ [M_\odot]$"
        )

    axs[0].set_ylabel(
        r"median baryon fraction $M_b$ / $M_\mathrm{halo}$"
    )

    axs[1].legend(loc="center left")
    fig.tight_layout()
    _save_figure(fig, output)
