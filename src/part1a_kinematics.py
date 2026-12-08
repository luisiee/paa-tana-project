"""Particle kinematics and spherical Jeans-model comparisons."""

import astropy.constants as const
import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
from galpy.orbit import Orbit
from galpy.potential import evaluateDensities, vcirc
from scipy.integrate import cumulative_trapezoid

from .part1a_profiles import (
    build_Einasto,
    circular_velocity,
    spherical_potential_plotter,
)


def integrate_orbits(pot, r0, f_vc, n_orbits=5, n_steps=1000, ro=8.0, vo=220.0, plot=True, output=None):
    """
    Integrates orbits in a spherical galpy potential and optionally plots them. Every orbit starts
    at radius r0 in the z = 0 plane with a purely tangential velocity f * v_c(r0).

    Parameters:

    pot : galpy.potential
          The spherical potential, e.g. pot_einasto from build_Einasto

    r0 : astropy Quantity
         Starting radius (kpc), should be inside the range covered by the particles.

    f_vc : sequence of float
           Tangential velocity of each orbit as a fraction of the circular velocity at r0.
           1.0 is a circular orbit. Smaller values give eccentric orbits for which r0 is the
           apocenter.

    n_orbits : float
               Integration time in units of the circular orbital period at r0

    n_steps : int
              Number of time steps

    ro, vo : float
             galpy's unit scales (kpc, km/s), must be the same as used for the potential

    plot : bool
           Whether to plot the orbits

    Returns:

    orbits : list of galpy.orbit.Orbit
             The integrated orbits, one for each value in f_vc

    ts : list of astropy Quantity
         The times (Gyr) at which each orbit was integrated

    """
    # Get the velocity at the starting point r0
    vc0 = vcirc(pot, r0).to(u.km / u.s)

    # Integrate for n_orbits circular periods at r0, standard formula for period in spherically
    # symmetric potential
    T = n_orbits * (2 * np.pi * r0 / vc0).to(u.Gyr)
    ts = np.linspace(0, T.to_value(), n_steps) * u.Gyr

    orbits = []
    for f in f_vc:
        # [R, vR, vT, z, vz, phi]: purely tangential velocity, in the z = 0 plane. galpy expects
        # the coordinates to be given in this order
        o = Orbit([r0, 0. * u.km / u.s, f * vc0, 0. * u.kpc, 0. * u.km / u.s, 0. * u.rad],
                  ro=ro, vo=vo)
        # Integrate orbit and append to the collection of orbits
        o.integrate(ts, pot)
        orbits.append(o)

    # Standard plotting, note that you need "normal" values for matplotlib to do its thing. We make
    # sure everything is in kpc and Gyr
    if plot:
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))

        for f, o in zip(f_vc, orbits):
            x = o.x(ts).to_value(u.kpc)
            y = o.y(ts).to_value(u.kpc)
            r = o.r(ts).to_value(u.kpc)

            axs[0].plot(x, y, label=rf"$v_t = {f:.2f}\,v_c$")
            axs[1].plot(ts.to_value(u.Gyr), r, label=rf"$v_t = {f:.2f}\,v_c$")

        axs[0].set(xlabel="x [kpc]", ylabel="y [kpc]", title="Orbits in the orbital plane", aspect="equal")
        axs[0].legend(loc="lower left", frameon=True)
        axs[1].set(xlabel="t [Gyr]", ylabel="r [kpc]", title="Radius as a function of time")
        axs[1].legend(loc="lower left", frameon=True)

        fig.tight_layout()
        if output is not None:
            fig.savefig(output)

    return orbits, [ts] * len(orbits)


def _velocity_anisotropy(sigma_r, sigma_t):
    """Return beta = 1 - sigma_t^2/sigma_r^2 where both dispersions are defined."""
    sigma_r_values = sigma_r.to_value(u.km / u.s)
    sigma_t_values = sigma_t.to_value(u.km / u.s)
    beta = np.full(sigma_r_values.shape, np.nan)
    valid = (
        np.isfinite(sigma_r_values)
        & np.isfinite(sigma_t_values)
        & (sigma_r_values > 0)
    )
    beta[valid] = 1 - (sigma_t_values[valid] / sigma_r_values[valid]) ** 2
    return beta


def velocity_dispersions(file, n_bins=20, plot=True, return_counts=False, output=None):
    """
    Measures the radial and tangential velocity dispersion of the DM particles as a function of
    radius, in logarithmic spherical shells around the center of the halo.

    The tangential dispersion is defined per component: sigma_t^2 = (sigma_theta^2 + sigma_phi^2) / 2,
    so that an isotropic halo has sigma_t = sigma_r.

    Parameters:

    file : .hdf5 file
           Data from the TNG simulation (one halo)

    rmin, rmax : float
                Inner and outer radii in kpc for fitting the Einasto density profile

    n_bins : int
             Number of logarithmic radial shells

    plot : bool
           Whether to plot the dispersions as a function of r

    Returns:

    r_mid : astropy Quantity
            Geometric center of each shell (kpc)

    sigma_r : astropy Quantity
              Radial velocity dispersion (km/s) in each shell

    sigma_t : astropy Quantity
              Tangential velocity dispersion (km/s) per component, in each shell

    """
    with h5py.File(file, "r") as f:
        hdr = dict(f["Header"].attrs)
        pos = f["PartType1/Coordinates"][:]
        vel = f["PartType1/Velocities"][:]

    # Same unit conventions as before. TNG velocities are stored as v * sqrt(a), with a the scale
    # factor (a = 1 at z = 0)
    h = hdr.get("HubbleParam", 1.0)
    a = hdr.get("Time", 1.0)
    L_unit = hdr.get("UnitLength_in_cm", 3.085678e21) * u.cm / h
    v_unit = hdr.get("UnitVelocity_in_cm_per_s", 1e5) * u.cm / u.s

    pos = pos * L_unit.to(u.kpc)
    vel = vel * np.sqrt(a) * v_unit.to(u.km / u.s)

    # Positions relative to the center, velocities relative to the bulk velocity of the halo
    # (all particles have the same mass)
    x = (pos - pos.mean(axis=0)).value
    v = (vel - vel.mean(axis=0)).value

    r = np.linalg.norm(x, axis=1)
    theta = np.arccos(x[:, 2] / r)
    phi = np.arctan2(x[:, 1], x[:, 0])

    # Spherical unit vectors at the position of each particle
    e_r = x / r[:, None]
    e_th = np.column_stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
    e_ph = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)])

    # Velocity components in spherical coordinates
    v_r = np.sum(v * e_r, axis=1)
    v_th = np.sum(v * e_th, axis=1)
    v_ph = np.sum(v * e_ph, axis=1)

    # Logarithmic shells, from the 100th particle (as before, inside that it is noise) to the outermost
    edges = np.geomspace(np.sort(r)[100], r.max(), n_bins + 1)
    shell = np.digitize(r, edges) - 1

    counts = np.zeros(n_bins, dtype=int)
    sigma_r = np.full(n_bins, np.nan)
    sigma_t = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = shell == i
        counts[i] = sel.sum()
        if sel.sum() < 2:
            continue
        # The standard deviation within a shell removes any mean streaming motion of the shell
        sigma_r[i] = v_r[sel].std()
        sigma_t[i] = np.sqrt((v_th[sel].var() + v_ph[sel].var()) / 2)

    r_mid = np.sqrt(edges[1:] * edges[:-1]) * u.kpc
    sigma_r = sigma_r * u.km / u.s
    sigma_t = sigma_t * u.km / u.s

    if plot:
        beta = _velocity_anisotropy(sigma_r, sigma_t)
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        axs[0].semilogx(
            r_mid.to_value(u.kpc),
            sigma_r.to_value(u.km / u.s),
            "o-",
            label=r"$\sigma_r$",
        )
        axs[0].semilogx(
            r_mid.to_value(u.kpc),
            sigma_t.to_value(u.km / u.s),
            "s-",
            label=r"$\sigma_t$",
        )
        axs[0].set_xlabel("r [kpc]")
        axs[0].set_ylabel("velocity dispersion [km/s]")
        axs[0].set_title("Particle velocity dispersions")
        axs[0].legend()

        axs[1].semilogx(
            r_mid.to_value(u.kpc),
            beta,
            "o-",
            color="C2",
            label=r"$\beta=1-\sigma_t^2/\sigma_r^2$",
        )
        axs[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
        axs[1].set_xlabel("r [kpc]")
        axs[1].set_ylabel(r"velocity anisotropy $\beta$")
        axs[1].set_title("Particle velocity anisotropy")
        axs[1].legend()

        fig.tight_layout()
        if output is not None:
            fig.savefig(output)

    if return_counts:
        return r_mid, sigma_r, sigma_t, edges * u.kpc, counts
    return r_mid, sigma_r, sigma_t


def _jeans_velocity_dispersions(potential, radii, beta_radii=None, beta_values=None):
    """Solve the spherical Jeans equation for a supplied anisotropy profile."""
    radii_kpc = radii.to_value(u.kpc)
    if (
        radii_kpc.ndim != 1
        or len(radii_kpc) == 0
        or not np.isfinite(radii_kpc).all()
        or (radii_kpc <= 0).any()
    ):
        raise ValueError("radii must be finite positive radii")

    if beta_values is None:
        beta_grid_fn = None
    else:
        beta_radii_kpc = beta_radii.to_value(u.kpc)
        beta_values = np.asarray(beta_values, dtype=np.float64)
        valid = (
            np.isfinite(beta_radii_kpc)
            & (beta_radii_kpc > 0)
            & np.isfinite(beta_values)
            & (beta_values < 1)
        )
        if not valid.any():
            raise ValueError("No physical finite particle anisotropy values to use")
        beta_radii_kpc = beta_radii_kpc[valid]
        beta_values = beta_values[valid]
        order = np.argsort(beta_radii_kpc)
        beta_radii_kpc = beta_radii_kpc[order]
        beta_values = beta_values[order]
        beta_grid_fn = lambda r: np.interp(
            np.log(r),
            np.log(beta_radii_kpc),
            beta_values,
            left=beta_values[0],
            right=beta_values[-1],
        )

    # Extend well beyond the particle data so the Einasto density is negligible
    # at the outer boundary of the Jeans integral.
    r_grid = np.geomspace(radii_kpc.min(), radii_kpc.max() * 1_000, 4096)
    if beta_grid_fn is None:
        beta_grid = np.zeros_like(r_grid)
    else:
        beta_grid = beta_grid_fn(r_grid)

    log_r = np.log(r_grid)
    log_integrating_factor = cumulative_trapezoid(
        2 * beta_grid, x=log_r, initial=0
    )
    log_integrating_factor -= log_integrating_factor.max()
    integrating_factor = np.exp(log_integrating_factor)

    r_grid_quantity = r_grid * u.kpc
    rho_grid = evaluateDensities(
        potential, r_grid_quantity, 0 * u.kpc, quantity=True
    ).to_value(u.Msun / u.kpc**3)
    vc_grid = circular_velocity(potential, r_grid_quantity).to_value(u.km / u.s)
    integrand = rho_grid * integrating_factor * vc_grid**2 / r_grid
    integral = -cumulative_trapezoid(
        integrand[::-1], x=r_grid[::-1], initial=0
    )[::-1]

    rho_at_radii = evaluateDensities(
        potential, radii, 0 * u.kpc, quantity=True
    ).to_value(u.Msun / u.kpc**3)
    factor_at_radii = np.interp(radii_kpc, r_grid, integrating_factor)
    integral_at_radii = np.interp(radii_kpc, r_grid, integral)
    sigma_r_squared = integral_at_radii / (rho_at_radii * factor_at_radii)
    sigma_r_model = np.sqrt(np.where(sigma_r_squared >= 0, sigma_r_squared, np.nan))

    if beta_grid_fn is None:
        beta_at_radii = np.zeros_like(radii_kpc)
    else:
        beta_at_radii = beta_grid_fn(radii_kpc)
    sigma_t_model = sigma_r_model * np.sqrt(1 - beta_at_radii)
    return sigma_r_model * u.km / u.s, sigma_t_model * u.km / u.s


def plot_velocity_dispersion_fits(file, n_bins=20, output=None, *, rmin, rmax):
    """Plot particle dispersions against isotropic and measured-anisotropy Jeans models.

    Returns the shell radii and the particle, isotropic-model, and anisotropic-model
    radial and tangential dispersions, all as astropy quantities.
    """
    r_mid, sigma_r, sigma_t = velocity_dispersions(
        file, n_bins=n_bins, plot=False
    )
    beta = _velocity_anisotropy(sigma_r, sigma_t)

    potential, _, _ = build_Einasto(file, rmin=rmin, rmax=rmax)
    sigma_r_isotropic, sigma_t_isotropic = _jeans_velocity_dispersions(
        potential, r_mid
    )
    sigma_r_anisotropic, sigma_t_anisotropic = _jeans_velocity_dispersions(
        potential, r_mid, beta_radii=r_mid, beta_values=beta
    )

    r_kpc = r_mid.to_value(u.kpc)
    fig, axs = plt.subplots(ncols=2, figsize=(10, 5))
    axs[0].semilogx(
        r_kpc,
        sigma_r.to_value(u.km / u.s),
        "o-",
        color="C0",
        label="particles",
    )
    axs[0].semilogx(
        r_kpc,
        sigma_r_isotropic.to_value(u.km / u.s),
        "--",
        color="C0",
        label=r"Einasto, $\beta=0$",
    )
    axs[0].semilogx(
        r_kpc,
        sigma_r_anisotropic.to_value(u.km / u.s),
        ":",
        color="C0",
        label=r"Einasto, measured $\beta$",
    )
    axs[0].set_xlabel("r [kpc]")
    axs[0].set_ylabel(r"$\sigma_r$ [km/s]")
    axs[0].set_title("Radial velocity dispersion")
    axs[0].legend()

    axs[1].semilogx(
        r_kpc,
        sigma_t.to_value(u.km / u.s),
        "s-",
        color="C1",
        label="particles",
    )
    axs[1].semilogx(
        r_kpc,
        sigma_t_isotropic.to_value(u.km / u.s),
        "--",
        color="C1",
        label=r"Einasto, $\beta=0$",
    )
    axs[1].semilogx(
        r_kpc,
        sigma_t_anisotropic.to_value(u.km / u.s),
        ":",
        color="C1",
        label=r"Einasto, measured $\beta$",
    )
    axs[1].set_xlabel("r [kpc]")
    axs[1].set_ylabel(r"$\sigma_t$ [km/s]")
    axs[1].set_title("Tangential velocity dispersion")
    axs[1].legend()

    fig.tight_layout()
    if output is not None:
        fig.savefig(output)

    return (
        r_mid,
        sigma_r,
        sigma_t,
        sigma_r_isotropic,
        sigma_t_isotropic,
        sigma_r_anisotropic,
        sigma_t_anisotropic,
    )


def tangential_velocity(file, n_bins=15, r_range=None):
    """
    Measures the full tangential velocity v_t of the DM particles as a function of radius, in
    logarithmic spherical shells. v_t is the speed perpendicular to the radial direction,
    v_t = sqrt(v_theta^2 + v_phi^2) = sqrt(|v|^2 - v_r^2).

    Parameters:

    file : .hdf5 file
           Data from the TNG simulation (one halo)

    n_bins : int
             Number of logarithmic radial shells

    Returns:

    r_mid : astropy Quantity
            Geometric center of each shell (kpc)

    vt_mean : astropy Quantity
              Mean tangential speed v_t in each shell (km/s)

    vt_rms : astropy Quantity
             Root-mean-square tangential speed in each shell (km/s), sqrt(<v_t^2>)

    """
    with h5py.File(file, "r") as f:
        hdr = dict(f["Header"].attrs)
        pos = f["PartType1/Coordinates"][:]
        vel = f["PartType1/Velocities"][:]

    # Same unit conventions as before. TNG velocities are stored as v * sqrt(a), with a the scale
    # factor (a = 1 at z = 0)
    h = hdr.get("HubbleParam", 1.0)
    a = hdr.get("Time", 1.0)
    L_unit = hdr.get("UnitLength_in_cm", 3.085678e21) * u.cm / h
    v_unit = hdr.get("UnitVelocity_in_cm_per_s", 1e5) * u.cm / u.s

    pos = pos * L_unit.to(u.kpc)
    vel = vel * np.sqrt(a) * v_unit.to(u.km / u.s)

    # Positions relative to the center, velocities relative to the bulk velocity of the halo
    # (all particles have the same mass)
    x = (pos - pos.mean(axis=0)).value
    v = (vel - vel.mean(axis=0)).value
    r = np.linalg.norm(x, axis=1)

    # Radial velocity: the projection of the velocity onto the radial direction
    e_r = x / r[:, None]
    v_r = np.sum(v * e_r, axis=1)

    # What remains of the speed after removing the radial part is perpendicular to the radius
    # (the maximum guards against tiny negative values from rounding errors)
    v_t = np.sqrt(np.maximum(np.sum(v**2, axis=1) - v_r**2, 0.))

    # Logarithmic shells, from the 100th particle (as before, inside that it is noise) to the outermost
    # if r_range specified: from r_range[0] to r_range[1]
    if r_range is None:
        edges = np.geomspace(np.sort(r)[100], r.max(), n_bins + 1)
    else:
        edges = np.geomspace(r_range[0].to_value(u.kpc), r_range[1].to_value(u.kpc), n_bins + 1)
    shell = np.digitize(r, edges) - 1

    vt_mean = np.full(n_bins, np.nan)
    vt_rms = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = shell == i
        if sel.sum() < 2:
            continue
        vt_mean[i] = v_t[sel].mean()
        vt_rms[i] = np.sqrt(np.mean(v_t[sel]**2))

    r_mid = np.sqrt(edges[1:] * edges[:-1]) * u.kpc
    return r_mid, vt_mean * u.km / u.s, vt_rms * u.km / u.s

def compare_rotation_curves(
    file, n_bins=15, plot=True, output=None, *, rmin, rmax
):
    """
    Plots the circular velocity v_c(r) of the halo from the Einasto model and from the enclosed mass,
    together with the tangential velocity v_t of the particles.

    1) directly from the fitted Einasto potential
    2) from the enclosed mass of the particles, v_c = sqrt(G M(<r) / r)
    3) the tangential velocity v_t of the particles (the speed perpendicular to the radial direction)

    Parameters:

    file : .hdf5 file
           Data from the TNG simulation (one halo)

    n_bins : int
             Number of logarithmic radial shells for the particle velocities

    rmin, rmax : float
                 Inner and outer radii in kpc for fitting the Einasto density profile

    plot : bool
           Whether to plot the curves

    Returns:

    (r, vc_model) : radii and circular velocity from the Einasto model
    (r_M, vc_mass) : radii and circular velocity from the enclosed mass
    (r_t, vt_mean, vt_rms) : shell centers, mean v_t and rms v_t of the particles
    all as astropy Quantities (kpc and km/s)

    """
    # 1) Directly from the model
    pot_einasto, _, r = build_Einasto(file, rmin=rmin, rmax=rmax)
    vc_model = circular_velocity(pot_einasto, r, plot=False)

    # 2) From the enclosed mass: v_c = sqrt(G M(<r) / r). The enclosed mass is the fourth output of
    # potential_plotter, on the same radius grid as the model
    _, r_M, _, M = spherical_potential_plotter(file, plot=False)
    vc_mass = np.sqrt(const.G * M / r_M).to(u.km / u.s)

    # 3) The tangential velocities of the particles
    r_t, vt_mean, vt_rms = tangential_velocity(file, n_bins=n_bins)

    if plot:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.semilogx(r.to_value(u.kpc), vc_model.to_value(u.km / u.s), label="fit - Einasto")
        ax.semilogx(r_M.to_value(u.kpc), vc_mass.to_value(u.km / u.s), "--",
                     label=r"data - enclosed mass")
        ax.semilogx(r_t.to_value(u.kpc), vt_mean.to_value(u.km / u.s), "o-",
                     label=r"data - mean $|v_t|$")
        ax.semilogx(r_t.to_value(u.kpc), vt_rms.to_value(u.km / u.s), "s-",
                     label=r"data - rms $v_t$")
        ax.set_xlabel("r [kpc]")
        ax.set_ylabel("velocity [km/s]")
        ax.set_title("Rotation curve")
        ax.legend()

        fig.tight_layout()
        if output is not None:
            fig.savefig(output)

    return (r, vc_model), (r_M, vc_mass), (r_t, vt_mean, vt_rms)
