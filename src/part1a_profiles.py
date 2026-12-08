"""Spherical halo profiles, fitted models, and circular velocities."""

import astropy.constants as const
import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
from galpy.potential import (
    EinastoPotential,
    PlummerPotential,
    TruncatedHernquistPotential,
    TruncatedNFWPotential,
    evaluateDensities,
    evaluatePotentials,
    interpSphericalPotential,
    vcirc,
)
from scipy.optimize import curve_fit


def spherical_potential_plotter(file, plot=True, output=None):
    """
    Builds a spherical potential from the DM particles in 'file' and plots the potential and density

    Parameters:

    file : .hdf5 file
            Data from the  TNG simulation (one halo)

    plot_potential : bool
                     Boolean that determines if the potential should be plotted

    plot_density : bool
                   Boolean that determines if the density should be plotted

    Returns:

    pot : galpy.potential
          The potential constructed from the data in 'file'

    rplot : astropy Quantity
            Radii (kpc) at which the density was evaluated

    rho : astropy Quantity
          Density (Msun/kpc^3) at those radii
    """
    # galpy's unit scales
    ro, vo = 8.0 * u.kpc, 220.0 * u.km / u.s

    # Open file, get particle positions and masses
    with h5py.File(file, "r") as f:
        hdr = dict(f["Header"].attrs)
        pos = f["PartType1/Coordinates"][:]
        m = np.full(len(pos), hdr["MassTable"][1])   # all DM particles have equal mass in TNG

    # Get hubble param and divide by it, convention in TNG
    h = hdr.get("HubbleParam", 1.0)
    L_unit = hdr.get("UnitLength_in_cm", 3.085678e21) * u.cm / h
    M_unit = hdr.get("UnitMass_in_g", 1.989e43) * u.g / h

    # Convert data to more conventional units
    pos = pos * L_unit.to(u.kpc)
    m = m * M_unit.to(u.Msun)

    # Calculate the center of all particles
    center = np.average(pos.value, axis=0, weights=m.value) * u.kpc
    # Calculate all radii w.r.t. center and sort them in increasing r
    r = np.linalg.norm((pos - center).value, axis=1) * u.kpc
    order = np.argsort(r)
    # The mass is the total enclosed mass
    r, M = r[order], np.cumsum(m[order])

    # Make a grid of radii, interpolate between radii in r and assign a mass to each gridpoint.
    # Only start at the 100th particle, starting from the 0th particle includes too much noise
    rgrid_phys = np.geomspace(r[100], r[-1], 200)
    Mgrid_phys = np.interp(rgrid_phys, r, M)

    # Radial force grid in physical units, with G from astropy: F = -G M / r^2  [(km/s)^2 / kpc]
    Fgrid_phys = (-const.G * Mgrid_phys / rgrid_phys**2).to(u.km**2 / u.s**2 / u.kpc)

    # Express rgrid and Fgrid in galpy's unit scales
    rgrid = (rgrid_phys / ro).decompose().value
    Fgrid = (Fgrid_phys / (vo**2 / ro)).decompose().value

    pot = interpSphericalPotential(
        rforce=lambda x: np.interp(x, rgrid, Fgrid),
        rgrid=rgrid, ro=ro.to_value(u.kpc), vo=vo.to_value(u.km / u.s))

    # Get the potentia at the grid points
    Phi = evaluatePotentials(pot, rgrid_phys, 0. * u.kpc, quantity=True)
    Phi = Phi.to(u.km**2 / u.s**2)
    # Shift so the outer edge matches a point mass, Phi = -G M_tot / r (zero at infinity)
    Phi = Phi - Phi[-1] + (-const.G * Mgrid_phys[-1] / rgrid_phys[-1]).to(u.km**2 / u.s**2)

    # Get the density at the grid points
    rho = evaluateDensities(pot, rgrid_phys, 0. * u.kpc, quantity=True)
    rho = rho.to(u.Msun / u.kpc**3)

    if plot:
        fig, axs = plt.subplots(ncols=2, figsize=(10, 5))
        axs[0].semilogx(rgrid_phys.value, Phi.value)
        axs[0].set_xlabel("r [kpc]")
        axs[0].set_ylabel(r"$\Phi$ [(km/s)$^2$]")
        axs[0].set_title("Potential")

        axs[1].loglog(rgrid_phys.value, rho.value)
        axs[1].set_xlabel("r [kpc]")
        axs[1].set_ylabel(r"$\rho$ [M$_\odot$ kpc$^{-3}$]")
        axs[1].set_title("Density profile from the galpy potential")

        fig.tight_layout()
        if output is not None:
            fig.savefig(output)

    return pot, rgrid_phys, rho, Mgrid_phys


def data_fitter(file, plot=True, output=None, rmin=None, rmax=None):
    """
    Takes the data from the simulation and fits 4 models: Einasto, Plummer and truncated NFW and
    Hernquist. Returns the fitted parameters and the rms deviation of the fit.

    Parameters:

    file : .hdf5 file
            Data from the  TNG simulation (one halo)

    plot : bool
           Boolean that determines if the results should be plotted

    rmin : float, optional
           Minimum radius in kpc to include in the fit

    rmax : float, optional
           Maximum radius in kpc to include in the fit

    Returns:

    results_params : dict
            The names of the fitted density models (keys) and the corresponding fitted parameters
            with their corresponding rms values (values)

    results_density : dict
            The names of the fitted density models (keys) and the corresponding model i.e. rho(r)
            (Msun/kpc^3) over the grid (values)

    r : astropy Quantity
            Radii (kpc) at which the density was evaluated

    """

    # Extract potential and density from the data
    _, r, rho, _ = spherical_potential_plotter(file, plot=False)

    # galpy's unit scales as plain numbers (kpc, km/s), only used to construct the fit models
    ro, vo = 8.0, 220.0

    # units to express results in, dimensionless unit needed for Einasto
    one = u.dimensionless_unscaled
    rho_unit = u.Msun / u.kpc**3

    # Density models: galpy potentials evaluated through their analytic density
    def plummer(r, amp, b):
        p = PlummerPotential(amp=amp, b=b, ro=ro, vo=vo)
        return evaluateDensities(p, r, 0. * u.kpc, quantity=True)

    def einasto(r, amp, rm2, n):
        p = EinastoPotential(amp=amp, rm2=rm2, n=float(n), ro=ro, vo=vo)
        return evaluateDensities(p, r, 0. * u.kpc, quantity=True)

    def nfw_trunc(r, amp, a, rc):
        p = TruncatedNFWPotential(amp=amp, a=a, rc=rc, ro=ro, vo=vo)
        return evaluateDensities(p, r, 0. * u.kpc, quantity=True)

    def hernquist_trunc(r, amp, a, rc):
        p = TruncatedHernquistPotential(amp=amp, a=a, rc=rc, ro=ro, vo=vo)
        return evaluateDensities(p, r, 0. * u.kpc, quantity=True)

    r_kpc = r.to_value(u.kpc)
    if rmin is not None and (
        not np.isfinite(rmin) or rmin <= 0
    ):
        raise ValueError("rmin must be a finite positive radius in kpc")
    if rmax is not None and (
        not np.isfinite(rmax) or rmax <= 0
    ):
        raise ValueError("rmax must be a finite positive radius in kpc")
    if (
        rmin is not None
        and rmax is not None
        and rmin >= rmax
    ):
        raise ValueError("rmin must be smaller than rmax")

    # Drop non-positive densities (the derivative of the interpolated force can be noisy),
    # since we fit in log space, and restrict to the requested radial interval.
    good = rho > 0 * rho_unit
    if rmin is not None:
        good &= r_kpc >= rmin
    if rmax is not None:
        good &= r_kpc <= rmax
    r_fit, rho_fit = r[good], rho[good]
    if len(r_fit) < 2:
        raise ValueError(
            "The selected fit range must contain at least two positive-density "
            "radial points"
        )

    # A function to perform a single fit, note that scipy doesn't take astropy units so the
    # variables of this function shouldn't have units (andd won't have them if scipy uses the
    # function)
    def fit(model, p0, units):
        """
        Fit in log space. This fits log(rho) as a function of r
        Parameters are log10 of their value in 'units', so they stay positive.
        """
        # This is the functin that's fitted, takes a model and takes log() of it.
        def log_model(r_val, *logp):
            # Reattach units to the parameters, what scipy puts into this function won't have units
            params = [10**lp * un for lp, un in zip(logp, units)]
            # Evaluate the log(model), the galpy model *does* need units so they're reattached
            return np.log10(model(r_val * u.kpc, *params).to_value(rho_unit))

        # Apply the scipy curve fit on the function that doesn't need units itself, returns
        # (fitted parameters, covariance). Note that .to_value is used because scipy doesn't take
        # units!
        popt, _ = curve_fit(
            log_model,
            r_fit.to_value(u.kpc),
            np.log10(rho_fit.to_value(rho_unit)),
            p0=np.log10([p.to_value(un) for p, un in zip(p0, units)]),
            maxfev=10000
        )
        # Return everything, undo the logarithm, reattach units
        return [10**p * un for p, un in zip(popt, units)]

    # Starting guesses from the data: scale radius a0 and density rho0 at the middle of the grid
    a0 = r_fit[len(r_fit) // 2]
    rho0 = rho_fit[len(r_fit) // 2]
    rc0 = r_fit[-1] / 2

    models = {
        # Plummer: rho(b) = 3 amp / (4 pi b^3) * 2^(-5/2)
        "Plummer":             (plummer,         [rho0 * 4 * np.pi * a0**3 / 3 * 2**2.5, a0],  [u.Msun, u.kpc]),
        # Einasto: rho(rm2) = amp, so amp ~ rho0 at rm2 ~ a0
        "Einasto":             (einasto,         [rho0, a0, 5 * one],                       [rho_unit, u.kpc, one]),
        # NFW: rho(a) = amp / (4 pi a^3) / 4
        "trunc NFW":       (nfw_trunc,       [4 * rho0 * 4 * np.pi * a0**3, a0, rc0],   [u.Msun, u.kpc, u.kpc]),
        # Hernquist: rho(a) = amp / (4 pi a^3) / 8
        "trunc Hernquist": (hernquist_trunc, [8 * rho0 * 4 * np.pi * a0**3, a0, rc0],   [u.Msun, u.kpc, u.kpc]),
    }

    # Fit every model first, keep the results
    results_density = {}
    results_params = {}
    for name, (model, p0, units) in models.items():
        params = fit(model, p0, units)
        rho_model = model(r, *params).to_value(rho_unit)

        # rms residual in log10 space, over the points used in the fit
        resid = (np.log10(model(r_fit, *params).to_value(rho_unit))
                 - np.log10(rho_fit.to_value(rho_unit)))
        rms = np.sqrt(np.mean(resid**2))

        results_params[name] = (params, rms)
        results_density[name] = (rho_model, rms)

    if plot:
        fig, axs = plt.subplots(ncols=2, figsize=(10, 5))

        # Keep the density panel focused on the data used in the fit.
        ymin = rho_fit.to_value(rho_unit).min() / 3
        ymax = rho_fit.to_value(rho_unit).max() * 3

        # Density profiles and squared log-density residuals.
        axs[0].loglog(r.value, rho.value, "k", lw=2, label="galpy density")
        model_lines = []
        for name, (rho_model, rms) in results_density.items():
            line, = axs[0].loglog(
                r.value,
                rho_model,
                "--",
                label=f"{name}",
            )
            model_lines.append(line)
            if name == "Plummer":
                continue
            model = models[name][0]
            params = results_params[name][0]
            fit_model_density = model(r_fit, *params).to_value(rho_unit)
            squared_log_residual = (
                np.log10(fit_model_density)
                - np.log10(rho_fit.to_value(rho_unit))
            ) ** 2
            axs[1].plot(
                r_fit.to_value(u.kpc),
                squared_log_residual,
                color=line.get_color(),
                linestyle="--",
                label=f"{name}: RMS = {rms:.3f} dex"
            )

        axs[0].set(
            xlabel="r [kpc]",
            ylabel=r"$\rho$ [M$_\odot$ kpc$^{-3}$]",
            title="Density fits",
        )
        axs[0].set_ylim(ymin, ymax)
        axs[1].set_xscale("log")
        axs[1].set(
            xlabel="r [kpc]",
            ylabel=r"$(\log_{10}\rho_\mathrm{model} - \log_{10}\rho_\mathrm{particle})^2$ [dex$^2$]",
            title="Squared residuals",
        )
        axs[0].legend()
        axs[1].legend()

        fig.tight_layout()
        if output is not None:
            fig.savefig(output)

    return results_params, results_density, r


def build_Einasto(file, rmin, rmax):
    """
    Takes the data from the simulation and constructs the Einasto model with the fitted parameters
    supplied by "data_fitter"

    Parameters:

    file : .hdf5 file
            Data from the  TNG simulation (one halo)

    Returns:

    pot_einasto : galpy.potential
            The galpy Einasto potential made with the fitted parameters returned by "data_fitter"

    rho_einasto : astropy Quantity
            The Einasto density profile (Msun/kpc^3) corresponding to the constructed Einasto
            potential

    r : astropy Quantity
            Radii (kpc) at which the density was evaluated

    """
    params, _, r = data_fitter(file, plot=False, rmin=rmin, rmax=rmax)

    # galpy's unit scales (kpc, km/s)
    ro, vo = 8.0, 220.0

    # Fitted Einasto parameters: amp (Msun/kpc^3), rm2 (kpc), n (dimensionless)
    (amp_e, rm2_e, n_e), _ = params["Einasto"]

    # Build the galpy potential from the fitted parameters
    pot_einasto = EinastoPotential(amp=amp_e, rm2=rm2_e, n=n_e.to_value(u.dimensionless_unscaled),
                                ro=ro, vo=vo)
    # Calculate the density from the potential
    rho_einasto = evaluateDensities(pot_einasto, r, 0. * u.kpc, quantity=True).to(u.Msun / u.kpc**3)

    return pot_einasto, rho_einasto, r


def circular_velocity(pot, r, plot=False):
    """
    Computes the circular velocity v_c(r) = sqrt(r |F_r|) = sqrt(G M(<r) / r) of a spherical galpy
    potential and optionally plots it as a function of r.

    Parameters:

    pot : galpy.potential
          The spherical potential: pot_einasto from build_Einasto

    r : astropy Quantity
        Radii (kpc) at which to evaluate v_c: the grid returned by build_Einasto

    plot : bool
           Whether to plot v_c as a function of r

    Returns:

    vc : astropy Quantity
         The circular velocity (km/s) at the radii in 'r'

    """
    # Get the circular velocity using galpy
    vc = vcirc(pot, r).to(u.km / u.s)

    # Standard plotting, vc as a function of radius
    if plot:
        plt.semilogx(r.to_value(u.kpc), vc.value)
        plt.xlabel("r [kpc]")
        plt.ylabel(r"$v_c$ [km/s]")
        plt.title("Circular velocity")
        plt.show()

    return vc
