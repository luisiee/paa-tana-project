import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

SIMS = {
    "TNG100": {"file": "data/TNG100cat.hdf5", "color": "tab:blue"},
    "EAGLE":  {"file": "data/EAGLEcat.hdf5",  "color": "tab:orange"},
    "SIMBA":  {"file": "data/SIMBAcat.hdf5",  "color": "tab:green"},
}

MSUN_G = 1.98841e33  # grams per solar mass


def get_mass_unit(f, name=""):
    """Msun per stored mass unit: stored masses are in UnitMass_in_g / h."""
    p = f["Parameters"].attrs
    mass_g = float(p["UnitMass_in_g"])
    h = float(p["HubbleParam"]) if "HubbleParam" in p \
        else float(f["Header"].attrs["HubbleParam"])
    unit = mass_g / MSUN_G / h
    return unit


def load_masses(cfg, name=""):
    """Stellar and BH mass in Msun."""
    with h5py.File(cfg["file"], "r") as f:
        unit = get_mass_unit(f, name)
        g = f["Subhalo"]
        # column 4 = stars, within twice the stellar half-mass radius
        mstar = g["SubhaloMassInRadType"][:, 4].astype(float) * unit
        mbh = g["SubhaloBHMass"][()].astype(float) * unit
        if "SubhaloFlag" in g:
            keep = g["SubhaloFlag"][()].astype(bool)
            mstar, mbh = mstar[keep], mbh[keep]
    return mstar, mbh


def binned_percentiles(x, y, width=0.25, min_count=10):
    """Cuts x axis into bins 0.25dex wide and get 16-84 percentiles"""
    edges = np.arange(x.min(), x.max() + width, width)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x < hi)
        if sel.sum() >= min_count:
            rows.append((0.5 * (lo + hi), *np.percentile(y[sel], [16, 50, 84])))
    return np.array(rows).T if rows else None


def plot_mbh_mstar(sims=SIMS, min_mstar=1e9, output=None):
    """Plot everything"""
    cmaps = {"TNG100": "Blues", "EAGLE": "Oranges", "SIMBA": "Greens"}
    fig, axes = plt.subplot_mosaic(
        [["TNG100", "EAGLE", "SIMBA"], ["all", "all", "all"]],
        figsize=(12, 10), height_ratios=[1, 1.4],
        sharex=True, sharey=True, layout="constrained")

    for name, cfg in sims.items():
        mstar, mbh = load_masses(cfg, name)
        good = (mstar >= min_mstar) & (mbh > 0)
        x, y = np.log10(mstar[good]), np.log10(mbh[good])
        slope, intercept = np.polyfit(x, y, 1)       # fit to every plotted galaxy
        print(f"   {good.sum()} plotted; fit: log M_BH = {slope:.2f} log M* "
              f"+ {intercept:.2f}")
        print(f"   {good.sum()} plotted; max log M* = {x.max():.2f}, "
              f"max log M_BH = {y.max():.2f}")
        ax = axes[name]

        ax.scatter(x, y, s=2, color=cfg["color"], alpha=0.15,
                   linewidths=0, rasterized=True)
        *_, image = ax.hist2d(x, y, bins=45, norm="log", cmin=3,
                              cmap=cmaps[name])
        cbar = fig.colorbar(image, ax=ax, location="top", label="galaxies per bin")
        cbar.ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 3.0)))
        cbar.ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        cbar.ax.minorticks_off()
        ax.set_title(name)

        stats = binned_percentiles(x, y)
        if stats is not None:
            xc, p16, p50, p84 = stats
            ax.plot(xc, p50, color="black", lw=2, marker="o", ms=4)
            axes["all"].plot(xc, p50, color=cfg["color"], lw=2.5,
            marker="o", ms=5, label=name)
            axes["all"].fill_between(xc, p16, p84, color=cfg["color"],
                                     alpha=0.2, lw=0)

    axes["all"].set_title("Median and 16-84th percentiles")
    axes["all"].legend(frameon=False)
    for ax in axes.values():
        ax.tick_params(direction="in", top=True, right=True, labelbottom=True)
    fig.supxlabel(r"$\log_{10}(M_\star/M_\odot)$")
    fig.supylabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
    if output:
        fig.savefig(output, dpi=300)
    plt.show()


def load_sfr(cfg, name="", min_ssfr=1e-11,
             sfr_key="SubhaloSFRinRad", star_key="SubhaloMassInRadType"):
    """Stellar mass [Msun] and SFR [Msun/yr] of all star-forming galaxies."""
    with h5py.File(cfg["file"], "r") as f:
        unit = get_mass_unit(f, name)
        g = f["Subhalo"]

        mstar = g[star_key][()]
        if mstar.ndim == 2:
            mstar = mstar[:, 4]                      # column 4 = stars
        mstar = mstar.astype(float) * unit
        sfr = g[sfr_key][()].astype(float)           # Msun/yr

        keep = np.ones(len(mstar), bool)
        if "SubhaloFlag" in g:
            keep &= g["SubhaloFlag"][()].astype(bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        ssfr = sfr / mstar                           # 1/yr
    sel = keep & (mstar > 0) & (sfr > 0) & (ssfr >= min_ssfr)
    print(f"   {keep.sum()} galaxies after flag selection, "
          f"{sel.sum()} star-forming (sSFR >= {min_ssfr:g}/yr)")
    return mstar[sel], sfr[sel]


def plot_sfr_mstar(sims=SIMS, min_mstar=1e9, min_ssfr=1e-11,
                   sfr_key="SubhaloSFRinRad", output=None):
    cmaps = {"TNG100": "Blues", "EAGLE": "Oranges", "SIMBA": "Greens"}
    fig, axes = plt.subplot_mosaic(
        [["TNG100", "EAGLE", "SIMBA"], ["all", "all", "all"]],
        figsize=(12, 10), height_ratios=[1, 1.4],
        sharex=True, sharey=True, layout="constrained")

    for name, cfg in sims.items():
        mstar, sfr = load_sfr(cfg, name, min_ssfr, sfr_key)
        good = mstar >= min_mstar
        x, y = np.log10(mstar[good]), np.log10(sfr[good])
        slope, intercept = np.polyfit(x, y, 1)       # fit to every plotted galaxy
        print(f"   {good.sum()} plotted; fit: log SFR = {slope:.2f} log M* "
              f"+ {intercept:.2f}")
        ax = axes[name]

        ax.scatter(x, y, s=2, color=cfg["color"], alpha=0.15,
                   linewidths=0, rasterized=True)
        *_, image = ax.hist2d(x, y, bins=45, norm="log", cmin=3,
                              cmap=cmaps[name])
        cbar = fig.colorbar(image, ax=ax, location="top", label="galaxies per bin")
        cbar.ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 3.0)))
        cbar.ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        cbar.ax.minorticks_off()
        if min_ssfr > 0:   # the star-forming cut as a line of constant sSFR
            xs = np.array([x.min(), x.max()])
            ax.plot(xs, np.log10(min_ssfr) + xs, ls="--", color="grey", lw=1,
            label=f"star-forming cut: sSFR = {min_ssfr:g} yr$^{{-1}}$")
            ax.legend(loc="upper left", frameon=False, fontsize=8)
        ax.set_title(name)

        stats = binned_percentiles(x, y)
        if stats is not None:
            xc, p16, p50, p84 = stats
            ax.plot(xc, p50, color="black", lw=2, marker="o", ms=4)
            axes["all"].plot(xc, p50, color=cfg["color"], lw=2.5,
                             marker="o", ms=5,
                             label=f"{name}")
            axes["all"].fill_between(xc, p16, p84, color=cfg["color"],
                                     alpha=0.2, lw=0)

    axes["all"].set_title("Median and 16-84th percentiles")
    axes["all"].legend(frameon=False)
    for ax in axes.values():
        ax.tick_params(direction="in", top=True, right=True, labelbottom=True)
    fig.supxlabel(r"$\log_{10}(M_\star/M_\odot)$")
    fig.supylabel(r"$\log_{10}({\rm SFR}/M_\odot\,{\rm yr^{-1}})$")
    if output:
        fig.savefig(output, dpi=300)
    plt.show()