"""Optical depth at which each physics approximation best matches MURaM.

Each approximation of :class:`utils.physics_utils.ApproxInversions` gives one value per
pixel (WFA B_LOS in G, Doppler and MDI v_LOS in km/s, black-body T in K). This script
compares it with MURaM's own quantity at every log tau_500 node of the training grid,
over the training steps and with the training degradation (LSF, Hinode PSF), and reports
the RRMSE and Pearson correlation per node. The node with the lowest RRMSE is the one to
use as the physics term's ``*_target_logtau``.

The approximations come from PSF-blurred profiles, so by default the MURaM atmosphere is
blurred with the same PSF before the comparison: both sides have the same spatial
resolution and the sweep measures the formation height alone. ``--blur-truth 0`` compares
with the unblurred atmosphere, where the smoother upper layers are favoured simply for
being smooth.

Outputs (in ``--output-dir``): ``height_sweep.csv`` (one row per approximation and node),
``best_nodes.json`` (lowest-RRMSE and highest-correlation node per approximation) and
``height_sweep.png``.

Examples:
    Sweep the four training steps, every 4th pixel in x and y::

        python scripts/analysis/approx_height_sweep.py --steps 110 120 130 140 --stride 4
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path

import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.base_training import TrainingConfig, degrade_training_stokes, load_source_arrays  # noqa: E402
from utils.muram_data import StokesData, load_psf_on_muram_grid  # noqa: E402
from utils.analysis import compute_regression_metrics  # noqa: E402
from utils.physics_utils import ApproxInversions  # noqa: E402

# Approximation -> (MURaM quantity it estimates, label, unit, colour, marker).
APPROXIMATIONS = {
    "wfa": ("Bz", "WFA", "G", "#257de0", "o"),
    "doppler": ("Vz", "Doppler", "km/s", "#f47230", "s"),
    "mdi": ("Vz", "MDI", "km/s", "#00b894", "^"),
    "black_body": ("T", "Black body", "K", "#f2a600", "D"),
}


def step_maps(step: int, config: TrainingConfig, stride: int, blur_truth: bool = True) -> tuple[dict, dict]:
    """Approximation maps and MURaM truth of one step, on every ``stride``-th pixel in x and y.

    Args:
        step: MURaM step.
        config: Training configuration (degradation, line and black-body settings).
        stride: Pixel subsampling in each direction (1 uses every pixel).
        blur_truth: Blur MURaM's T, v_LOS and B_LOS at every node with the training PSF.

    Returns:
        ``(approx, truth)``: ``{name: (nx', ny')}`` maps in physical units, and
        ``{"Bz", "Vz", "T": (nx', ny', n_tau)}`` in G, km/s (v_LOS, + = redshift) and K.

    Examples:
        >>> approx, truth = step_maps(110, TrainingConfig(), stride=4)  # doctest: +SKIP
    """
    with contextlib.redirect_stdout(io.StringIO()):
        stokes, mhd = load_source_arrays(step, config)
        degrade_training_stokes(stokes, config)
    sel = (slice(None, None, stride), slice(None, None, stride))
    data = {k: np.asarray(stokes.data[k])[sel] for k in ("I", "V")}
    inv = ApproxInversions(data, stokes.wl, config.central_wavelength * u.Angstrom, config.lande_factor)
    with contextlib.redirect_stdout(io.StringIO()):
        approx = {
            "wfa": inv.compute_blos_wfa(wl_range=config.wl_range).to_value(u.G),
            "doppler": inv.compute_vlos_doppler(wl_range=config.wl_range).to_value(u.km / u.s),
            "mdi": inv.compute_vlos_mdi().to_value(u.km / u.s),
            "black_body": inv.compute_temperature_blackbody(
                cont_indices=config.temp_continuum_indices).to_value(u.K),
        }
    truth = {
        "Bz": mhd["Bz"].to_value(u.G),
        "Vz": mhd["Vz"].to_value(u.km / u.s),
        "T": mhd["T"].to_value(u.K),
    }
    if blur_truth:
        container = StokesData(".", step)
        container.data = truth
        with contextlib.redirect_stdout(io.StringIO()):
            container.apply_spatial_psf(load_psf_on_muram_grid(
                config.data_path / config.psf_path, config.psf_sampling_arcsec, config.pixel_km))
        truth = container.data
    return approx, {k: v[sel] for k, v in truth.items()}


def sweep(approx: dict, truth: dict, logtau: np.ndarray) -> list[dict]:
    """RRMSE and correlation of every approximation against its MURaM quantity at every node.

    Args:
        approx: ``{name: (n_pix,)}`` approximation values.
        truth: ``{quantity: (n_pix, n_tau)}`` MURaM values.
        logtau: The nodes, ``(n_tau,)``.

    Returns:
        One dict per (approximation, node) with ``approximation``, ``logtau``,
        ``n_points``, ``rrmse`` (dimensionless), ``corr`` and ``bias`` (approximation
        minus truth, in the quantity's unit).

    Examples:
        >>> rows = sweep({"wfa": np.array([1.0, 2.0])}, {"Bz": np.array([[1.0, 5.0], [2.0, 5.0]])},
        ...              np.array([-1.0, 0.0]))
        >>> [round(r["rrmse"], 3) for r in rows]
        [0.0, 0.707]
    """
    rows = []
    for name, values in approx.items():
        quantity = APPROXIMATIONS[name][0]
        for k, t in enumerate(logtau):
            m = compute_regression_metrics(truth[quantity][:, k], values)
            rows.append({"approximation": name, "logtau": round(float(t), 1), "n_points": m["n_points"],
                         "rrmse": m["rrmse"], "corr": m["corr"], "bias": m["bias"]})
    return rows


def best_nodes(rows: list[dict]) -> dict:
    """Lowest-RRMSE and highest-correlation node of each approximation.

    Args:
        rows: Output of :func:`sweep`.

    Returns:
        ``{name: {"min_rrmse": {...row}, "max_corr": {...row}}}``.

    Examples:
        >>> best_nodes([{"approximation": "wfa", "logtau": -1.0, "rrmse": 0.3, "corr": 0.9},
        ...             {"approximation": "wfa", "logtau": 0.0, "rrmse": 0.5, "corr": 0.95}])["wfa"]["min_rrmse"]["logtau"]
        -1.0
    """
    out = {}
    for name in dict.fromkeys(r["approximation"] for r in rows):
        mine = [r for r in rows if r["approximation"] == name]
        out[name] = {"min_rrmse": min(mine, key=lambda r: r["rrmse"]),
                     "max_corr": max(mine, key=lambda r: r["corr"])}
    return out


def plot(rows: list[dict], best: dict, path: Path) -> None:
    """RRMSE (left) and correlation (right) against log tau, one line per approximation, best node marked.

    Args:
        rows: Output of :func:`sweep`.
        best: Output of :func:`best_nodes`.
        path: Output PNG.

    Examples:
        >>> plot(rows, best_nodes(rows), Path("height_sweep.png"))  # doctest: +SKIP
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for name, (_, label, _, colour, marker) in APPROXIMATIONS.items():
        mine = [r for r in rows if r["approximation"] == name]
        if not mine:
            continue
        t = [r["logtau"] for r in mine]
        for ax, key, pick in ((axes[0], "rrmse", "min_rrmse"), (axes[1], "corr", "max_corr")):
            ax.plot(t, [r[key] for r in mine], color=colour, lw=2, marker=marker, ms=4, markevery=5, label=label)
            b = best[name][pick]
            ax.plot(b["logtau"], b[key], marker=marker, ms=10, color=colour, mec="white", mew=2, zorder=3)
    axes[0].set_ylabel("RRMSE (RMSE / mean |MURaM|)")
    axes[1].set_ylabel("Pearson correlation")
    for ax in axes:
        ax.set_xlabel(r"$\log\,\tau_{500}$")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_title("Lower is better (large marker: minimum)", fontsize=10)
    axes[1].set_title("Higher is better (large marker: maximum)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the sweep over the requested steps and write the CSV, JSON and figure.

    Examples:
        ::

            python scripts/analysis/approx_height_sweep.py --steps 110 120 130 140
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, nargs="+", default=[110, 120, 130, 140], help="training steps")
    p.add_argument("--stride", type=int, default=4, help="pixel subsampling in x and y (default 4)")
    p.add_argument("--spatial-psf", dest="spatial_psf", type=int, choices=[0, 1], default=1,
                   help="degrade the profiles with the Hinode PSF, as training does (default 1)")
    p.add_argument("--blur-truth", dest="blur_truth", type=int, choices=[0, 1], default=1,
                   help="blur the MURaM atmosphere with the training PSF before comparing (default 1)")
    p.add_argument("--output-dir", type=Path, default=ROOT / "output" / "approx_height_sweep")
    args = p.parse_args()

    config = TrainingConfig(spatial_psf=bool(args.spatial_psf),
                            checkpoint_dir=str(args.output_dir / "_ck"), log_dir=str(args.output_dir / "_lg"))
    logtau = config.get_logtau_values()
    approx_all = {name: [] for name in APPROXIMATIONS}
    truth_all = {"Bz": [], "Vz": [], "T": []}
    for step in args.steps:
        print(f"Step {step}...", flush=True)
        approx, truth = step_maps(step, config, args.stride, blur_truth=bool(args.blur_truth))
        for name, v in approx.items():
            approx_all[name].append(v.reshape(-1))
        for q, v in truth.items():
            truth_all[q].append(v.reshape(-1, v.shape[-1]))
    approx_all = {k: np.concatenate(v) for k, v in approx_all.items()}
    truth_all = {k: np.concatenate(v) for k, v in truth_all.items()}

    rows = sweep(approx_all, truth_all, logtau)
    best = best_nodes(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "height_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"steps": args.steps, "stride": args.stride, "spatial_psf": bool(args.spatial_psf),
            "blur_truth": bool(args.blur_truth),
            "central_wavelength_A": config.central_wavelength, "best": best}
    (args.output_dir / "best_nodes.json").write_text(json.dumps(meta, indent=2))
    plot(rows, best, args.output_dir / "height_sweep.png")

    for name, b in best.items():
        lo, hi = b["min_rrmse"], b["max_corr"]
        print(f"{APPROXIMATIONS[name][1]:>10}: min RRMSE {lo['rrmse']:.3f} at log tau {lo['logtau']:+.1f} "
              f"(r = {lo['corr']:.3f}); max r {hi['corr']:.3f} at log tau {hi['logtau']:+.1f}")
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
