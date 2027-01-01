"""
Model as it is against published measurements: insulation conductivity and wet corrosion rate.

Usage: python validation/measured/compare.py [figure.png]
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.constants import THETA_SAT, WATER_RHO
from src.electrochemistry import wall_loss_rate
from src.thermal_field import lambda_eff


def read(name):
    lines = (HERE / name).read_text(encoding="utf-8").splitlines()
    return list(csv.DictReader(ln for ln in lines if not ln.startswith("#")))


def theta_from_wet_mass_pct(w_pct, rho_dry):
    """Volume fraction of water from water mass / wet mass [%] and dry density [kg/m^3]."""
    return w_pct / (100.0 - w_pct) * rho_dry / WATER_RHO


def conductivity():
    rows = read("sinyavin2025_k_moisture.csv")
    for r in rows:
        r["theta"] = theta_from_wet_mass_pct(float(r["moisture_wt_pct"]), float(r["density_kg_m3"]))
        r["measured"] = float(r["lambda_W_mK"])
        r["model"] = lambda_eff(r["theta"], True)
        r["hot"] = float(r["T_C"]) > 50.0
    return rows


def corrosion():
    rows = read("cui_corrosion_rates.csv")
    for r in rows:
        # constant-wet model rate; a temperature cycle has no single value
        T = r["T_C"]
        r["measured"] = float(r["rate_mm_yr"])
        r["model"] = None if "/" in T else float(wall_loss_rate(float(T) + 273.15, THETA_SAT))
    return rows


def stats(rows):
    """n, mean, median, COV and factor-of-2 fraction of model/measured."""
    q = np.array([r["model"] / r["measured"] for r in rows])
    return {
        "n": len(q),
        "mean": q.mean(),
        "median": np.median(q),
        "cov": q.std(ddof=1) / q.mean(),
        "fac2": np.mean((q >= 0.5) & (q <= 2.0)),
    }


def show(label, rows):
    s = stats(rows)
    print(
        f"{label}: n={s['n']}, model/measured mean={s['mean']:.3f}, median={s['median']:.3f}, "
        f"COV={s['cov']:.2f}, within factor 2: {s['fac2']:.0%}"
    )


def main(out=HERE / "comparison.png"):
    k, c = conductivity(), corrosion()

    print("Thermal conductivity [W/m/K], Sinyavin 2025")
    print("sample  T_C   theta    measured  model  model/measured")
    for r in k:
        print(
            f"{r['sample']:6}{r['T_C']:>5}  {r['theta']:.4f}   {r['measured']:.3f}     "
            f"{r['model']:.3f}  {r['model'] / r['measured']:.2f}"
        )
    show("about 20 C", [r for r in k if not r["hot"]])
    show("about 85 C", [r for r in k if r["hot"]])
    show("all", k)

    print("\nWet corrosion rate [mm/yr], Yang & Liu 2022 and Hou et al. 2020")
    for r in c:
        model = "-" if r["model"] is None else f"{r['model']:.5f}"
        ratio = f"{r['model'] / r['measured']:.4f}" if r["compared"] == "yes" else "not compared"
        note = r["reason_if_not"]
        print(
            f"{r['source']:9}{r['case']:34}{r['T_C']:>6}  {r['measured']:.3f}  {model:>8}  {ratio} {note}"
        )
    show("compared rows", [r for r in c if r["compared"] == "yes"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    for hot, colour, label in ((False, "#4c80b0", "about 20 C"), (True, "#8c2318", "about 85 C")):
        for sample, mark in (("A", "o"), ("B", "s")):
            sel = [r for r in k if r["hot"] == hot and r["sample"] == sample]
            a.errorbar(
                [r["theta"] for r in sel],
                [r["measured"] for r in sel],
                [float(r["uncertainty_W_mK"]) for r in sel],
                fmt=mark,
                color=colour,
                capsize=3,
                label=f"measured, sample {sample}, {label}",
            )
    th = np.linspace(0.0, 0.015, 2)
    a.plot(th, [lambda_eff(t, True) for t in th], "k-", label="model (no temperature term)")
    a.set_xlabel("water volume fraction [-]")
    a.set_ylabel("conductivity [W/m/K]")
    a.set_title("Wet mineral wool conductivity")
    a.legend(fontsize=8)

    T = np.linspace(40.0, 100.0, 61)
    b.semilogy(T, wall_loss_rate(T + 273.15, np.full_like(T, THETA_SAT)), "k-", label="model, wet")
    for source, colour in (("yang2022", "#2e7d7b"), ("hou2020", "#8c2318")):
        for compared, face in (("yes", colour), ("no", "none")):
            sel = [
                r
                for r in c
                if r["source"] == source and r["compared"] == compared and r["model"] is not None
            ]
            b.semilogy(
                [float(r["T_C"]) for r in sel],
                [r["measured"] for r in sel],
                "o",
                color=colour,
                mfc=face,
                label=f"{source}, {'compared' if compared == 'yes' else 'not compared'}",
            )
    b.set_xlabel("temperature [C]")
    b.set_ylabel("corrosion rate [mm/yr]")
    b.set_title("Corrosion rate under wet mineral wool")
    b.set_ylim(top=100.0)  # headroom so the legend hides no point
    b.legend(fontsize=8, ncols=2, loc="upper center")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
