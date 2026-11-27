"""
Generate 3 publication-grade 300-DPI figures for Paper 131:
  fig1_heisenberg_rzz_leakage_and_pauli_census.png
  fig2_multilayer_attenuation_and_purity_collapse.png
  fig3_readout_dominance_and_token_mixing_barrier.png
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CERT_DIR = ROOT / "certificates"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)

    # (a) Exact single-layer weight >= 3 leakage vs uniform R_zz angle gamma in [0, pi/2]
    g = np.linspace(0, math.pi / 2, 300)
    c2 = np.cos(g) ** 2
    s2 = np.sin(g) ** 2
    leak_2q_int = 1.0 - c2 * c2             # interior {X,Y}x{X,Y} -> weight 3 & 4
    leak_2q_bnd = 1.0 - c2                  # boundary {X,Y}x{X,Y} -> weight 3
    leak_1q_int = s2 * s2                   # interior {X,Y}_q -> weight 3
    leak_2q_mix = s2 * c2                   # interior {X,Y}Z / Z{X,Y} -> weight 3

    ax1.plot(g / math.pi, 100 * leak_2q_int, "-", color="#b91c1c", lw=2.0,
             label=r"Interior $\{X,Y\}_q \{X,Y\}_{q+1}$: $1-\cos^4\gamma$")
    ax1.plot(g / math.pi, 100 * leak_2q_bnd, "--", color="#ea580c", lw=1.6,
             label=r"Boundary $\{X,Y\}\{X,Y\}$: $\sin^2\gamma$")
    ax1.plot(g / math.pi, 100 * leak_1q_int, "-.", color="#1d4ed8", lw=1.8,
             label=r"Interior 1-qubit $\{X,Y\}_q$: $\sin^4\gamma$")
    ax1.plot(g / math.pi, 100 * leak_2q_mix, ":", color="#047857", lw=1.9,
             label=r"Interior $\{X,Y\}Z, Z\{X,Y\}$: $\sin^2\gamma\cos^2\gamma$")
    ax1.axvline(0.25, color="#64748b", ls=":", lw=1.0)
    ax1.annotate(r"$\gamma=\pi/4$ ($75\%$ lost!)", xy=(0.25, 75), xytext=(0.28, 56),
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
                 fontsize=8.0, color="#991b1b", bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5"))
    ax1.set_title(r"(a) Exact 1-Layer $R_{zz}(\gamma)$ Leakage into Weight $\geq 3$")
    ax1.set_xlabel(r"Entangler angle $\gamma / \pi$")
    ax1.set_ylabel("Leaked Hilbert-Schmidt norm (%)")
    ax1.set_ylim(-2, 106)
    ax1.grid(True, alpha=0.25, ls=":")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    # (b) Exact n_q = 8 open-chain uniform-random-angle leakage census across operator classes (cert08)
    c8 = json.loads((CERT_DIR / "cert08_nq8_uniform_random_leakage_census.json").read_text())
    cls_labels = ["$Z_q$, $ZZ$, bnd 1q\n& bnd mixed", "Int. 1q\n$\\{X,Y\\}_q$", "Int. mixed\n$XZ, ZX$", "Bnd. 2q\n$XX..YY$", "Int. 2q\n$XX..YY$"]
    cls_rates = [0.0, 25.0, 25.0, 50.0, 75.0]
    cls_counts = [23, 12, 24, 8, 20]
    cols = ["#94a3b8", "#3b82f6", "#059669", "#f59e0b", "#dc2626"]
    x = np.arange(len(cls_labels))
    bars = ax2.bar(x, cls_rates, color=cols, width=0.58, edgecolor="#1e293b", linewidth=0.7)
    for bar, r, cnt in zip(bars, cls_rates, cls_counts):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, r + 2.2,
                 f"{r:.0f}%\n({cnt} ops)", ha="center", va="bottom", fontsize=7.6)
    ax2.set_title(r"(b) $n_q=8$ Uniform-Random Census (87 Open-Chain Ops)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cls_labels, fontsize=7.8)
    ax2.set_ylabel("Expected 1-layer leakage (%)")
    ax2.set_ylim(0, 96)
    ax2.grid(True, axis="y", alpha=0.25, ls=":")
    ax2.annotate("Total leaked = $28 / 87$ ($32.2\\%$)\nin a single layer!",
                 xy=(4, 75), xytext=(0.45, 76),
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
                 fontsize=8.0, color="#7f1d1d", bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5"))

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig1_heisenberg_rzz_leakage_and_pauli_census.png", dpi=300)
    plt.close(fig)


def make_fig2():
    c9 = json.loads((CERT_DIR / "cert09_multilayer_attenuation_curves.json").read_text())
    c10 = json.loads((CERT_DIR / "cert10_entangled_vs_product_purity_collapse.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)

    ls = [0, 1, 2, 3, 4]
    style_map = [
        ("small_angle_c2_99_100", r"Small-angle ($\cos^2\gamma = 0.99$)", "#059669", "o-"),
        ("moderate_c2_3_4", r"Moderate ($\cos^2\gamma = 3/4$)", "#2563eb", "s--"),
        ("random_c2_1_2", r"Random / $\pi/4$ ($\cos^2\gamma = 1/2$)", "#d97706", "^-."),
        ("strong_c2_1_4", r"Strong ($\cos^2\gamma = 1/4$)", "#dc2626", "d:"),
    ]
    for key, lbl, col, sty in style_map:
        row = [r for r in c9["regimes"] if r["regime"] == key][0]
        vals = [100.0] + [100.0 * float(Fraction(s)) for s in row["L1_to_L4_survival"]]
        ax1.semilogy(ls, vals, sty, color=col, lw=1.8, ms=5.0, label=lbl)
    ax1.set_title(r"(a) Direct-Channel $\{X,Y\}\{X,Y\}$ Survival $(\cos^4\gamma)^L$")
    ax1.set_xlabel(r"Entangler layers $L$ (Qwen3-30B uses $L=4$)")
    ax1.set_ylabel("Unmixed transverse survival (%)")
    ax1.set_xticks(ls)
    ax1.set_ylim(1e-3, 150)
    ax1.grid(True, which="major", alpha=0.28, ls=":")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # (b) Exact 4-qubit 2-layer statevector purity collapse (cert10)
    regimes = ["Product State\n($\\gamma = 0$)", "Small Angle\n($u = 1/20$)", "Strong Entangler\n($u = 2/5$)"]
    p1q = [float(Fraction(c10["product_1q_purity"])),
           float(Fraction(c10["small_angle_u_1_20_1q_purity"])),
           float(Fraction(c10["strong_entangler_u_2_5_1q_purity"]))]
    p2q = [float(Fraction(c10["product_2q_energy"])),
           float(Fraction(c10["small_angle_u_1_20_2q_energy"])),
           float(Fraction(c10["strong_entangler_u_2_5_2q_energy"]))]
    x = np.arange(3)
    w = 0.34
    b1 = ax2.bar(x - w / 2, p1q, width=w, color="#1d4ed8", edgecolor="#1e293b", lw=0.7,
                 label=r"1-qubit Bloch purity $\sum_q \|\mathbf{r}_q\|_2^2$")
    b2 = ax2.bar(x + w / 2, p2q, width=w, color="#f59e0b", edgecolor="#1e293b", lw=0.7,
                 label=r"2-qubit local energy $\sum_{b} \langle P_b \rangle^2$")
    for bar, v in zip(list(b1) + list(b2), p1q + p2q):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_title(r"(b) Exact $n_q=4, L=2$ Statevector Local Signal Energy")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=8.0)
    ax2.set_ylabel("Total squared Pauli expectation")
    ax2.set_ylim(0, 5.1)
    ax2.grid(True, axis="y", alpha=0.25, ls=":")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig2_multilayer_attenuation_and_purity_collapse.png", dpi=300)
    plt.close(fig)


def make_fig3():
    c12 = json.loads((CERT_DIR / "cert12_readout_dominance_scaling.json").read_text())
    c11 = json.loads((CERT_DIR / "cert11_token_mixing_impossibility_barrier.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)

    # (a) Readout parameter dominance share vs head width d_h = 2*n_q*L (cert12)
    dhs = np.linspace(4, 132, 240)
    # Exact curve at L=4, k=32: share = dh^2 / (dh^2 + 7*dh - L + 1/k)
    curve = 100.0 * (dhs ** 2) / (dhs ** 2 + 7.0 * dhs - 4.0 + 1.0 / 32.0)
    ax1.plot(dhs, curve, "-", color="#1d4ed8", lw=1.9, label=r"Exact curve ($L{=}4, k{=}32$): $\frac{d_h^2}{d_h^2+7d_h-L+1/k}$")
    ax1.axhline(66.67, color="#64748b", ls="--", lw=1.1, label=r"Theorem 3(b) $2/3$ threshold ($d_h \geq 14$)")
    for row in c12["configs"]:
        sh = 100.0 * float(Fraction(row["readout_share"]))
        is_qwen = (row["n_q"] == 8 and row["L"] == 4)
        ax1.scatter([row["d_h"]], [sh], color="#dc2626" if is_qwen else "#1e3a8a",
                    s=60 if is_qwen else 28, zorder=5)
    ax1.annotate("Qwen3-30B ($d_h=64$)\n$131{,}072 / 145{,}281 = 90.22\\%$",
                 xy=(64, 90.22), xytext=(38, 52),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
                 fontsize=7.9, color="#991b1b", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.24", fc="#fef2f2", ec="#fca5a5"))
    ax1.set_title(r"(a) Classical Readout Parameter Dominance ($m = d_h$)")
    ax1.set_xlabel(r"Per-head feature width $d_h = 2 n_q L$")
    ax1.set_ylabel("Readout share of trainable params (%)")
    ax1.set_ylim(25, 102)
    ax1.grid(True, alpha=0.25, ls=":")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    # (b) Exact Token-Mixing Pythagorean Barrier vs causal attention weight w (cert11)
    ws = np.linspace(0, 1.0, 200)
    ax2.plot(ws, ws ** 2, "-", color="#b91c1c", lw=2.0,
             label=r"Irreducible position-wise MSE floor $\mathrm{Var}(F_t \mid x_t) = w^2$")
    ax2.fill_between(ws, 0, ws ** 2, color="#fecaca", alpha=0.32, label="Forbidden region for ANY position-wise map")
    w_pts = [float(Fraction(r["attn_weight_w"])) for r in c11["cases"]]
    v_pts = [float(Fraction(r["irreducible_positionwise_mse"])) for r in c11["cases"]]
    ax2.scatter(w_pts, v_pts, color="#7f1d1d", s=45, zorder=5, label="Exact rational certificates (Cert. 11)")
    ax2.set_title("(b) Position-Wise Token-Mixing Impossibility Barrier")
    ax2.set_xlabel(r"Cross-token attention weight $w$")
    ax2.set_ylabel(r"Minimum MSE $\inf_{g} \mathbb{E}\|F_t - g(x_t)\|_2^2$")
    ax2.set_ylim(-0.03, 1.08)
    ax2.grid(True, alpha=0.25, ls=":")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig3_readout_dominance_and_token_mixing_barrier.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("GENERATED_3_FIGURES_PAPER131")
