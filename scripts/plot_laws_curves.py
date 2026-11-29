"""Comparative learning curves: v4 (t->AdaLN, 8 layers) vs v7 (Law A: no time path, 12 layers) vs v7 + exact ELBO (Law B).
Reads the 'val CE@t=0.5=... (step N)' and '[.. O N] loss=..' lines of the training logs (train_v5 / train_v7 protocol,
same data, seed 42, 20K steps, 655M tokens, 28.8M params) and writes docs/laws_v7_curves.png + results/laws_v7_curves.json.

Run with the matplotlib venv:  /home/schwabauer/.venvs/trading/bin/python scripts/plot_laws_curves.py
"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
RUNS = [  # tag, label, colour
    ("ts_train_mdlm", "v4 · 8 capas · camino t→AdaLN · pérdida media", "#8a8a8a"),
    ("ts_v7_notT",    "v7 · 12 capas · SIN camino t (Ley A) · pérdida media", "#5F9937"),
    ("ts_v7_elbo",    "v7 · 12 capas · SIN camino t (Ley A) · ELBO exacto T/k (Ley B, kernel Triton)", "#E27A8A"),
]
CREAM, DARKG, GREEN, ROSE, GREY, BLUE = "#F9F0E7", "#003E2D", "#5F9937", "#E27A8A", "#8a8a8a", "#3E7CB1"


def parse(path):
    val, train = [], []
    if not path.exists():
        return val, train
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"val CE@t=[\d.]+=(\d+\.\d+) PPL=[\d.]+ \(step (\d+[\d,]*)\)", line)
        if m:
            val.append((int(m.group(2).replace(",", "")), float(m.group(1))))
        m = re.search(r"\] loss=(\d+\.\d+) avg=([\d.]+) .* O([\d,]+)", line)
        if m:
            train.append((int(m.group(3).replace(",", "")), float(m.group(2))))
    return sorted(val), sorted(train)


def main():
    curves, trains = {}, {}
    for tag, _, _ in RUNS:
        v, t = parse(REPO / "results" / f"{tag}.log")
        if v:
            curves[tag] = v; trains[tag] = t
    if len(curves) < 2:
        sys.exit("need at least two runs with validation points")
    base = dict(curves["ts_train_mdlm"])
    fig = plt.figure(figsize=(16, 11), dpi=110, facecolor=CREAM)
    ax1 = fig.add_axes([0.07, 0.56, 0.90, 0.36]); ax2 = fig.add_axes([0.07, 0.08, 0.42, 0.36]); ax3 = fig.add_axes([0.56, 0.08, 0.41, 0.36])
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor(CREAM); ax.grid(alpha=0.25); ax.tick_params(colors=DARKG, labelsize=10)
        for sp in ax.spines.values():
            sp.set_color(GREY)
    fig.text(0.07, 0.955, "MDLM TinyStories — curvas de aprendizaje: leyes verificadas en Lean aplicadas al modelo", fontsize=19, color=DARKG, weight="bold")
    fig.text(0.07, 0.915, "mismo presupuesto en todos: 20K pasos · 655M tokens · 28.8M parámetros · semilla 42 · CE@0.5 en held-out (20×32 ventanas, semilla 1234) · menor es mejor",
             fontsize=11.5, color=DARKG)
    summary = {}
    for tag, label, col in RUNS:
        if tag not in curves:
            continue
        xs, ys = zip(*curves[tag])
        ax1.plot(xs, ys, color=col, lw=2.6, label=f"{label}   —  CE final {ys[-1]:.4f} (mejor {min(ys):.4f})")
        last_step = xs[-1]
        ax1.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=10, color=col, va="center")
        if tag != "ts_train_mdlm":
            bx = np.array(sorted(s for s in base if s <= last_step)); by = np.array([base[s] for s in bx])
            cy = np.interp(bx, xs, ys)
            ax2.plot(bx, cy - by, color=col, lw=2.4, label=f"{label.split(' · ')[0]} {'ELBO' if 'elbo' in tag else 'media'}  —  ΔCE final {cy[-1]-by[-1]:+.4f}")
        if trains[tag]:
            tx, ty = zip(*trains[tag])
            ty = np.array(tty := ty); k = 10
            smooth = np.convolve(ty, np.ones(k) / k, mode="valid")
            ax3.plot(tx[k - 1:], smooth, color=col, lw=2.0, label=f"{label.split(' · ')[0]} {'ELBO' if 'elbo' in tag else 'media'} (media móvil 1K pasos)")
        summary[tag] = {"final_step": int(xs[-1]), "final_ce": float(ys[-1]), "best_ce": float(min(ys)), "best_step": int(xs[int(np.argmin(ys))]),
                        "delta_vs_v4_final": float(ys[-1] - base.get(xs[-1], float("nan"))) if xs[-1] in base else None}
    ax1.set_xlabel("pasos de optimización", fontsize=12, color=DARKG); ax1.set_ylabel("CE @ t=0.5 (held-out)", fontsize=12, color=DARKG)
    ax1.set_title("A · validación: CE de denoising a t = 0.5", fontsize=13, color=DARKG, loc="left")
    ax1.legend(fontsize=10.5, loc="upper right", frameon=True, facecolor="white", edgecolor=GREEN)
    ax2.axhline(0, color=DARKG, lw=1.5, ls="--")
    ax2.set_xlabel("pasos de optimización", fontsize=12, color=DARKG); ax2.set_ylabel("ΔCE respecto de v4 (negativo = mejor que v4)", fontsize=11.5, color=DARKG)
    ax2.set_title("B · diferencia contra la línea base v4 (misma semilla, mismo paso)", fontsize=13, color=DARKG, loc="left")
    ax2.legend(fontsize=10, loc="lower left", frameon=True, facecolor="white", edgecolor=GREEN)
    ax3.set_xlabel("pasos de optimización", fontsize=12, color=DARKG); ax3.set_ylabel("pérdida de entrenamiento (media por 100 pasos, suavizada)", fontsize=11, color=DARKG)
    ax3.set_title("C · pérdida de entrenamiento (escala log: la Ley B repondera, la media no)", fontsize=13, color=DARKG, loc="left")
    ax3.set_yscale("log"); ax3.legend(fontsize=10, loc="upper right", frameon=True, facecolor="white", edgecolor=GREEN)
    out = REPO / "docs" / "laws_v7_curves.png"
    fig.savefig(out, dpi=110, facecolor=CREAM); plt.close(fig)
    json.dump(summary, open(REPO / "results" / "laws_v7_curves.json", "w"), indent=1)
    print(json.dumps(summary, indent=1)); print("->", out)


if __name__ == "__main__":
    main()
