"""MDLM vs H-JEPA on FourRoom, side by side: one page, three panels + the tie-break finding.
Reads results/gridworld_hier_jepa_hier2.json (original cost), results/gridworld_hier_jepa_hier2_pw.json (path term),
results/gridworld_hier_<tag>_pw_<score>.json (MDLM with path term). MDLM numbers without the path term come from the
100-config logs already reported (57 / 70 / 88 / 88 %)."""
import json, os, sys, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.backends.backend_pdf
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.environ.get("S", "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch")
J = lambda n: json.load(open(os.path.join(R, "results", n)))
J0 = J("gridworld_hier_jepa_hier2.json"); J1 = J("gridworld_hier_jepa_hier2_pw.json")
def mdlm_pw(tag, sc, fn):
    p = os.path.join(R, "results", f"gridworld_hier_{tag}_pw_{sc}.json"); return json.load(open(p))["hier"] if os.path.exists(p) else None
M_base_arg_pw = mdlm_pw("v4t", "argmax", None); M_base_exp_pw = mdlm_pw("v4t", "exp", None); M_F_pw = mdlm_pw("F_anneal_agentw10", "exp", None); M_E3_pw = mdlm_pw("E3_planner2v_anneal_agentw10", "exp", None)
GREEN, BLUE, ORANGE, RED, GRAY, INK = "#2f7d4f", "#2b5f8a", "#d9822b", "#b23a3a", "#6b6b6b", "#1f2a30"
fig = plt.figure(figsize=(8.27, 11.69)); pdf = matplotlib.backends.backend_pdf.PdfPages(os.path.join(S, "mdlm_vs_hjepa.pdf"))
def header(title, sub):
    fig.text(0.05, 0.965, "\n".join(textwrap.wrap(title, 60)), fontsize=13, weight="bold", va="top", color=INK)
    fig.text(0.05, 0.925, "\n".join(textwrap.wrap(sub, 95)), fontsize=9, va="top", color=GRAY)
def box(ax, title, body, fc="#fff8dc", ec="#c9a227", fs=9):
    ax.axis("off"); ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01", fc=fc, ec=ec, lw=1, transform=ax.transAxes))
    chars = max(20, int(100 * ax.get_position().width * (9.5 / fs)))
    y = 0.95
    if title: ax.text(0.04, y, title, fontsize=fs + 0.5, weight="bold", va="top", color=INK, transform=ax.transAxes); y -= 0.09
    for line in body.split("\n"):
        for w in (textwrap.wrap(line, chars) or [""]): ax.text(0.04, y, w, fontsize=fs, va="top", color=INK, transform=ax.transAxes, linespacing=1.3); y -= 0.075
def pct(b): return 100 * sum(int(x.split("/")[0]) for x in b.values()) / sum(int(x.split("/")[1]) for x in b.values())
header("MDLM vs H-JEPA en FourRoom — comparación directa", "Mismos datos (20K episodios), mismo backbone (4L d128, 0,9M), mismos 3000 pasos, misma estructura de planner (125 chunks → top 3 → 375 extensiones a t+6 → 1ª acción), 100 configuraciones, presupuesto 25.")
# ---- panel A: imagination accuracy vs horizon
axA = fig.add_axes([0.08, 0.72, 0.38, 0.13])
h = [1, 2, 3, 4]
axA.plot(h, [1.0] * 4, "o-", color=ORANGE, lw=2, ms=4, label="H-JEPA (predictor latente)")
axA.plot(h, [0.998, 0.998, 0.998, 0.996], "s-", color=GREEN, lw=2, ms=4, label="MDLM E3 (peso agente + planner2)")
axA.plot(h, [0.84, 0.76, 0.72, 0.67], "^-", color=BLUE, lw=2, ms=4, label="MDLM base")
axA.set_xticks(h); axA.set_xlabel("horizonte (frames)"); axA.set_ylabel("acierto celda del agente"); axA.set_ylim(0.6, 1.03); axA.grid(alpha=0.3)
axA.set_title("A · Precisión del simulador (held-out)", fontsize=10, weight="bold", loc="left"); axA.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.22))
# ---- panel B/C: planner bars
names = ["JEPA\nlatente", "JEPA 2 niveles\nlatente", "JEPA plano\nlatente", "JEPA\nsonda argmax", "JEPA\nsonda E[BFS]", "MDLM base\nargmax", "MDLM F\nargmax", "MDLM E3\nE[BFS]"]
cols = [ORANGE] * 5 + [BLUE, GREEN, GREEN]
vals0 = [J0["jepa_hier_latent"]["success"], J0["jepa_hier2_latent"]["success"], J0["jepa_flat_latent"]["success"], J0["jepa_hier_sym"]["success"], J0["jepa_hier_sym_exp"]["success"], 0.57, 0.70, 0.88]
vals1 = [J1["jepa_hier_latent"]["success"], J1["jepa_hier2_latent"]["success"], J1["jepa_flat_latent"]["success"], J1["jepa_hier_sym"]["success"], J1["jepa_hier_sym_exp"]["success"],
         (M_base_arg_pw or M_base_exp_pw or {}).get("success", 0) if (M_base_arg_pw or M_base_exp_pw) else 0, (M_F_pw or {}).get("success", 0) if M_F_pw else 0, (M_E3_pw or {}).get("success", 0) if M_E3_pw else 0]
for k, (vals, ttl) in enumerate(((vals0, "B · Planner original (costo = BFS del frame final)"), (vals1, "C · Planner con término de camino (empates resueltos: llegar temprano, no dar vueltas)"))):
    ax = fig.add_axes([0.08, (0.46 if k == 0 else 0.24), 0.86, 0.14])
    xs = range(len(names)); ax.bar(xs, [100 * v for v in vals], color=cols, width=0.7)
    for x, v in zip(xs, vals): ax.text(x, 100 * v + 2, f"{100 * v:.0f}", ha="center", fontsize=8.5, weight="bold", color=INK)
    ax.axhline(100, color=GRAY, lw=0.8, ls="--"); ax.text(len(names) - 0.5, 101, "oráculo 100 %", fontsize=7.5, color=GRAY, ha="right")
    ax.set_xticks(list(xs)); ax.set_xticklabels(names, fontsize=7.5); ax.set_ylim(0, 112); ax.set_ylabel("éxito (%)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(ttl, fontsize=10, weight="bold", loc="left")
# ---- text boxes
box(fig.add_axes([0.5, 0.66, 0.46, 0.22]), "Qué se comparó",
    f"H-JEPA: el backbone como encoder de UN frame → latente z; predictor MLP (z, acción) → z_{{t+1}} (nivel 1) y (z, 2 acciones) → z_{{t+2}} (nivel 2, un JEPA por nivel como en el paper). "
    f"Pérdida L2 en latente + EMA + VICReg. Dos lecturas del latente: ‖z−g‖² con g = latente del goal (la eq. 4 del paper) o una sonda lineal latente → celda → BFS (la misma lectura del MDLM).\n"
    f"MDLM: decodifica frames token a token (4 pasadas) y lee la celda del agente por argmax o por esperado.", fs=8.5)
box(fig.add_axes([0.05, 0.055, 0.9, 0.135]), "El hallazgo: el cuello estaba en el desempate, no en el modelo",
    "Con el simulador JEPA EXACTO (100 % de acierto por candidato a 3 y 6 pasos, verificado contra la dinámica real) el planner daba 44 %. "
    "Reemplazando el modelo por el oráculo daba el mismo 44 %: el techo era la selección. Un chunk 'arriba–abajo–izquierda' que llega al goal en 3 "
    "empata en BFS final con 'izquierda–quedarse–quedarse'; el argmin elige por índice, el agente ejecuta un paso en falso y oscila al lado del goal "
    "(11 de 17 fracasos terminaban a una celda). El término de camino Σ BFS(frame) resuelve los empates de forma pareja para los dos modelos: el oráculo pasa a 100 % en pasos óptimos.", fs=8.5)
fig.text(0.05, 0.045, "\n".join(textwrap.wrap("Lectura: el latente del JEPA codifica la posición perfectamente (sonda 100 %) pero su costo latente es plano lejos del goal (0/13 largo aun con empates resueltos); la jerarquía no cambia nada (33-34 % plano vs jerárquico). MDLM base argmax 57 → 76 % con el término de camino; E3 esperado 88 → 86 %: ya resolvía los empates por su cuenta.", 118)), fontsize=8, color=GRAY, va="top")
pdf.savefig(fig); pdf.close(); fig.savefig(os.path.join(S, "hjepa_page-1.png"), dpi=72); print("page ->", os.path.join(S, "mdlm_vs_hjepa.pdf"))
