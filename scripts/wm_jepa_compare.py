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
def rj(n): p_ = os.path.join(R, "results", n); return json.load(open(p_))["hier"] if os.path.exists(p_) else None
def rj2(a, b): return rj(a) or rj(b)                                              # prefer the v2 roll (constructed frame also at the chunk's last step)
M_G8_pw = rj2("gridworld_hier_G8v2_run0_roll_pw0.3.json", "gridworld_hier_G8_roll_pw0.3_run0.json"); M_G8_nopw = rj2("gridworld_hier_G8v2_run0_roll_pw0.0.json", "gridworld_hier_G8_roll_pw0.0.json")   # MDLM + rollable dynamics head (Laws C/D)
M_G7_pw = rj("gridworld_hier_G7_roll_pw0.3.json"); M_G7_nopw = rj("gridworld_hier_G7_roll_pw0.0.json")          # same head trained outside the roll regime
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
names = ["JEPA\nlatente", "JEPA 2 niveles\nlatente", "JEPA plano\nlatente", "JEPA\nsonda argmax", "JEPA\nsonda E[BFS]", "MDLM base\nargmax", "MDLM F\nargmax", "MDLM E3\nE[BFS]", "MDLM +\ncabeza rodable"]
cols = [ORANGE] * 5 + [BLUE, GREEN, GREEN, RED]
vals0 = [J0["jepa_hier_latent"]["success"], J0["jepa_hier2_latent"]["success"], J0["jepa_flat_latent"]["success"], J0["jepa_hier_sym"]["success"], J0["jepa_hier_sym_exp"]["success"], 0.57, 0.70, 0.88, (M_G8_nopw or {}).get("success", 0) if M_G8_nopw else 0]
vals1 = [J1["jepa_hier_latent"]["success"], J1["jepa_hier2_latent"]["success"], J1["jepa_flat_latent"]["success"], J1["jepa_hier_sym"]["success"], J1["jepa_hier_sym_exp"]["success"],
         (M_base_arg_pw or M_base_exp_pw or {}).get("success", 0) if (M_base_arg_pw or M_base_exp_pw) else 0, (M_F_pw or {}).get("success", 0) if M_F_pw else 0, (M_E3_pw or {}).get("success", 0) if M_E3_pw else 0, (M_G8_pw or {}).get("success", 0) if M_G8_pw else 0]
for k, (vals, ttl) in enumerate(((vals0, "B · Planner original (costo = BFS del frame final)"), (vals1, "C · Planner con término de camino (empates resueltos: llegar temprano, no dar vueltas)"))):
    ax = fig.add_axes([0.08, (0.46 if k == 0 else 0.24), 0.86, 0.14])
    xs = range(len(names)); ax.bar(xs, [100 * v for v in vals], color=cols, width=0.7)
    for x, v in zip(xs, vals): ax.text(x, 100 * v + 2, f"{100 * v:.0f}" if (x < 8 or v > 0) else "–", ha="center", fontsize=8.5, weight="bold", color=INK)
    ax.axhline(100, color=GRAY, lw=0.8, ls="--"); ax.text(-0.45, 101, "oráculo 100 %", fontsize=7.5, color=GRAY, ha="left")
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
g8 = M_G8_pw or {}
fig.savefig(os.path.join(S, "hjepa_page-1.png"), dpi=int(os.environ.get("QC_DPI", 72)))
fig.text(0.05, 0.012, "MDLM + cabeza rodable: el backbone deja de decodificar tokens; z = estado oculto medio del frame + acción → celda del agente en t+1 (una pasada por paso, 5× menos forwards). Página 2: cómo se llegó y qué hay que verificar.", fontsize=8, color=RED, va="bottom")
pdf.savefig(fig)
# ======================= page 2: how the MDLM was made rollable, and the robustness caveats
fig = plt.figure(figsize=(8.27, 11.69))
header("Cómo el MDLM igualó al JEPA — y lo que costó verificarlo", "Tres lecturas del mismo backbone; gana la de JEPA: predecir el latente, no decodificar tokens.")
# --- schematic: three readouts
ax = fig.add_axes([0.05, 0.69, 0.9, 0.22]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
def node(x, y, w, h, txt, fc, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004", fc=fc, ec="#888", lw=0.8)); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK)
def arrow(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="#555"))
for i, (ttl, fc) in enumerate([("A · Decodificar tokens (E3)", "#e8f0e8"), ("B · Cabeza de solo lectura", "#eee9f5"), ("C · Cabeza rodable", "#fde9e9")]):
    x0 = 0.0 + i * 0.335
    ax.add_patch(Rectangle((x0, 0.0), 0.325, 1.0, fc=fc, ec="#bbb", lw=0.6))
    ax.text(x0 + 0.01, 0.98, ttl, fontsize=8.5, weight="bold", color=INK, va="top")
    rows = (["frames ≤ t visibles, resto MASK", "4 pasadas: destapar por confianza", "celda = argmax del token AGENTE", "", "99,8 % por paso · 5 fwd/paso"] if i == 0 else
            ["z = estado oculto medio del frame t", "cabeza MLP, backbone congelado", "solo lee lo que ya hay en z", "", "87 % por paso · z no codifica posición"] if i == 1 else
            ["z = estado oculto medio del frame t", "cabeza MLP + acción, backprop al backbone", "frame t+1 tapado COMPLETO al entrenar", "frame t+1 construido: muros fijos + agente predicho", "se vuelve a pasar · 100 %/paso · 1 fwd/paso"])
    for k, r_ in enumerate(rows):
        if r_: ax.text(x0 + 0.015, 0.89 - k * 0.075, "• " + r_, fontsize=7.2, color=INK, va="top")
    node(x0 + 0.015, 0.21, 0.12, 0.12, "frame t\n(visible)", "#ffffff"); node(x0 + 0.19, 0.21, 0.12, 0.12, "backbone\n1 pasada", "#ffffff")
    arrow(x0 + 0.135, 0.27, x0 + 0.19, 0.27)
    node(x0 + 0.09, 0.02, 0.17, 0.11, ("4 pasadas + argmax" if i == 0 else "MLP(z, acción) → 64 celdas"), "#ffffff", fs=7)
    arrow(x0 + 0.25, 0.21, x0 + 0.2, 0.13)
    ax.text(x0 + 0.015, 0.49, ("planner: " + ("86 %" if i == 0 else "64 %" if i == 1 else f"{100 * g8.get('success', 0):.0f} %") + "  ·  término de camino 0,3"), fontsize=7.5, weight="bold", color=(GREEN if i == 0 else "#6a4c93" if i == 1 else RED), va="top")
# --- ladder box
box(fig.add_axes([0.05, 0.455, 0.44, 0.215]), "La escalera (mismo backbone, mismo planner)",
    "· solo lectura, estado medio: 5 % — z no trae posición.\n"
    "· solo lectura, celda del agente: 15 %.\n"
    "· solo lectura, los 64 estados: 87 %.\n"
    "· cabeza con backprop, entrenada con frame t+1 al 50 % tapado: 97 % por paso → planner 64 %.\n"
    "· la misma, entrenada con frame t+1 tapado completo (el régimen exacto del rollout): 100 % por paso → planner 100 %, 6,4 pasos = BFS óptimo, 13/13 · 60/60 · 27/27.", fs=8)
box(fig.add_axes([0.52, 0.455, 0.43, 0.215]), "Las dos leyes (formal/PlannerLaws.lean)",
    "C · greedy_path_optimal: con acción 'quedarse' y distancia d al goal, todo chunk que minimice d(final) + w·Σ d(paso), w>0, empieza bajando d en 1 — para todo horizonte. Corolario: llega en d(s₀) pasos exactos. Con w=0 'ida–vuelta–ida' empata con 'ida–quedarse': el 44 % del oráculo.\n"
    "D · rollout_exact: un modelo exacto en cada transición imagina todo exacto ⇒ sus costos imaginados son los reales ⇒ la ley C le aplica al planner. La cabeza entrenada en su régimen cumple la hipótesis (320 transiciones, error 0); el decode de tokens no (2 %).", fs=8)
# --- robustness box
rec_txt = "· recetas MDLM por tokens (sin cabeza) re-entrenadas 6 veces: imaginación t+1..t+6 entre 0,82 y 0,997 — la corrida del 88 % fue el caso alto; la pérdida baja en dos cuencas (~0,07 y ~0,13 a los 2000 pasos) y eso decide la decodificación.\n"
rep_txt = "· cabeza rodable, 3 entrenamientos (original · otra semilla · misma semilla repetida): "
for nm in ("run0", "seed1", "rep0"):
    r_ = g8 if nm == "run0" else rj2(f"gridworld_hier_G8v2_{nm}_roll_pw0.3.json", f"gridworld_hier_G8_{nm}_roll_pw0.3.json")
    rep_txt += (f"{100 * r_['success']:.0f} % ({r_['by_bucket']['long(>=10)']} largo, {r_['mean_steps']} pasos)" if r_ else "en curso") + ("  ·  " if nm != "rep0" else ".\n")
for sd in (1, 2):
    r_ = rj(f"gridworld_hier_E3_seed{sd}_pw_exp.json")
    rep_txt += f"· E3 por tokens, re-entrenamiento semilla {sd}: " + (f"{100 * r_['success']:.0f} % ({r_['by_bucket']['long(>=10)']} largo, {r_['mean_steps']} pasos)" if r_ else "en curso") + ".\n"
rep_txt += rec_txt + "→ el MDLM por tokens, misma receta, mismo planner: 67–91 % según la corrida (original 86). La cabeza rodable no depende de esa cuenca.\n"
for sd in (1, 2):
    p_ = os.path.join(R, "results", f"gridworld_hier_jepa_hier2_seed{sd}_pw.json")
    if os.path.exists(p_):
        rj_ = json.load(open(p_)); v = rj_.get("jepa_hier_sym", {}); hi = rj_.get("heldout_imagination_L1") or []
        rep_txt += f"· JEPA re-entrenado, semilla {sd}: sonda+E[BFS] " + (f"{100 * v['success']:.0f} % ({v['by_bucket']['long(>=10)']} largo, {v['mean_steps']} pasos)" if v else "sin evaluar") + f" · imaginación t+1..t+4 {sum(hi) / len(hi):.3f}" + ".\n"
    else:
        rep_txt += f"· JEPA re-entrenado, semilla {sd}: en curso al cerrar este PDF.\n"
box(fig.add_axes([0.05, 0.165, 0.9, 0.275]), "Lo que hay que decir en voz baja: la varianza", rep_txt.rstrip("\n") + "\nRegla: todo número en este entorno se reporta con sus re-entrenamientos (100 configs cada uno).", fs=8, fc="#fff4e5", ec="#d9822b")
fig.text(0.05, 0.145, "\n".join(textwrap.wrap("Costo: la cabeza rodable hace 1 forward por paso imaginado (1500 forwards por decisión) contra 5 del decode (7500). Lo que se pierde: el modelo ya no genera el frame completo para planificar; sigue pudiendo hacerlo (el decode queda intacto en C) pero el planner no lo usa. En FourRoom los muros y el goal no se mueven, así que el frame construido es exacto y la única fuente de error es la cabeza — exactamente la hipótesis de la ley D.", 120)), fontsize=8, color=GRAY, va="top")
fig.text(0.05, 0.03, "\n".join(textwrap.wrap("Archivo: formal/PlannerLaws.lean (lake env lean: 0 errores, axiomas propext/Classical.choice/Quot.sound). Scripts: scripts/gridworld_hier.py (--dyn-head mean --dyn-joint --dyn-fullmask; --score dyn --dyn-roll).", 120)), fontsize=7.5, color=GRAY, va="top")
pdf.savefig(fig); pdf.close(); fig.savefig(os.path.join(S, "hjepa_page-2.png"), dpi=int(os.environ.get("QC_DPI", 72))); print("page ->", os.path.join(S, "mdlm_vs_hjepa.pdf"))
