#!/usr/bin/env python3
"""H-JEPA vs MDLM+cabeza rodante vs MDLM tokens across the use cases (FourRoom tp05 / FourRoom tp35 / Push / Door).
Reads results/gridworld_hier_*.json produced by gridworld_hier.py (--score dyn --dyn-roll / --score exp) and gridworld_hier_jepa2.py,
writes a 2-page PDF (table + qualitative comparison; grouped bars + what is exact by construction). CPU only."""
import json, os, sys, glob, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "..", "docs", "mdlm_vs_hjepa_envs.pdf")
QC_DPI = int(os.environ.get("QC_DPI", "0"))

def rj(name):
    p = os.path.join(R, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None

def hier(d, key="hier"):
    if d is None or key not in d: return None
    h = d[key]; return dict(succ=100 * h["success"], steps=h["mean_steps"], opt=d.get("bfs_oracle_mean_steps"), fwd=h["fwd_per_step"], bucket=h.get("by_bucket", {}))

def jepa(name, key="jepa_hier_sym_exp"):
    d = rj(name)
    if d is None or key not in d: return None
    h = d[key]; return dict(succ=100 * h["success"], steps=h["mean_steps"], fwd=h["fwd_per_step"], imag=d.get("heldout_imagination_L1"), imag2=d.get("heldout_imagination_L2"), bucket=h.get("by_bucket", {}))

def last_acc(logname, key):
    p = os.path.join(R, logname + ".log")
    if not os.path.exists(p): return None
    v = None
    for line in open(p):
        if key in line:
            try: v = float(line.split(key)[-1].split()[0])
            except Exception: pass
    return v

ENVS = [("FourRoom tp05", "fourroom"), ("FourRoom tp35", "tp35"), ("Push", "push"), ("Door", "door")]
TAG = {"tp35": "tp35", "push": "push2v2", "door": "door4"}                # result-file tags of the FINAL runs (data v2 push / v3 door, harness fixes)
V1 = {"head": hier(rj("gridworld_hier_head_push_roll_pw0.3")), "jepa": jepa("gridworld_hier_jepa_push_pw"),
      "head_push2_rollbug": hier(rj("gridworld_hier_head_push2_roll_pw0.3")), "door_v1": hier(rj("gridworld_hier_head_door_roll_pw0.3")), "door_v2": hier(rj("gridworld_hier_head_door2_roll_pw0.3")), "door_v3": hier(rj("gridworld_hier_head_door3_roll_pw0.3")), "jepa_door_v2": jepa("gridworld_hier_jepa_door2_pw"), "tok_door_v1": hier(rj("gridworld_hier_E3_door_pw_exp")), "tok_door_v2": hier(rj("gridworld_hier_E3_door2_pw_exp"))}   # earlier data/harness versions: the measured lessons
M = {}   # M[method][env] = dict
M["head"] = {"fourroom": hier(rj("gridworld_hier_G8v2_run0_roll_pw0.3")), "tp35": hier(rj("gridworld_hier_head_tp35_roll_pw0.3")),
             "push": hier(rj("gridworld_hier_head_push2v2_roll_pw0.3")), "door": hier(rj("gridworld_hier_head_door4_roll_pw0.3"))}
M["jepa"] = {"fourroom": jepa("gridworld_hier_jepa_hier2_seed1_pw"), "tp35": jepa("gridworld_hier_jepa_tp35_pw"),
             "push": jepa("gridworld_hier_jepa_push2v2_sym", "jepa_hier_sym"), "door": jepa("gridworld_hier_jepa_door4_pw")}
e3_f = [hier(rj(n)) for n in ("gridworld_hier_E3_planner2v_anneal_agentw10_pw_exp", "gridworld_hier_E3_seed1_pw_exp", "gridworld_hier_E3_seed2_pw_exp")]
M["tok"] = {"fourroom": dict(succ=None, rng=[x["succ"] for x in e3_f if x], steps=sum(x["steps"] for x in e3_f if x) / max(1, len([x for x in e3_f if x])), opt=6.4, fwd=7500.0, bucket={}) if any(e3_f) else None,
            "tp35": hier(rj("gridworld_hier_E3_tp35_pw_exp")), "push": hier(rj("gridworld_hier_E3_push2_pw_exp")), "door": hier(rj("gridworld_hier_E3_door4_pw_exp"))}
M["pred"] = {"fourroom": jepa("gridworld_hier_mdlm_pred3_G8"), "tp35": jepa("gridworld_hier_mdlm_pred3_tp35"), "push": jepa("gridworld_hier_mdlm_pred3_push2", "jepa_hier_sym"), "door": jepa("gridworld_hier_mdlm_pred3_door4")}   # MDLM backbone FROZEN + JEPA-style latent predictor (gridworld_hier_mdlm_pred.py, --ctx 3); push: argmax readout (0 % with E[costo])
M["pred"]["push"]["e_cost"] = jepa("gridworld_hier_mdlm_pred3_push2", "jepa_hier_sym_exp")["succ"] if M["pred"]["push"] else None
ACC = {"head": {"fourroom": last_acc("gridworld_hier_G8_seed1", "head-acc")}, "jepa": {}, "tok": {}}
ACC["head"]["push"] = last_acc("gridworld_hier_head_push2_train", "head-acc"); ACC["head"]["door"] = last_acc("gridworld_hier_head_door4_train", "head-acc"); ACC["head"]["tp35"] = 1.0   # measured post hoc with the saved checkpoint (the train log was overwritten by a killed re-run): 600/600 steps from the closed-loop context regime, 65/150 states with a distractor (scratch/diag_tp35_acc.py)
ACC["pred"] = {}
for _, t in ENVS:                       # JEPA: held-out imagination accuracy at 1 step (probe argmax on the predicted latent), from the eval JSON
    d = M["jepa"].get(t); ACC["jepa"][t] = (d["imag"][0] if d and d.get("imag") else None)
    d = M["pred"].get(t); ACC["pred"][t] = (d["imag"][0] if d and d.get("imag") else None)

def cell(m, env):
    d = M[m].get(env)
    if d is None: return "—"
    if d.get("rng"): return f"{min(d['rng']):.0f}–{max(d['rng']):.0f} %\n({d['steps']:.1f} pasos)"
    return f"{d['succ']:.0f} %\n({d['steps']:.1f} pasos)"

# ------------------------------------------------------------------ page 1: table + qualitative comparison
fig = plt.figure(figsize=(16.5, 11.7))
fig.text(0.5, 0.965, "H-JEPA vs MDLM + cabeza rodante vs MDLM congelado + predictor latente vs MDLM por tokens — en los casos de uso de H-JEPA", ha="center", fontsize=16, weight="bold")
fig.text(0.5, 0.935, "Mismo planner (jerárquico 3+3, k=3, término de camino 0,3), 100 configs por entorno, mismo presupuesto. Pasos óptimos = distancia exacta (BFS; Push: BFS en el espacio conjunto agente+caja; Door: BFS pasando por la llave).",
         ha="center", fontsize=9.5, color="#444")
ax = fig.add_axes([0.03, 0.50, 0.60, 0.40]); ax.axis("off")
rows = ["H-JEPA (sonda + pw 0,3)", "MDLM + cabeza rodante (roll)", "MDLM congelado + predictor latente", "MDLM tokens (decode)"]
cols = ["Método"] + [n for n, _ in ENVS]
tbl = []
for i, r in enumerate(rows):
    tbl.append([r] + [cell(["jepa", "head", "pred", "tok"][i], e) for e in ("fourroom", "tp35", "push", "door")])
t = ax.table(cellText=tbl, colLabels=cols, loc="center", cellLoc="center", colWidths=[0.28, 0.18, 0.18, 0.18, 0.18])
t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 2.0)
for (r, c), cl in t.get_celld().items():
    cl.set_edgecolor("#bbb")
    if r == 0: cl.set_facecolor("#003E2D"); cl.set_text_props(color="white", weight="bold")
    elif c == 0: cl.set_text_props(ha="left"); cl.set_facecolor("#f3f3f3")
ax.set_title("Éxito (pasos medios) por entorno — MDLM tokens en FourRoom tp05: rango de 3 re-entrenamientos", fontsize=10.5, pad=14)
# optimal steps per env (from any available method)
opts = []
for n, e in ENVS:
    o = next((M[m][e]["opt"] for m in ("head", "jepa", "tok") if M[m].get(e) and M[m][e].get("opt")), None)
    if o is None and M["pred"].get(e): o = None
    opts.append(f"{o:.1f}" if o else "—")
fig.text(0.05, 0.495, "Pasos óptimos (distancia exacta):  " + "   ·   ".join(f"{n} {o}" for (n, _), o in zip(ENVS, opts)), fontsize=9.5, color="#003E2D")

ax2 = fig.add_axes([0.65, 0.50, 0.33, 0.40]); ax2.axis("off")
qual = [["", "H-JEPA", "MDLM + cabeza", "MDLM tokens"],
        ["Predice", "latente z (1 nivel)", "celda(s) t+1 desde\nel estado oculto", "64 tokens de t+1\n(4 rondas AR)"],
        ["Lectura por paso", "sonda → celda", "cabeza → celda", "decode → frame"],
        ["Forwards / decisión", "10 (E+P por chunk)", "1500", "7500"],
        ["Parámetros", "E 0.96M + P 0.8M", "backbone 0.9M\n+ cabeza", "backbone 0.9M"],
        ["Exacto por constr.", "nada (predictor\naprendido)", "muros, objetivo,\nllave/puerta", "nada"],
        ["Depende de decode", "no", "no (roll)", "sí"],
        ["Varianza entre runs", "baja (3 semillas\n100 % FourRoom)", "baja (3 × 100 %)", "alta (67–91 %)"]]
t2 = ax2.table(cellText=qual[1:], colLabels=qual[0], loc="center", cellLoc="center", colWidths=[0.30, 0.23, 0.24, 0.23])
t2.auto_set_font_size(False); t2.set_fontsize(8.4); t2.scale(1, 2.1)
for (r, c), cl in t2.get_celld().items():
    cl.set_edgecolor("#bbb")
    if r == 0: cl.set_facecolor("#003E2D"); cl.set_text_props(color="white", weight="bold")
    elif c == 0: cl.set_text_props(ha="left", weight="bold"); cl.set_facecolor("#f3f3f3")
ax2.set_title("Comparación cualitativa", fontsize=11, pad=14)

# lower half: per-env bars
methods = [("jepa", "H-JEPA", "#5F9937"), ("head", "MDLM+cabeza", "#003E2D"), ("pred", "MDLM+pred.", "#2A6F9E"), ("tok", "tokens", "#C58B2A")]
for i, (n, e) in enumerate(ENVS):
    a = fig.add_axes([0.04 + i * 0.24, 0.07, 0.21, 0.33])
    vals, labels, colors = [], [], []
    for m, lab, col in methods:
        d = M[m].get(e)
        if d is None: continue
        if d.get("rng"): vals += [min(d["rng"]), max(d["rng"])]; labels += [lab + " mín", lab + " máx"]; colors += [col, col]
        else: vals.append(d["succ"]); labels.append(lab); colors.append(col)
    a.bar(range(len(vals)), vals, color=colors)
    for j, v in enumerate(vals): a.text(j, v + 2, f"{v:.0f} %", ha="center", fontsize=9, weight="bold")
    o = opts[i]
    a.set_ylim(0, 112); a.set_xticks(range(len(labels))); a.set_xticklabels(labels, fontsize=7.5)
    a.set_ylabel("éxito %"); a.set_title(f"{n}   (óptimo {o} pasos)", fontsize=10.5, weight="bold"); a.grid(axis="y", alpha=0.3)
    accs = [f"cabeza {100*ACC['head'][e]:.1f} %/paso" if ACC["head"].get(e) else "", f"JEPA {100*ACC['jepa'][e]:.1f} %/paso (held-out)" if ACC["jepa"].get(e) else "", f"MDLM+pred. {100*ACC['pred'][e]:.1f} %/paso" if ACC["pred"].get(e) else ""]
    a.text(0.02, 0.95, " · ".join(x for x in accs if x), transform=a.transAxes, fontsize=8, color="#555")
fig.text(0.5, 0.012, textwrap.fill("Exactitud de la imaginación a 1 paso (en cada panel): cabeza = última época de entrenamiento (Push: agente+caja promediados); JEPA y MDLM+pred. = sonda lineal sobre el latente predicho en episodios held-out (solo agente). MDLM+pred. = el backbone del MDLM congelado + predictor latente entrenado encima (10 forwards por decisión; Push: lectura argmax). MDLM tokens = la receta E3 re-entrenada; en FourRoom tp05 se muestran las 3 corridas (rango 67–91 %). Push y Door: datos de entrenamiento v2 / v4 y harness corregido (página 2).", 190),
         ha="center", va="bottom", fontsize=8.2, color="#666")
if QC_DPI: fig.savefig(OUT.replace(".pdf", "_p1.png"), dpi=QC_DPI)

# ------------------------------------------------------------------ page 2: what is exact by construction + honest limits
def pct(d): return "—" if d is None else (f"{min(d['rng']):.0f}–{max(d['rng']):.0f} %" if d.get("rng") else f"{d['succ']:.0f} %")
fig2 = plt.figure(figsize=(16.5, 11.7))
fig2.text(0.5, 0.955, "Qué aprende cada modelo, qué se le da por construcción, y lo que costó llegar a los números", ha="center", fontsize=16, weight="bold")
H, J, K = M["head"], M["jepa"], M["tok"]
boxes = [
    ("H-JEPA (sonda + E[BFS] o argmax + pw 0,3)", "#5F9937", [
        f"Predice el latente z de t+1 desde (z, acción); una sonda LINEAL lee la celda del agente ({'y de la caja' if True else ''}) desde z. Nada exacto por construcción: la dinámica de la caja y la llave las aprende el predictor.",
        f"FourRoom tp05 {pct(J['fourroom'])} · tp35 {pct(J['tp35'])} · Push {pct(J['push'])} (lectura argmax) · Door {pct(J['door'])}.",
        "Push: con la lectura E[costo] sobre la sonda (la misma que en FourRoom) da 0 %: la sonda lineal es suave (≈0,9 en la celda correcta) y la distancia de empuje vale 99 en los estados inalcanzables, así que la expectativa se infla distinto según el chunk y rompe el ranking. Con lectura argmax: 28 %.",
        "10 forwards por decisión; imaginación held-out 100 %/paso en FourRoom tp05/tp35 y Door (sonda sobre z predicho), 96–99,8 % en Push (solo agente)."]),
    ("MDLM + cabeza rodante (roll)", "#003E2D", [
        "Cabeza sobre el estado oculto MEDIO predice la celda del agente en t+1 (y de la caja en Push), con backprop conjunta (fullmask). El frame t+1 se CONSTRUYE: muros, objetivo y la regla llave→puerta son deterministas; la caja se re-inserta en su celda predicha. 1 forward por paso (1500 por decisión).",
        f"FourRoom tp05 {pct(H['fourroom'])} · tp35 {pct(H['tp35'])} · Push {pct(H['push'])} ({H['push']['steps']:.1f} pasos vs {H['push']['opt']:.1f} óptimos) · Door {pct(H['door'])}.",
        "Push: 100 % de los pasos imaginados exactos (agente y caja) sobre todos los chunks en 5 estados de evaluación; el 13 % que falta es del planner (empieza el chunk con un no-op cuando varios chunks empatan en costo y se queda quieto).",
        "Datos: con episodios 'solo empuje' la cabeza acertaba el 29 % de los pasos fuera de ese régimen → 2 %. Con mitad de caminatas libres: 87 %. La imaginación es exacta SOLO donde los datos cubrieron la dinámica."]),
    ("MDLM por tokens (decode 4 rondas)", "#C58B2A", [
        "Decodifica los 64 tokens de t+1..t+3; el planner espera el BFS sobre la distribución del token AGENT (y de la caja en Push). Nada exacto por construcción: muros, llave y cruces se imaginan también. 5 forwards por paso (7500 por decisión).",
        f"FourRoom tp05 {pct(K['fourroom'])} (3 re-entrenamientos) · tp35 {pct(K['tp35'])} · Push {pct(K['push'])} · Door {pct(K['door'])}.",
        "Es la única variante que imagina el frame completo (objetos impredecibles incluidos) y la que más paga la varianza entre entrenamientos y los artefactos de los datos (Door v2: 0 %).",
        "Su ventaja teórica (no necesita reglas del entorno) no se tradujo en ningún caso medido: igual o peor que la cabeza rodante en los cuatro entornos."]),
]
for i, (title, col, lines) in enumerate(boxes):
    x = 0.03 + i * 0.32
    fig2.patches.append(FancyBboxPatch((x, 0.515), 0.30, 0.355, boxstyle="round,pad=0.012", transform=fig2.transFigure, facecolor="#f7f7f4", edgecolor=col, linewidth=2))
    fig2.text(x + 0.015, 0.852, title, fontsize=11.5, weight="bold", color=col)
    y = 0.826
    for l in lines:
        txt = textwrap.fill(l, 66); fig2.text(x + 0.015, y, "• " + txt, fontsize=8.4, va="top"); y -= 0.0132 * (txt.count("\n") + 1) + 0.014
fig2.patches.append(FancyBboxPatch((0.03, 0.03), 0.94, 0.465, boxstyle="round,pad=0.012", transform=fig2.transFigure, facecolor="#fff8e6", edgecolor="#C58B2A", linewidth=2))
fig2.text(0.045, 0.472, "Lectura honesta: qué pasó en cada caso y qué NO cubre esta tabla", fontsize=12, weight="bold", color="#8a5a00")
v1h, v1j, v2h = V1["head"], V1["jepa"], V1["head_push2_rollbug"]
notes = [
    f"1. Cobertura de datos (medido). Push con datos 'solo empuje': cabeza {pct(v1h)} (29 % de pasos imaginados correctos fuera del régimen), JEPA {pct(v1j)}. Con mitad de caminatas libres, la misma arquitectura: cabeza {pct(H['push'])}, JEPA {pct(J['push'])}. La imaginación — de tokens o de latentes — es exacta solo donde los datos cubrieron la dinámica; eso no lo arregla ninguna arquitectura.",
    f"2. Door, cuatro versiones de datos (medido): v1 (el agente llega tarde al cuarto derecho → la cabeza predice la columna corrida) cabeza {pct(V1['door_v1'])}, tokens {pct(V1['tok_door_v1'])}. v2/v3 (35 % de episodios con la puerta ya abierta PERO arrancando solo en el cuarto derecho): la cabeza aprendió 'puerta abierta → agente en el cuarto derecho' y puso la columna del agente en 5–7 estuviera donde estuviera: cabeza {pct(V1['door_v2'])} / {pct(V1['door_v3'])}, tokens {pct(V1['tok_door_v2'])}; JEPA con la misma data v2: {pct(V1['jepa_door_v2'])} (su sonda lee z del frame real, no depende de frames construidos). v4 (puerta abierta, arranque en cualquier cuarto): imaginación 100 % en los tres regímenes relevantes → cabeza {pct(H['door'])}, tokens {pct(K['door'])}, JEPA {pct(J['door'])}.",
    f"3. Dos bugs de harness míos al extender los entornos, encontrados con trazas por paso y corregidos antes de estos números: el roll dejaba la caja inicial dentro del frame 'estático' (frames con dos cajas; cabeza {pct(v2h)} en Push) y la sonda de JEPA softmaxeaba agente y caja en conjunto (la caja con ~1 % de la masa → costo esperado ≈ 0 para todo → 0 %).",
    "4. En Push la parte 'exacta por construcción' deja de ser trivial: la caja la predice el modelo (dos celdas por paso) y un error suyo se propiga igual que en el decode. En Door la regla llave→puerta se le da a los DOS planners como conocimiento determinista; lo que el modelo aprende es dónde está el agente.",
    "5. Techo verificado: con el modelo EXACTO el planner da 100 % en los tres entornos (Push 14,8 pasos = óptimo, Door 11,8 = óptimo). Solo configs resolubles en Push (una caja en el borde no llega a toda celda: la mitad de las combinaciones caja-destino son imposibles en FourRoom).",
    "6. Lo que esta tabla NO cubre: AntMaze del paper (dinámica continua, 8 acciones), imágenes, y el régimen de la lectura latente ‖z−g‖ (ya medido: 35 % en FourRoom). Todo es gridworld 8×8 con el mismo backbone de 0,9M como encoder de un frame; el distractor de tp35 es ignorado por ambas lecturas (solo leen la celda del agente).",
    f"7. MDLM congelado + predictor latente (la 4ª fila): el backbone del MDLM (entrenado con la cabeza conjunta) queda fijo como encoder en SU régimen (3 frames de historia visibles, 3 enmascarados) y encima se entrena solo el predictor P(z, a) → z' + sonda lineal (3000 steps, 1 min sobre latentes cacheados). Resultado: sonda 100 % @1 y @3, imaginación held-out 1,000 en FourRoom y Door, planificación 100 % con 10 forwards por decisión (vs 1500 del roll): el MDLM SÍ sirve como encoder de un predictor latente estilo H-JEPA.",
    f"8. Lo que NO funcionó de este experimento (medido): (a) con la interfaz de JEPA (un solo frame, t=0) el latente del MDLM pierde el estado: sonda lineal sobre z_t 33 % en FourRoom, 6 % en Door → tras el predictor 91 % / 8 % → 94 % / 0 %. (b) El backbone entrenado SOLO con difusión (sin cabeza) no produce un latente predecible: sonda 1,6 %, tras el predictor 31 %, 20–25 % de planificación. (c) En Push el predictor latente repite el techo de JEPA: 32 % (argmax) / 0 % (E[costo]) aunque la imaginación del agente sea 99–100 %: el límite es de la lectura por sonda lineal en el espacio latente con un costo no suave (99 en inalcanzables), no del encoder de JEPA.",
]
y = 0.44
for n in notes:
    txt = textwrap.fill(n, 178); fig2.text(0.045, y, txt, fontsize=8.3, va="top"); y -= 0.0126 * (txt.count("\n") + 1) + 0.009
with PdfPages(OUT) as pdf:
    pdf.savefig(fig, facecolor="white"); pdf.savefig(fig2, facecolor="white")
if QC_DPI: fig2.savefig(OUT.replace(".pdf", "_p2.png"), dpi=QC_DPI)
print("pages ->", OUT)
