"""PDF: world-model variants for the FourRoom MDLM planner — comparative table + charts.
Reads results/gridworld_hier_*.log (100 configs, hierarchical planner) and the held-out proxies; writes $S/wm_variantes.pdf.
Run with the trading venv (matplotlib)."""
import os, re, textwrap
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"
R = "/mnt/d/latent-space-language-diffusion-model/results"
S = "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch"
OUT = f"{S}/wm_variantes.pdf"; _n = [0]
GRAY, GREEN, PINK, BLUE, ORANGE, RED = "#555555", "#5F9937", "#E27A8A", "#3C78B4", "#E8A33D", "#B02A37"

def header(fig, title, sub=None):
    t = textwrap.wrap(title, 58); y = 0.962 - 0.012 * (len(t) - 1)
    fig.text(0.06, y, "\n".join(t), fontsize=16, weight="bold", color="#1f2a30", va="top", linespacing=1.25)
    if sub: fig.text(0.06, y - 0.028 - 0.022 * (len(t) - 1), "\n".join(textwrap.wrap(sub, 88)), fontsize=10.5, color="#444", va="top", linespacing=1.3)
def box(ax, x, y, text, color="#fff8dc", edge="#d9b73a", fs=9.5):
    """Yellow note filling the given axes (x, y ignored). Text is wrapped to the axes width."""
    chars = max(20, int(100 * ax.get_position().width * (9.5 / fs)))
    text = "\n".join(w for l in text.split("\n") for w in (textwrap.wrap(l, chars) or [""]))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.012,rounding_size=0.015", fc=color, ec=edge, lw=1.2, transform=ax.transAxes, zorder=5))
    ax.text(0.03, 0.5, text, fontsize=fs, va="center", ha="left", transform=ax.transAxes, zorder=6, linespacing=1.35)

# ------------------------------------------------------------------ data
def load(fn):
    p = os.path.join(R, fn)
    if not os.path.exists(p): return None
    line = [l for l in open(p) if "hier {" in l]
    if not line: return None
    l = line[-1]; return eval(l[l.index("{"):].strip())
V = [  # name, log, proxy ctx4 (t+1..), proxy ctx3 (t+1..), color
 ("base: LR constante, máscara random", "gridworld_hier_v4t_fixed.log", [0.836, 0.756, 0.717, 0.672], None, GRAY),
 ("B: anneal 30 %", "gridworld_hier_B_anneal_hier.log", [0.914, 0.879, 0.828, 0.768], None, BLUE),
 ("A: máscara planner, frames enteros", "gridworld_hier_A_plannerMask_hier.log", [0.131, 0.078, 0.076, 0.072], None, RED),
 ("F: anneal + peso agente ×10", "gridworld_hier_F_anneal_agentw10_hier.log", [0.986, 0.973, 0.949, 0.928], None, GREEN),
 ("F + puntuación esperada", "gridworld_hier_F_anneal_agentw10_hier_exp.log", [0.986, 0.973, 0.949, 0.928], None, GREEN),
 ("F3: planner2 + anneal", "gridworld_hier_F3_planner2v_anneal_hier_argmax.log", [0.795, 0.643, 0.568, 0.490, 0.393], [0.729, 0.641, 0.537, 0.461, 0.396, 0.334], ORANGE),
 ("E3: planner2 + anneal + peso agente", "gridworld_hier_E3_planner2v_anneal_agentw10_hier_argmax.log", [0.998, 0.998, 0.998, 0.996, 0.996], [0.988, 0.977, 0.977, 0.982, 0.980, 0.980], ORANGE),
 ("E3 + puntuación esperada", "gridworld_hier_E3_planner2v_anneal_agentw10_hier_exp.log", [0.998, 0.998, 0.998, 0.996, 0.996], [0.988, 0.977, 0.977, 0.982, 0.980, 0.980], ORANGE),
]
rows = [(n, load(f), p4, p3, c) for n, f, p4, p3, c in V]

def page(fn):
    fig = plt.figure(figsize=(8.27, 11.69)); fn(fig); _n[0] += 1
    fig.savefig(f"{S}/wm6_page-{_n[0]}.png", dpi=72); plt.close(fig); return fig

pdf = PdfPages(OUT)
def emit(fn):
    fig = plt.figure(figsize=(8.27, 11.69)); fn(fig)
    if os.environ.get("WM_DEBUG"):
        fig.canvas.draw()
        for t in fig.findobj(match=matplotlib.text.Text):
            if t.get_text().strip():
                bb = t.get_window_extent(); print(f"  y={bb.y0/72/11.69:.3f}-{bb.y1/72/11.69:.3f} x={bb.x0/72/8.27:.2f}-{bb.x1/72/8.27:.2f}  {t.get_text()[:50]!r}")
    pdf.savefig(fig); _n[0] += 1; fig.savefig(f"{S}/wm6_page-{_n[0]}.png", dpi=72); plt.close(fig)

# ------------------------------------------------------------------ page 1: summary + table
def p1(fig):
    header(fig, "World model del planner FourRoom: qué transferió de las curvas de texto y qué no",
           "MDLM 0,9 M como simulador · planner jerárquico idéntico en todas las filas (k=3, H=3+3, 4 rounds, 7500 forwards/decisión) · 100 configuraciones, presupuesto 25 · seed 123")
    fig.text(0.06, 0.852, "Resultado: 57 % → 88 % con el mismo planner y el mismo presupuesto", fontsize=12, weight="bold", color=GREEN)
    items = [("1. Entrenar el simulador para el régimen en que se usa.", "La CE uniforme sobre 64 celdas deja a las 2 celdas dinámicas (agente, distractor) en 3 % de la loss. Ponderar ×10 la celda del agente lleva la imaginación a 3 pasos de 72 % a 95 % (held-out)."),
             ("2. Puntuar por valor esperado, no por la mejor alucinación.", "Con argmax, el 2 % de errores se concentra en chunks que cruzan muros y el argmin de 375 candidatos va a por ellos. Puntuar E[BFS] bajo la distribución del propio modelo: 70 → 88 % (F), 51 → 88 % (E3)."),
             ("3. Bajar la LR a cero al final (anneal).", "Transfiere igual que en texto: +10 puntos de imaginación en toda profundidad, gratis, y menos varianza entre runs. Solo no alcanza: 46 % en el planner sin lo demás."),
             ("4. Lo que NO transfirió: el sobreajuste del final.", "Train = held-out en todos los regímenes (±0,01): el modelo de 0,9 M está subentrenado, no sobreentrenado. Guardar el 'best' no importa acá.")]
    y = 0.828
    for t, d in items:
        fig.text(0.06, y, t, fontsize=11, weight="bold", color="#1f2a30", va="top"); y -= 0.022
        fig.text(0.08, y, "\n".join(textwrap.wrap(d, 100)), fontsize=10, color="#333", va="top", linespacing=1.35); y -= 0.021 * (len(textwrap.wrap(d, 100)) + 0.6)
    # table
    ax = fig.add_axes([0.05, 0.10, 0.9, 0.33]); ax.axis("off")
    cols = ["variante (máscara · LR · peso · puntuación)", "imaginación t+3\nheld-out", "éxito\nplanner", "corto", "medio", "largo", "pasos\nmedios"]
    xs = [0.0, 0.50, 0.64, 0.73, 0.80, 0.87, 0.94]
    ax.text(0, 1.0, "Tabla comparativa · 100 configuraciones · imaginación = acierto de la celda del agente (held-out)", fontsize=10, weight="bold", va="bottom", transform=ax.transAxes)
    for i, c in enumerate(cols): ax.text(xs[i], 0.985, c, fontsize=8.5, weight="bold", va="top", color="#1f2a30", transform=ax.transAxes)
    ax.plot([0, 1], [0.905, 0.905], color="#999", lw=0.8, transform=ax.transAxes)
    y = 0.83
    for n, d, p4, p3, c in rows:
        if d is None: continue
        b = d["by_bucket"]; name = n
        hit = f"{p3[2]:.2f}" if p3 else f"{p4[2]:.2f}"
        vals = [name, hit, f"{int(round(d['success'] * 100))} %", b.get("short(<=4)", "-"), b.get("mid(5-9)", "-"), b.get("long(>=10)", "-"), f"{d['mean_steps']:.1f}"]
        bold = d["success"] >= 0.88
        for i, v in enumerate(vals):
            ax.text(xs[i], y, v, fontsize=8.8, va="center", weight="bold" if bold else "normal", color=(GREEN if bold and i == 2 else "#222"), transform=ax.transAxes)
        y -= 0.085
    box(fig.add_axes([0.05, 0.01, 0.9, 0.075]), 0, 0, "Lectura: el planner no cambió. Cambiaron (a) cómo se entrena el simulador (columna imaginación) y (b) cómo se lee su salida (puntuación). La fila F + esperada es la receta mínima: máscara original, anneal, peso del agente, E[BFS].", fs=9.5)
emit(p1)

# ------------------------------------------------------------------ page 2: success bars
def p2(fig):
    header(fig, "Éxito del planner por variante, desglosado por dificultad", "Cada barra = 100 configuraciones (27 cortas BFS ≤ 4 · 60 medias 5-9 · 13 largas ≥ 10). Barras verdes = con puntuación esperada.")
    ax = fig.add_axes([0.48, 0.48, 0.48, 0.35])
    names = [n for n, d, *_ in rows if d]; data = [d for n, d, *_ in rows if d]
    short = np.array([int(d["by_bucket"]["short(<=4)"].split("/")[0]) for d in data]); mid = np.array([int(d["by_bucket"]["mid(5-9)"].split("/")[0]) for d in data]); lng = np.array([int(d["by_bucket"]["long(>=10)"].split("/")[0]) for d in data])
    cols = [GREEN if "esperada" in n else (RED if n.startswith("A") else (GRAY if n.startswith("base") else BLUE)) for n in names]
    yy = np.arange(len(names))[::-1]
    ax.barh(yy, short, color=cols, alpha=0.9); ax.barh(yy, mid, left=short, color=cols, alpha=0.55); ax.barh(yy, lng, left=short + mid, color=cols, alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#777", alpha=0.9, label="corto (27)"), Patch(fc="#777", alpha=0.55, label="medio (60)"), Patch(fc="#777", alpha=0.3, label="largo (13)")], fontsize=8.5, loc="upper right")
    for i, d in enumerate(data): ax.text(short[i] + mid[i] + lng[i] + 1, yy[i], f"{int(round(d['success'] * 100))} %", va="center", fontsize=9.5, weight="bold")
    ax.set_yticks(yy); ax.set_yticklabels([textwrap.fill(n, 18) for n in names], fontsize=8.5); ax.set_xlim(0, 108); ax.set_xlabel("configuraciones resueltas (de 100)")
    ax.set_title("Configuraciones resueltas, por bucket", loc="left", fontsize=11); ax.grid(axis="x", alpha=0.3)
    ax2 = fig.add_axes([0.48, 0.08, 0.48, 0.26])
    ax2.bar(yy, [d["mean_steps"] for d in data], color=cols, alpha=0.85)
    for i, d in enumerate(data): ax2.text(yy[i], d["mean_steps"] + 0.3, f"{d['mean_steps']:.1f}", ha="center", fontsize=9)
    ax2.set_xticks(yy); ax2.set_xticklabels([n.split(":")[0].replace(" + puntuación esperada", " + esp.") for n in names], fontsize=8.5); ax2.set_ylabel("pasos medios (éxitos y fracasos)"); ax2.set_title("Pasos medios hasta el goal (o hasta agotar 25)", loc="left", fontsize=11); ax2.grid(axis="y", alpha=0.3)
    box(fig.add_axes([0.03, 0.60, 0.27, 0.22]), 0, 0, "Corto y mediano se saturan con la puntuación esperada: 27/27 y 53/60. El largo queda en 8/13: horizontes de 6 con imaginación al 98 % todavía se quedan cortos para BFS ≥ 10.")
    box(fig.add_axes([0.03, 0.08, 0.27, 0.46]), 0, 0, "E3 + esperada resuelve lo mismo que F + esperada (88 %) pero en 9,1 pasos medios frente a 11,5: con un simulador más exacto el planner se anima a chunks más largos y llega antes.\n\nLas tres variantes sin peso del agente (base, B, F3) quedan en 46-57 % aunque dos de ellas imaginen mejor que la base.\n\nBarras: la parte oscura es el bucket corto, la media el mediano, la clara el largo.")
emit(p2)

# ------------------------------------------------------------------ page 3: imagination per depth
def p3(fig):
    header(fig, "Precisión del simulador (held-out) por profundidad — lo que cambió en el entrenamiento", "Acierto de la celda del agente en el pipeline real del planner (decode secuencial de frames futuros, 4 rounds), 512 episodios no vistos. La primera tanda se midió con contexto 4; E3/F3 con contexto 4 y 3.")
    ax = fig.add_axes([0.1, 0.50, 0.84, 0.31])
    show = [("base", [0.836, 0.756, 0.717, 0.672], GRAY, "-"), ("B anneal", [0.914, 0.879, 0.828, 0.768], BLUE, "-"), ("F anneal + peso agente", [0.986, 0.973, 0.949, 0.928], GREEN, "-"),
            ("F3 planner2 + anneal (ctx 4)", [0.795, 0.643, 0.568, 0.490, 0.393], ORANGE, "--"), ("F3 planner2 + anneal (ctx 3)", [0.729, 0.641, 0.537, 0.461, 0.396, 0.334], ORANGE, "-"),
            ("E3 planner2 + anneal + peso agente (ctx 3)", [0.988, 0.977, 0.977, 0.982, 0.980, 0.980], "#2F6B1E", "-"), ("A frames enteros", [0.131, 0.078, 0.076, 0.072], RED, "-")]
    for n, ys, c, ls in show: ax.plot(range(1, len(ys) + 1), ys, color=c, ls=ls, marker="o", ms=4, label=n)
    ax.set_xticks(range(1, 7)); ax.set_xticklabels([f"t+{k}" for k in range(1, 7)]); ax.set_ylim(0, 1.02); ax.set_ylabel("acierto celda del agente (held-out)"); ax.set_xlabel("frames hacia adelante en la trayectoria imaginada")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2); ax.set_title("El peso de la loss en la celda del agente es el palanco grande; el anneal, el segundo", loc="left", fontsize=11)
    box(fig.add_axes([0.05, 0.27, 0.9, 0.11]), 0, 0, "Nota de métrica: el '33 % de imaginación a 3 pasos' que citábamos antes era a UN forward tapando 3 frames juntos. El pipeline real decodifica los frames uno por uno, con los anteriores comprometidos: 72 % en el base, 98 % en E3. El simulador dejó de ser el cuelo de botella; el problema se movió a la selección.", fs=9.5)
    ax2 = fig.add_axes([0.1, 0.095, 0.84, 0.15])
    regs = ["base", "B\nanneal", "C\npeso agente\n+ distractor", "F\npeso agente", "F3\nplanner2\n+ anneal", "E3\nplanner2\n+ peso agente"]
    vals = [0.717, 0.828, 0.445, 0.949, 0.537, 0.977]; cols = [GRAY, BLUE, RED, GREEN, ORANGE, "#2F6B1E"]
    ax2.bar(range(len(vals)), vals, color=cols, alpha=0.85)
    for i, v in enumerate(vals): ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax2.set_xticks(range(len(vals))); ax2.set_xticklabels(regs, fontsize=8); ax2.set_ylim(0, 1.12); ax2.set_ylabel("acierto a t+3 (held-out)", fontsize=9); ax2.grid(axis="y", alpha=0.3)
    ax2.set_title("A 3 pasos (held-out): el distractor no se pondera; planner2 solo no alcanza", loc="left", fontsize=10.5)
    box(fig.add_axes([0.05, 0.005, 0.9, 0.055]), 0, 0, "Train y held-out son idénticos en todas las variantes (±0,01): nada de esto es sobreajuste. Son cambios de a qué régimen apunta la capacidad del modelo.", fs=9.5)
emit(p3)

# ------------------------------------------------------------------ page 4: argmax vs expected
def p4(fig):
    header(fig, "Por qué la puntuación esperada gana 18-37 puntos con el mismo simulador", "El planner imagina 125 chunks de 3 acciones, extiende los 3 mejores con 375 chunks más, y elige. Cómo se elige importa tanto como lo que se imagina.")
    # left: maze sketch with a hallucination through a wall
    ax = fig.add_axes([0.07, 0.47, 0.36, 0.36]); ax.set_xlim(0, 8); ax.set_ylim(0, 8); ax.set_aspect("equal"); ax.axis("off")
    for (x, y, w, h) in [(3.5, 0, 1, 3.2), (3.5, 4.8, 1, 3.2), (0, 3.5, 3.2, 1), (4.8, 3.5, 3.2, 1)]: ax.add_patch(Rectangle((x, y), w, h, fc="#2b3a55", ec="none"))
    ax.add_patch(Rectangle((0.6, 5.6), 0.8, 0.8, fc=BLUE)); ax.text(1.0, 5.35, "agente (real)", ha="center", fontsize=8, color=BLUE)
    ax.add_patch(Rectangle((4.0, 0.6), 0.8, 0.8, fc=GREEN)); ax.text(5.1, 0.85, "goal", ha="left", fontsize=8, color=GREEN)
    ax.add_patch(Rectangle((4.2, 5.6), 0.8, 0.8, fc=PINK, alpha=0.35, ec=PINK, lw=2)); ax.text(4.6, 6.6, "celda ALUCINADA\n(a través del muro)\np = 0.30 · BFS 2", fontsize=8, color=PINK, ha="left")
    ax.add_patch(Rectangle((1.6, 2.3), 0.8, 0.8, fc=PINK, alpha=0.35, ec=PINK, lw=2)); ax.text(0.1, 1.75, "celda probable\np = 0.55 · BFS 7", fontsize=8, color=PINK, ha="left")
    ax.add_patch(FancyArrowPatch((1.4, 6.0), (4.2, 6.0), arrowstyle="->", color=PINK, lw=1.5, ls="--")); ax.add_patch(FancyArrowPatch((1.0, 5.6), (1.8, 3.1), arrowstyle="->", color=PINK, lw=1.5))
    ax.set_title("El frame imaginado a t+3, como distribución", loc="left", fontsize=10.5)
    box(fig.add_axes([0.05, 0.25, 0.42, 0.17]), 0, 0, "Con argmax: se toma la celda más probable → la alucinación gana si p > 0.5, y entre 375 candidatos siempre hay una.\n\nCon esperada: E[BFS] = Σ p(c)·BFS(c) = 0.30·2 + 0.55·7 + … ≈ 5.0 → la alucinación pesa lo que vale.", fs=9.5)
    axr = fig.add_axes([0.56, 0.50, 0.4, 0.33])
    pairs = [("F", 70, 88, GREEN), ("E3", 51, 88, ORANGE)]; x = np.arange(len(pairs)); w = 0.36
    axr.bar(x - w / 2, [p[1] for p in pairs], w, color=[p[3] for p in pairs], alpha=0.45, label="argmax"); axr.bar(x + w / 2, [p[2] for p in pairs], w, color=[p[3] for p in pairs], label="E[BFS] esperada")
    for i, p in enumerate(pairs): axr.text(i - w / 2, p[1] + 1.5, f"{p[1]} %", ha="center", fontsize=10, weight="bold"); axr.text(i + w / 2, p[2] + 1.5, f"{p[2]} %", ha="center", fontsize=10, weight="bold")
    axr.set_xticks(x); axr.set_xticklabels([p[0] for p in pairs], fontsize=10); axr.set_ylim(0, 100); axr.set_ylabel("éxito (100 configs)"); axr.grid(axis="y", alpha=0.3); axr.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12)); axr.set_title("Mismo modelo, misma cantidad de forwards", loc="left", fontsize=10.5)
    box(fig.add_axes([0.56, 0.25, 0.4, 0.17]), 0, 0, "Ganancia imaginada media (BFS que el planner cree ganar en 3 pasos; máximo posible 3):\nbase 4.2 · F 2.7 · E3 2.7 · F+esp 2.8 · E3+esp 3.7.\nEl argmax elige al máximo optimista; la esperada, al más plausible.", fs=9.5)
    box(fig.add_axes([0.05, 0.05, 0.9, 0.16]), 0, 0, "Por qué funciona sin tocar la dinámica real: la distribución p(c) sale del propio modelo (softmax sobre las 64 celdas del frame puntuado, re-normalizada). Es la lectura Bayes-optimal del simulador: una trayectoria imaginada con duda cuesta su valor esperado, una alucinación firme pero impopular pesa poco. Siguiente paso natural (no hecho): 2-3 decodes estocásticos por chunk y penalizar la varianza entre ellos, que es la versión 'MCTS' de lo mismo.", fs=9.5)
emit(p4)

# ------------------------------------------------------------------ page 5: negatives
def p5(fig):
    header(fig, "Lo que no funcionó, y por qué (medido)", "Cuatro negativos limpios y un bug de proceso. Todos con 100 configuraciones y el mismo planner.")
    rows5 = [("A · máscara planner con frames enteros", "5 %", "El decode iterativo destapa tokens por confianza: el modelo ve frames PARCIALES. Entrenado solo con frames enteros tapados, nunca vio eso → fuera de distribución → 13 % de acierto a t+1."),
             ("C · peso ×10 en agente Y distractor", "— (imaginación 45 %)", "El distractor se teletransporta al azar: ponderar un target impredecible amplifica ruido y arrastra a la celda del agente. Peso solo al agente: 95 %."),
             ("B · anneal solo", "46 %", "+10 puntos de imaginación, pero el planner no mejora: el argmax sigue eligiendo alucinaciones. Sin la puntuación esperada, un simulador mejor no planifica mejor."),
             ("F3 · planner2 + anneal, sin peso", "51 %", "Alinear la máscara con el régimen del planner no compensa la loss mal ponderada; incluso empeora la imaginación a t+3 (54 % vs 72 %).")]
    y = 0.84
    for t, res, d in rows5:
        fig.text(0.06, y, t, fontsize=11, weight="bold", color=RED, va="top"); fig.text(0.70, y, res, fontsize=11, weight="bold", color="#222", va="top")
        y -= 0.024; fig.text(0.08, y, "\n".join(textwrap.wrap(d, 100)), fontsize=10, color="#333", va="top", linespacing=1.35); y -= 0.021 * (len(textwrap.wrap(d, 100)) + 0.7)
    box(fig.add_axes([0.05, y - 0.09, 0.9, 0.095]), 0, 0, "Bug de proceso (E2, descartado): planner2 usaba un índice de frame con offset 4 y enmascaraba solo la cola de la secuencia; el proxy cayó a 19 % y el modelo se descartó antes de llegar al planner. Regla que quedó: el proxy del simulador se mide con el contexto exacto del planner (ctx 3), no solo con el del diagnóstico.", fs=9.5)
    ax = fig.add_axes([0.1, 0.08, 0.84, 0.26])
    nm = ["base", "B anneal", "A frames\nenteros", "C peso\nagente+distr.", "F3 planner2\nsin peso", "F anneal\n+ peso", "F + esperada", "E3 + esperada"]
    im = [0.717, 0.828, 0.076, 0.445, 0.537, 0.949, 0.949, 0.977]; pl = [57, 46, 5, None, 51, 70, 88, 88]
    x = np.arange(len(nm)); ax.bar(x - 0.2, im, 0.38, color=BLUE, alpha=0.8, label="imaginación a t+3 (held-out, escala 0-1 → %)")
    ax.bar([i for i in x if pl[i] is not None], [p for p in pl if p is not None], 0.38, color=[GREEN if p == 88 else GRAY for p in pl if p is not None], label="éxito del planner (%)")
    for i in x: ax.text(i - 0.2, im[i] + 1.5, f"{int(round(im[i] * 100))}", ha="center", fontsize=8.5)
    for i in x:
        if pl[i] is not None: ax.text(i + 0.2, pl[i] + 1.5, f"{pl[i]}", ha="center", fontsize=8.5, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(nm, fontsize=8); ax.set_ylim(0, 108); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.5, loc="upper left"); ax.set_title("imaginación vs éxito del planner: correlación hasta F, salto con la puntuación esperada", loc="left", fontsize=10.5)
emit(p5)

# ------------------------------------------------------------------ page 6: transfer table
def p6(fig):
    header(fig, "Texto ↔ world model: la misma lección, distinto signo", "Lo que aprendimos de las curvas de TinyStories y cómo cayó en el simulador de FourRoom.")
    T = [("Lección de texto (TinyStories, 29 M)", "En el world model (0,9 M)", ""),
         ("La ponderación de la loss decide dónde va la capacidad (ELBO T/k empeoró u ≥ 0,3)", "Igual, al revés: la CE uniforme sobreajusta las 62 celdas estáticas; ×10 en la celda del agente → 72 % → 95 % a t+3", GREEN),
         ("Anneal de LR a cero: el final empeora con LR ≈ 1e-5 y ruido de batch", "Transfiere: +10 puntos de imaginación en toda profundidad, menos varianza entre runs", GREEN),
         ("Guardar el best, no el final (sobreajuste en el tramo final)", "No aplica: train = held-out; el modelo está subentrenado. Más pasos/capacidad tienen margen", GRAY),
         ("El camino t importa (v4 > v7 sin t por 0,07 nats)", "Importa más: 33 % vs 11 % de imaginación a 3 pasos sin t; el decode iterativo necesita saber cuánto confiar en su propia salida", GREEN),
         ("— (no apareció en texto)", "La distribución de máscara debe cubrir lo que el decode muestra: frames parciales y frames comprometidos; si no, OOD (A: 5 %)", BLUE),
         ("— (no apareció en texto)", "Puntuar por valor esperado bajo el modelo: el argmax explota las alucinaciones raras pero atractivas (70 → 88 %)", BLUE)]
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.78]); ax.axis("off")
    ax.text(0.0, 1.0, "Lección de texto", fontsize=10.5, weight="bold", va="top"); ax.text(0.46, 1.0, "En el world model", fontsize=10.5, weight="bold", va="top")
    y = 0.94
    for a, b, c in T[1:]:
        ta = "\n".join(textwrap.wrap(a, 38)); tb = "\n".join(textwrap.wrap(b, 58)); n = max(len(ta.split("\n")), len(tb.split("\n")))
        ax.add_patch(Rectangle((0, y - 0.015 * n - 0.02), 1.0, 0.015 * n + 0.03, fc=("#eef5e8" if c == GREEN else ("#eef2f7" if c == BLUE else "#f3f3f3")), ec="none", transform=ax.transAxes))
        ax.text(0.01, y, "■", fontsize=9, va="top", color=c, transform=ax.transAxes); ax.text(0.035, y, ta, fontsize=9.5, va="top", transform=ax.transAxes, linespacing=1.3); ax.text(0.46, y, tb, fontsize=9.5, va="top", transform=ax.transAxes, linespacing=1.3)
        y -= 0.015 * n + 0.045
    box(fig.add_axes([0.05, 0.01, 0.9, 0.06]), 0, 0, "Verde = transfirió y sirvió · azul = lección nueva del world model · gris = no aplicó. Todo medido en 100 configuraciones con el mismo planner; desvío por muestreo ≈ ±5 puntos en el éxito total.", fs=9.5)
emit(p6)
pdf.close(); print("pages", _n[0], "->", OUT, os.path.getsize(OUT), "bytes")
