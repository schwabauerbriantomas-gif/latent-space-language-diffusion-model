"""Explainer PDF (A4 portrait, matplotlib -> PdfPages): why the TinyStories learning curves (v4 / v7 sin t / ELBO exacto)
wiggle, diverge and bump at the end. Everything is read from results/*.log and results/eval_ce_*.json; the masked sentences
come from scratch/masked_sentences.json (make_masked_sentences.py). Run with the trading venv:
  /home/schwabauer/.venvs/trading/bin/python scripts/curves_explainer_pdf.py
"""
import json, os, re, textwrap
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = "/mnt/d/latent-space-language-diffusion-model"; S = "/home/schwabauer/.hermes/profiles/deepharness/cache/scratch"
OUT = f"{S}/mdlm_curvas_explicadas.pdf"
C = {"v4": "#555555", "v7": "#5F9937", "elbo": "#E27A8A"}; NAME = {"v4": "v4 (8 capas, con t)", "v7": "v7 sin t (12 capas)", "elbo": "v7 + ELBO exacto"}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "font.family": "DejaVu Sans"})
PAGE = (8.27, 11.69)

def val_series(tag):
    txt = open(f"{R}/results/{tag}.log").read()
    pts = re.findall(r"val CE@t=0\.5=([0-9.]+) PPL=[0-9.]+ \(step ([0-9,]+)\)", txt)
    return np.array([int(s.replace(",", "")) for _, s in pts]), np.array([float(c) for c, _ in pts])

def train_lr(tag):
    txt = open(f"{R}/results/{tag}.log").read()
    pts = re.findall(r"O([0-9,]+)\] loss=([0-9.]+) avg=([0-9.]+) lr=([0-9.e+-]+)", txt)
    return (np.array([int(s.replace(",", "")) for s, *_ in pts]), np.array([float(a) for _, _, a, _ in pts]), np.array([float(l) for *_, l in pts]))

def header(fig, title, sub=None):
    t = textwrap.wrap(title, 58); y = 0.962 - 0.012 * (len(t) - 1)
    fig.text(0.06, y, "\n".join(t), fontsize=16, weight="bold", color="#1f2a30", va="top", linespacing=1.25)
    if sub: fig.text(0.06, y - 0.028 - 0.022 * (len(t) - 1), "\n".join(textwrap.wrap(sub, 95)), fontsize=10.5, color="#444", va="top", linespacing=1.3)

def box(ax, x, y, text, color="#fff4d6", edge="#c9a227", fs=10, w=0.42, h=0.2):
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015", fc=color, ec=edge, lw=1.2, transform=ax.transAxes, zorder=5))
    ax.text(x + 0.02, y + h - 0.02, text, fontsize=fs, va="top", ha="left", transform=ax.transAxes, zorder=6, wrap=True)

def arrow(ax, p, q, color="#d6336c", lw=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, zorder=7))

runs = {"v4": "ts_train_mdlm", "v7": "ts_v7_notT", "elbo": "ts_v7_elbo"}
V = {k: val_series(t) for k, t in runs.items()}
ce_u = json.load(open(f"{R}/results/eval_ce_v7.json")); ce_v4 = json.load(open(f"{R}/results/eval_ce_v4end.json"))
U = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
g17, g18 = V["v4"][1][16], V["v4"][1][17]; v17, v18 = V["v7"][1][16], V["v7"][1][17]

with PdfPages(OUT) as pdf:
    _n = [0]
    def save(fig):
        _n[0] += 1; pdf.savefig(fig); fig.savefig(f"{S}/expl5_page-{_n[0]}.png", dpi=72)
    # ------------------------------------------------------------------ P1 resumen
    fig = plt.figure(figsize=PAGE); header(fig, "MDLM en TinyStories: por qué las curvas hacen lo que hacen",
        "Tres entrenamientos idénticos salvo el objetivo/arquitectura · 20.000 pasos · 655M tokens · 28,8M parámetros · CE de validación a 50 % de ruido (menor = mejor)")
    items = [("1", "Las onditas de ±0,03 en el tramo 8K–16K son reales (medición determinística): LR todavía alta (2e-4) + ruido de batch en un modelo de 29M."),
             ("2", "El ELBO exacto hace mínimo en 9K (1,673) y desde ahí SUBE hasta 1,96 aunque su loss de train sigue bajando: la brecha de generalización se abre por la ponderación T/k (hasta 1000 por token)."),
             ("3", "v7 (sin t) entrena igual que v4 (misma loss de train) pero generaliza 0,05–0,10 peor: el costo medido de la Ley A como arquitectura a 29M."),
             ("4", "La brecha v7−v4 'se cierra' en 18K porque v4 empeora +0,07 (salta de 1,471 a 1,540), no porque v7 mejore. El modelo final NO es el mejor: guardar el best.")]
    y = 0.86
    for n, t in items:
        fig.text(0.07, y, n, fontsize=22, weight="bold", color="#5F9937")
        fig.text(0.11, y, "\n".join(textwrap.wrap(t, 78)), fontsize=11.5, va="top")
        y -= 0.19
    # tabla best vs final
    ax = fig.add_axes([0.1, 0.06, 0.8, 0.12]); ax.axis("off")
    rows = [("v4 (8L, con t)", "1,471 (17K)", "1,531", "−0,060"), ("v7 sin t (12L)", "1,541 (15K)", "1,583", "−0,042"), ("v7 + ELBO exacto", "1,673 (9K)", "1,960", "−0,287")]
    ax.text(0, 1, "Modelo a guardar = el mejor, no el final", fontsize=12, weight="bold")
    for i, h in enumerate(["run", "mejor CE (paso)", "CE final (20K)", "perdido"]): ax.text(i * 0.27, 0.72, h, fontsize=10, weight="bold")
    for r, row in enumerate(rows):
        for i, cell in enumerate(row): ax.text(i * 0.27, 0.45 - r * 0.22, cell, fontsize=10.5, color=C["v4"] if r == 0 else (C["v7"] if r == 1 else C["elbo"]))
    save(fig); plt.close(fig)

    # ------------------------------------------------------------------ P2 las tres curvas + LR
    fig = plt.figure(figsize=PAGE); header(fig, "1. Las tres curvas de validación y la tasa de aprendizaje",
        "Cada punto = CE en 640 ventanas de validación con las mismas máscaras (semilla fija) → las diferencias entre puntos son de los pesos, no de la medición")
    ax = fig.add_axes([0.1, 0.50, 0.8, 0.38]); ax2 = fig.add_axes([0.1, 0.12, 0.8, 0.22])
    for k in ("v4", "v7", "elbo"):
        s, c = V[k]; ax.plot(s / 1000, c, "-o", color=C[k], ms=3.5, lw=1.8, label=NAME[k])
    ax.axvspan(8, 16, color="#eee", alpha=0.6, zorder=0); ax.set_xlabel("paso de entrenamiento (miles)"); ax.set_ylabel("CE de validación @ 50 % de ruido")
    ax.set_xlim(0, 20.5); ax.set_ylim(1.4, 2.7); ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=10)
    ax.text(3.3, 1.50, "A: onditas ±0,03 entre puntos\n(LR 2e-4 → 1e-4, ruido de batch)", ha="left", fontsize=10, color="#666")
    arrow(ax, (7.6, 2.26), (8.9, 1.70), color=C["elbo"]); ax.text(5.0, 2.30, "B: mínimo del ELBO en 9K (1,673)\ny desde ahí sube hasta 1,96", fontsize=10, color=C["elbo"], weight="bold")
    arrow(ax, (19.7, 1.72), (18.15, 1.56)); ax.text(12.6, 2.34, "C: v4 salta +0,070 en 18K\n(1,471 → 1,540) y no vuelve", fontsize=10, color=C["v4"], weight="bold")
    ax.annotate("v4 mejor: 1,471 (17K)", xy=(17, 1.471), xytext=(11.5, 1.44), fontsize=10, color=C["v4"], arrowprops=dict(arrowstyle="->", color=C["v4"]))
    ax.set_title("CE de validación (menor es mejor)", loc="left")
    st, avg, lr = train_lr("ts_v7_elbo")
    ax2.plot(st / 1000, lr, color="#1f6feb", lw=2); ax2.set_yscale("log"); ax2.set_xlim(0, 20.5); ax2.grid(alpha=0.3)
    ax2.set_xlabel("paso de entrenamiento (miles)"); ax2.set_ylabel("LR"); ax2.set_title("LR: arranca en 3e-4 y decae parejo (sin pico); en 17K sigue en 1,8e-5", loc="left", fontsize=11)
    ax2.axvspan(17, 20, color="#fde2e2", alpha=0.7, zorder=0); ax2.text(20.3, 6e-5, "tramo final:\nLR 1,8e-5 → 0\n(no es cero)", ha="right", fontsize=9.5, color="#b02a37")
    box(ax2, 0.03, 0.55, "Con Adam el tamaño del paso lo fija la LR, no el gradiente: en 3.000 pasos a 1e-5 cada peso se mueve hasta ~0,01,\ncomparable con la escala de los pesos chicos. El modelo NO está congelado al final.", fs=9.5, w=0.56, h=0.36)
    save(fig); plt.close(fig)

    # ------------------------------------------------------------------ P3 la brecha
    fig = plt.figure(figsize=PAGE); header(fig, "2. La brecha v7 − v4: el 'cierre' de 18K es v4 moviéndose",
        "Arriba: la diferencia entre las dos curvas. Abajo: cuánto cambió cada curva entre 17K y 18K — la brecha se cierra porque v4 empeora, no porque v7 mejore")
    ax = fig.add_axes([0.1, 0.52, 0.8, 0.36]); s4, c4 = V["v4"]; s7, c7 = V["v7"]
    d = c7 - c4; keep = s4 >= 4000; ax.bar(s4[keep] / 1000, d[keep], width=0.6, color=[C["v7"] if x < 0.08 else "#2f6b1e" for x in d]); ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("paso (miles)"); ax.set_ylabel("CE v7 − CE v4  (positivo = v7 peor)"); ax.grid(alpha=0.3, axis="y"); ax.set_xlim(0, 20.5)
    ax.set_title("Brecha por evaluación desde 4K (en 1K–3K llega a 0,23): oscila ±0,02 entre puntos consecutivos; el máximo de la meseta es 0,098 en 17K", loc="left", fontsize=10.5)
    ax.annotate("máximo 0,098", xy=(17, 0.098), xytext=(12.5, 0.12), fontsize=10, arrowprops=dict(arrowstyle="->", color="#2f6b1e"))
    ax.annotate("0,030 en 18K", xy=(18, 0.030), xytext=(15.5, -0.03), fontsize=10, arrowprops=dict(arrowstyle="->", color=C["v7"]))
    ax.set_ylim(-0.06, 0.14)
    axb = fig.add_axes([0.14, 0.30, 0.34, 0.16]); axb.bar([0, 1], [g18 - g17, v18 - v17], color=[C["v4"], C["v7"]], width=0.6)
    axb.set_xticks([0, 1]); axb.set_xticklabels(["v4", "v7"], fontsize=11); axb.axhline(0, color="k", lw=0.8); axb.set_title("cambio de CE entre 17K y 18K", fontsize=10)
    axb.text(0, g18 - g17 + 0.003, f"+{g18 - g17:.3f}", ha="center", fontsize=12, weight="bold", color=C["v4"]); axb.text(1, v18 - v17 + 0.003, f"+{v18 - v17:.3f}", ha="center", fontsize=12, weight="bold", color=C["v7"])
    axb.set_ylim(0, 0.085)
    ax3 = fig.add_axes([0.55, 0.30, 0.35, 0.16]); ax3.plot(s4 / 1000, c4, "-o", color=C["v4"], ms=3, lw=1.6, label="v4"); ax3.plot(s7 / 1000, c7, "-o", color=C["v7"], ms=3, lw=1.6, label="v7")
    ax3.set_xlim(14.5, 20.5); ax3.set_ylim(1.44, 1.62); ax3.grid(alpha=0.3); ax3.legend(fontsize=9); ax3.set_title("zoom 14K–20K", fontsize=10); ax3.set_xticks([15, 17, 19])
    box(fig.add_axes([0.1, 0.08, 0.8, 0.14]), 0.0, 0.0, "Lectura: 'v7 se acerca a v4 en 18K' es una ilusión óptica de la resta. v7 está plano (1,569 → 1,570); v4 pierde 0,070 en mil pasos y se queda\nahí (1,533, 1,531). Si se quiere comparar arquitecturas hay que comparar los mejores checkpoints: v4 1,471 vs v7 1,541 (0,070).", fs=10, w=0.98, h=0.95)
    save(fig); plt.close(fig)

    # ------------------------------------------------------------------ P4 CE por nivel de ruido
    fig = plt.figure(figsize=PAGE); header(fig, "3. Qué le pasa a cada modelo entre su mejor punto y el final, por nivel de ruido",
        "CE de validación en función de u = fracción de tokens tapados. u chico = ruido bajo (casi todo visible, fácil); u grande = ruido alto (casi todo tapado, difícil)")
    for i, (title, a, b, col, keys) in enumerate([("v4: mejor (17K) vs final (20K)", ce_v4["ts_mdlm_best.pt"], ce_v4["ts_mdlm_final.pt"], C["v4"], None),
                                                   ("v7 + ELBO exacto: mejor (9K) vs final (20K)", ce_u["ts_v7_elbo_best.pt"], ce_u["ts_v7_elbo_final.pt"], C["elbo"], None),
                                                   ("v7 sin t: mejor (15K) vs final (20K)", ce_u["ts_v7_notT_best.pt"], ce_u["ts_v7_notT_final.pt"], C["v7"], None)]):
        ax = fig.add_axes([0.1, 0.665 - i * 0.235, 0.8, 0.175])
        ya = [a["ce_vs_u"][str(u)] for u in U]; yb = [b["ce_vs_u"][str(u)] for u in U]
        ax.fill_between(U, ya, yb, color=col, alpha=0.18); ax.plot(U, ya, "-o", color=col, ms=3.5, lw=1.8, label=f"mejor (ELBO_hat {a['elbo_hat']:.3f})")
        ax.plot(U, yb, "--s", color="#333", ms=3.5, lw=1.5, label=f"final (ELBO_hat {b['elbo_hat']:.3f})")
        ax.set_xscale("log"); T = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]; ax.set_xticks(T); ax.set_xticklabels([str(u) for u in T], fontsize=9); ax.set_xlabel("u = fracción de tokens tapados" if i == 2 else ""); ax.set_ylabel("CE validación")
        ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="upper left"); ax.set_title(title, loc="left", fontsize=11, color=col, pad=6)
        worst = max(range(len(U)), key=lambda k: yb[k] - ya[k])
        ax.annotate(f"+{yb[worst] - ya[worst]:.2f}", xy=(U[worst], yb[worst]), xytext=(U[worst] * 0.55, yb[worst] + 0.35), fontsize=11, weight="bold", color="#b02a37", arrowprops=dict(arrowstyle="->", color="#b02a37"))
        ax.text(0.05, 0.08, "ruido bajo: idéntico", transform=ax.transAxes, fontsize=9.5, color="#2f6b1e")
    box(fig.add_axes([0.1, 0.01, 0.8, 0.1]), 0.0, 0.0, "Los tres modelos empeoran al final SOLO en ruido medio/alto (u ≥ 0,3) y siguen idénticos en ruido bajo (u ≤ 0,2), mientras su loss de train\nsigue bajando: es sobreajuste del régimen difícil, el menos convergido y el que más términos aporta a la CE media (al 90 % de máscara hay 9× más tokens que al 10 %).", fs=10, w=0.98, h=0.95)
    save(fig); plt.close(fig)

    # ------------------------------------------------------------------ P5 qué es u
    ms = json.load(open(f"{S}/masked_sentences.json"))
    fig = plt.figure(figsize=PAGE); header(fig, "4. Qué es u: la misma historia de validación con 10 %, 50 % y 90 % de tokens tapados",
        "El denoiser tiene que adivinar los tokens rosados viendo los grises. Con u = 0,1 es casi copiar; con u = 0,9 es adivinar la historia casi de cero (por eso el CE va de 0,6 a 6,5)")
    y = 0.79
    for u in ("0.1", "0.5", "0.9"):
        fig.text(0.07, y + 0.035, f"u = {u}   —  CE de validación de v4: {ce_v4['ts_mdlm_best.pt']['ce_vs_u'][u if u != '0.9' else '0.9']:.2f} nats", fontsize=12, weight="bold", color="#b02a37" if u == "0.9" else ("#c9a227" if u == "0.5" else "#2f6b1e"))
        toks = ms[u]; x, yy = 0.07, y; per = 0.0106
        for t in toks:
            w = len(t) * per + 0.001
            if x + w > 0.92: x = 0.07; yy -= 0.021
            if t == "##":
                fig.text(x, yy, "▓▓", fontsize=10.5, color="#fff", family="DejaVu Sans Mono", bbox=dict(boxstyle="round,pad=0.12", fc="#E27A8A", ec="none"))
            else:
                fig.text(x, yy, t, fontsize=10.5, color="#333", family="DejaVu Sans Mono")
            x += w
        y -= 0.25
    save(fig); plt.close(fig)

    # ------------------------------------------------------------------ P6 train vs val (ELBO) + Adam
    fig = plt.figure(figsize=PAGE); header(fig, "5. Por qué 'se abre la brecha': la loss de train baja, la de validación sube",
        "Run del ELBO exacto. Ambas curvas como diferencia contra su valor en el paso 9K (el mínimo de validación) para poder verlas en la misma escala")
    st, avg, lr = train_lr("ts_v7_elbo"); s, c = V["elbo"]; i9 = 7
    ax = fig.add_axes([0.1, 0.52, 0.8, 0.36])
    m = st >= 9000; ax.plot(st[m] / 1000, avg[m] - avg[m][0], color="#1f6feb", lw=2.2, label="loss de train (promedio móvil) — sigue bajando")
    ax.plot(s[i9:] / 1000, c[i9:] - c[i9], "-o", color=C["elbo"], ms=4, lw=2.2, label="CE de validación @ 50 % de ruido — sube +0,29")
    ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("paso (miles)"); ax.set_ylabel("cambio desde el paso 9K (nats)"); ax.grid(alpha=0.3); ax.legend(loc="center left", fontsize=10)
    ax.fill_between(s[i9:] / 1000, 0, c[i9:] - c[i9], color=C["elbo"], alpha=0.15)
    ax.set_title("Misma época, dos destinos: el modelo sigue ajustando el train set y pierde 0,29 nats en datos no vistos", loc="left")
    box(fig.add_axes([0.1, 0.06, 0.8, 0.38]), 0.0, 0.0,
        "Mecanismo propuesto (no probado todavía):\n"
        "• El ELBO exacto le pone peso T/k a cada token tapado: hasta 1000 para los poquísimos tokens con ruido bajo (k chico).\n"
        "• El gradiente queda dominado por el ruido bajo, que es el régimen 'fácil de memorizar' (predecir un token con 255 visibles = consulta).\n"
        "• En la validación eso mejora un poco (u ≤ 0,2 baja de 0,635 a 0,581), pero le roba capacidad al régimen medio/alto (u ≥ 0,3 sube).\n"
        "• Con LR alta (9K–16K) el desplazamiento es grande; con la LR bajando se estabiliza en el punto nuevo (meseta 1,96) y no vuelve.\n"
        "• Con CE media (peso uniforme por token) el mismo modelo casi no lo sufre: 2,191 → 2,232 de ELBO_hat vs 2,259 → 2,580.\n\n"
        "Test de 20 min para confirmarlo: retomar desde 9K con los 1-D (AdaLN / ganancias) congelados, o con la ponderación T/k recortada a 100.", fs=10, w=0.98, h=0.96)
    save(fig); plt.close(fig)

    # ------------------------------------------------------------------ P7 resumen
    fig = plt.figure(figsize=PAGE); header(fig, "6. Resumen: qué hacer con esto",
        "Decisiones que salen de los gráficos anteriores")
    recs = [("Entrenar con CE media, no con el ELBO exacto", "La CE media es la ponderación uniforme en tiempo (lo que RADD propone, de memoria): 2,19 vs 2,26 de ELBO_hat en el mejor punto y 2,23 vs 2,58 al final."),
            ("Guardar el best, nunca el final", "Los tres runs empeoran al final en el régimen de ruido alto: v4 −0,06 · v7 −0,04 · ELBO −0,29 nats."),
            ("v4 sigue siendo el mejor modelo de texto", "v7 (sin t, 12 capas) entrena igual y generaliza 0,07 peor: la Ley A describe el óptimo, no lo que 29M alcanzan en 655M tokens."),
            ("Para FourRoom el jerárquico sí paga (57 % vs 30 %)", "Pero con el world model sin t cae a 6 %: la Ley A tampoco transfiere ahí a 3.000 pasos."),
            ("Lo que queda abierto", "Si el salto de v4 en 18K es (a) la CE media concentrando el gradiente final en ruido alto, o (b) el camino t→AdaLN derivando sin weight decay. Test: congelar AdaLN en los últimos 3.000 pasos.")]
    y = 0.86
    for t, d in recs:
        fig.text(0.07, y, "• " + t, fontsize=12.5, weight="bold", color="#1f2a30"); fig.text(0.1, y - 0.028, "\n".join(textwrap.wrap(d, 80)), fontsize=10.5, va="top", color="#333"); y -= 0.155
    save(fig); plt.close(fig)
print("ok", OUT, os.path.getsize(OUT))
