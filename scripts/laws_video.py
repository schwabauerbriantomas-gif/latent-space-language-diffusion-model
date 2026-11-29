"""Video: the Lean-verified MDLM laws running as Triton kernels on the v7 model.

Stage `data` (torch venv): loads a v7 checkpoint, runs the real kernels on a real TinyStories batch and records
  A) the mask kernel (src/loss_kernels.mask_and_weight) applied to a real story for a sweep of k (Law B: k ~ U{1..T});
  B) the per-token weights w = T/k over a real batch (Law B: E[w] = 1, E[w^2] = H_T — compared against the sample);
  C) the v7 model denoising a prompt-conditioned story over 128 steps (sampler_v5 logic, traced every step);
  D) the validation-CE curves of the runs found in results/*.log (ts_mdlm baseline vs v7 runs).
Stage `render` (trading venv, matplotlib): PNG frames -> ffmpeg mp4.
"""
import argparse, json, math, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
S = Path("/home/schwabauer/.hermes/profiles/deepharness/cache/scratch")
_TK = None


def stage_data(a):
    import numpy as np, torch, torch.nn.functional as F
    from mdlm_v7 import MDLMConfigV7, MDLMV7
    from mdlm_v4_optimized import BPETokenizer
    from loss_kernels import mask_and_weight
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = MDLMConfigV7.from_dict(ck["config"])
    model = MDLMV7(cfg, pad_id=1, mask_id=0).to(dev).eval()
    model.load_state_dict(ck["model_state"], strict=True)
    tok = BPETokenizer(str(REPO / "tokenizer" / "bpe_tokenizer_stories_4096.json"))
    model.pad_id, model.mask_id = tok.pad_id, tok.mask_id
    T = a.T
    g = torch.Generator(device=dev).manual_seed(7)

    # ---- B) weights over a real batch (same masking as training: protect specials, pad shown as mask)
    arr = np.load(a.valid, mmap_mode="r")
    batch = torch.from_numpy(np.array(arr[:128], dtype=np.int64)).to(dev)
    rand = torch.rand(batch.shape, device=dev, generator=g)
    k = torch.randint(1, T + 1, (batch.shape[0],), device=dev, generator=g)
    prot = torch.isin(batch, torch.tensor([tok.pad_id, tok.bos_id, tok.eos_id], device=dev))
    masked, tgt, w = mask_and_weight(batch, rand, k, prot, T, tok.mask_id, tok.pad_id, True)
    wt = w[tgt]
    H_T = sum(1.0 / i for i in range(1, T + 1))
    bins = np.logspace(0, math.log10(T), 41)
    hist, _ = np.histogram(wt.cpu().numpy(), bins=bins)
    # per-token over the MASKABLE tokens (protected specials carry w = 0 by construction): Law B says
    # E[w·1{mask}] = 1 and E[w²·1{mask}] = H_T. k is shared by a whole row, so the batch mean has std ≈ sqrt((H_T-1)/B).
    wmask = w[~prot]; row_mean = (w * tgt).sum(1) / (~prot).sum(1)
    panel_b = {"T": T, "n_targets": int(tgt.sum()), "mean_w": float(wt.mean()), "var_w": float(wt.var(unbiased=False)),
               "E_w2": float((wt ** 2).mean()), "H_T": H_T, "theory_var": H_T - 1,
               "mean_w_all": float(wmask.mean()), "E_w2_all": float((wmask ** 2).mean()), "mask_frac": float(tgt.float().mean()),
               "batch_mean_std": float(row_mean.std(unbiased=True) / math.sqrt(row_mean.numel())), "n_rows": int(row_mean.numel()),
               "E_w2_std": float((((w ** 2) * tgt).sum(1) / (~prot).sum(1)).std(unbiased=True) / math.sqrt(row_mean.numel())),
               "bins": bins.tolist(), "hist": hist.tolist(),
               "mask_rate_by_k": [[int(kk), float(tgt[ii].sum() / (~prot[ii]).sum())] for ii, kk in enumerate(k[:16].tolist())],
               "k16": k[:16].tolist(), "w16": (T / k[:16].float()).tolist()}

    # ---- A) mask kernel on one real story, sweep of k (fixed rand so masks nest visually)
    story = batch[1:2].clone()
    L = story.shape[1]
    prot_s = torch.isin(story, torch.tensor([tok.pad_id, tok.bos_id, tok.eos_id], device=dev))
    rand_s = torch.rand(story.shape, device=dev, generator=g)
    toks = [tok.decode([int(t)]) if int(t) not in (tok.pad_id, tok.bos_id, tok.eos_id) else
            {tok.pad_id: "<pad>", tok.bos_id: "<bos>", tok.eos_id: "<eos>"}[int(t)] for t in story[0]]
    sweep = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 1000, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
    panel_a = {"tokens": toks, "frames": []}
    for kk in sweep:
        ks = torch.tensor([kk], device=dev)
        m, tg, _ = mask_and_weight(story, rand_s, ks, prot_s, T, tok.mask_id, tok.pad_id, True)
        panel_a["frames"].append({"k": kk, "rate": kk / T, "shown_masked": (m[0] == tok.mask_id).cpu().tolist(),
                                  "target": tg[0].cpu().tolist()})

    # ---- C) denoising trace (sampler_v5 logic, every step recorded)
    import torch.nn.functional as F
    prompt = a.prompt
    ids = tok.encode(prompt, add_special=False)
    n_samples, seq_len, n_steps, temperature = 1, 256, a.steps, 0.7
    torch.manual_seed(42)
    banned = [tok.pad_id, tok.mask_id, tok.bos_id, tok.unk_id]
    full = torch.full((n_samples, seq_len), tok.mask_id, dtype=torch.long, device=dev)
    full[:, :len(ids)] = torch.tensor(ids[:seq_len], dtype=torch.long, device=dev)
    prompt_len = len(ids)
    is_masked = (full == tok.mask_id); total_masked = is_masked.sum(dim=1)
    steps = torch.arange(0, n_steps + 1, device=dev, dtype=torch.float32)
    cumfrac = 0.5 * (1.0 - torch.cos(torch.pi * steps / n_steps)); delta = cumfrac[1:] - cumfrac[:-1]
    trace = [(0, full[0].cpu().tolist(), None)]
    with torch.no_grad():
        for step in range(n_steps):
            remaining = is_masked.sum(dim=1)
            if remaining.max() == 0:
                break
            t = (remaining.float() / total_masked.clamp(min=1).float()).clamp(min=1e-3, max=1.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(full, t)
            logits = logits.float() / temperature
            logits[..., banned] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).squeeze(-1).reshape(n_samples, seq_len)
            conf = probs.max(dim=-1)[0].masked_fill(~is_masked, -1.0)
            n_un = torch.clamp((delta[step] * total_masked.float()).round().long(), min=1)
            n_un = torch.min(n_un, remaining); k_max = int(n_un.max().item())
            if k_max == 0:
                continue
            top_conf, top_idx = conf.topk(k_max, dim=1)
            within = torch.arange(k_max, device=dev).unsqueeze(0) < n_un.unsqueeze(1)
            sel = (top_conf >= 0) & within
            tokn = torch.gather(sampled, 1, top_idx.clamp(min=0))
            ib = torch.arange(n_samples, device=dev).unsqueeze(1).expand(-1, k_max)[sel]
            full[ib, top_idx[sel]] = tokn[sel]
            is_masked = (full == tok.mask_id)
            trace.append((step + 1, full[0].cpu().tolist(), float(is_masked.float().mean())))
    used = sorted({i for _, ids, _ in trace for i in ids})
    vocab = {str(i): (tok.decode([i]).replace("▁", " ") if i not in (tok.mask_id, tok.pad_id, tok.bos_id, tok.eos_id) else "") for i in used}
    panel_c = {"vocab": vocab, "prompt": prompt, "prompt_len": prompt_len, "mask_id": tok.mask_id, "pad_id": tok.pad_id, "eos_id": tok.eos_id,
               "bos_id": tok.bos_id, "trace": trace,
               "final_text": tok.decode([i for i in trace[-1][1] if i not in (tok.mask_id, tok.pad_id, tok.bos_id)])}

    # ---- D) validation curves
    panel_d = {}
    for tag in a.curves.split(","):
        p = REPO / "results" / f"{tag}.log"
        if not p.exists():
            continue
        pts = []
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.search(r"val CE@t=[\d.]+=(\d+\.\d+) PPL=[\d.]+ \(step (\d+[\d,]*)\)", line)
            if m:
                pts.append((int(m.group(2).replace(",", "")), float(m.group(1))))
        panel_d[tag] = pts
    out = {"ckpt": a.ckpt, "step": ck.get("step"), "eval_loss": ck.get("eval_loss"), "params": sum(p.numel() for p in model.parameters()),
           "A": panel_a, "B": panel_b, "C": panel_c, "D": panel_d}
    json.dump(out, open(S / "laws_video_data.json", "w"))
    print(f"data written: A {len(panel_a['frames'])} frames x {L} tokens | B n={panel_b['n_targets']} per-token E[w]={panel_b['mean_w_all']:.4f} (Lean 1) "
          f"E[w^2]={panel_b['E_w2_all']:.3f} (Lean H_T={panel_b['H_T']:.3f}) | C {len(trace)} steps | D { {k: len(v) for k, v in panel_d.items()} }")
    print("final story:", panel_c["final_text"][:300])


def stage_render(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyBboxPatch, Rectangle
    d = json.load(open(S / "laws_video_data.json"))
    A, B, C, D = d["A"], d["B"], d["C"], d["D"]
    frames_dir = S / "laws_frames"; frames_dir.mkdir(exist_ok=True)
    if not a.only:
        for f in frames_dir.glob("*.png"):
            f.unlink()
    CREAM, GREEN, DARKG, ROSE, BLUE, GREY = "#F9F0E7", "#5F9937", "#003E2D", "#E27A8A", "#3E7CB1", "#8a8a8a"
    plt.rcParams["font.family"] = "DejaVu Sans Mono"
    W, H = 19.2, 10.8
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=CREAM)
    axA = fig.add_axes([0.03, 0.53, 0.44, 0.31]); axB = fig.add_axes([0.53, 0.53, 0.44, 0.31])
    axC = fig.add_axes([0.03, 0.05, 0.94, 0.40]); axD = fig.add_axes([0.08, 0.10, 0.84, 0.70])
    for ax in (axA, axB, axC, axD):
        ax.set_facecolor(CREAM); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    def header(txt, sub):
        fig.text(0.03, 0.965, txt, fontsize=22, color=DARKG, weight="bold")
        fig.text(0.03, 0.925, sub, fontsize=13, color=DARKG)

    def draw_A(fr, title):
        axA.clear(); axA.set_facecolor(CREAM); axA.set_xticks([]); axA.set_yticks([])
        for sp in axA.spines.values(): sp.set_visible(False)
        axA.set_xlim(0, 1); axA.set_ylim(0, 1)
        axA.set_title(title, fontsize=13, color=DARKG, loc="left")
        toks = A["tokens"]; n = len(toks); shown = toks[:96]
        cols = 12; cw, ch = 1 / cols, 1 / 8
        for i, (tk, mk, tg) in enumerate(zip(shown, fr["shown_masked"][:96], fr["target"][:96])):
            r, c = divmod(i, cols)
            color = ROSE if mk else (GREY if tk == "<pad>" else GREEN)
            axA.add_patch(FancyBboxPatch((c * cw + 0.004, 1 - (r + 1) * ch + 0.004), cw - 0.008, ch - 0.008,
                                         boxstyle="round,pad=0,rounding_size=0.006", fc=color, ec="none", alpha=0.9))
            label = tk.replace("▁", " ")[:6]
            axA.text(c * cw + cw / 2, 1 - (r + 1) * ch + ch / 2, label, ha="center", va="center", fontsize=7,
                     color="white" if (mk or tk != "<pad>") else CREAM, fontweight="bold" if mk else "normal")
        axA.text(0, -0.06, f"k = {fr['k']}  →  tasa de máscara k/T = {fr['rate']:.3f}   (T = {B['T']}; rosa = enmascarado)", fontsize=11, color=DARKG, transform=axA.transAxes)
        axA.text(0, -0.13, "kernel Triton mask_and_weight · historia real de validación · misma semilla, máscaras anidadas", fontsize=9.5, color=GREY, transform=axA.transAxes)

    def draw_B(progress, title):
        axB.clear(); axB.set_facecolor(CREAM)
        for sp in axB.spines.values(): sp.set_visible(False)
        axB.set_xscale("log"); axB.set_xlim(1, B["T"]); axB.set_ylim(0, 1.1 * max(B["hist"]))
        axB.set_title(title, fontsize=13, color=DARKG, loc="left")
        bins = np.array(B["bins"]); hist = np.array(B["hist"]) * progress
        axB.bar(bins[:-1], hist, width=np.diff(bins) * 0.92, align="edge", color=GREEN, ec="none")
        axB.axvline(1.0, color=DARKG, lw=2, ls="--", label="w = 1  (Lean: E[w·1{mask}] = 1)")
        axB.axvline(B["mean_w"], color=ROSE, lw=2, label=f"media sobre objetivos = {B['mean_w']:.2f}  (= 1 / tasa de máscara)")
        axB.legend(fontsize=10, loc="upper right", frameon=True, facecolor="white", edgecolor=GREEN)
        axB.set_xlabel("peso por token  w = T/k   (k ~ U{1..T}, T = %d)  — escala log" % B["T"], fontsize=10, color=DARKG)
        axB.tick_params(colors=DARKG, labelsize=9)
        axB.text(0.98, 0.62, f"por token enmascarable ({B['n_rows']} filas, un k por fila):\n  E[w·1{{mask}}]   empírico = {B['mean_w_all']:.3f} ± {B['batch_mean_std']:.3f}    Lean = 1\n  E[w²·1{{mask}}]  empírico = {B['E_w2_all']:.3f} ± {B['E_w2_std']:.3f}    Lean = H_T = {B['H_T']:.3f}\n  Var[w·1{{mask}}] = H_T − 1 = {B['theory_var']:.3f}  (varianza infinita en tiempo continuo)\nsobre los {B['n_targets']:,} objetivos: media {B['mean_w']:.2f}, var {B['var_w']:.2f}",
                 transform=axB.transAxes, ha="right", va="top", fontsize=10.5, color=DARKG,
                 bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=GREEN, lw=1.2))
        for sp in ("bottom", "left"): axB.spines[sp].set_visible(True); axB.spines[sp].set_color(GREY)

    def draw_C(step_idx, title):
        axC.clear(); axC.set_facecolor(CREAM); axC.set_xticks([]); axC.set_yticks([])
        for sp in axC.spines.values(): sp.set_visible(False)
        axC.set_xlim(0, 1); axC.set_ylim(0, 1)
        axC.set_title(title, fontsize=13, color=DARKG, loc="left")
        step, ids, frac = C["trace"][step_idx]
        toks = [("", "")] * len(ids)
        for i, t in enumerate(ids):
            if t == C["mask_id"]: s, kind = "▓", "mask"
            elif t == C["pad_id"]: s, kind = "·", "pad"
            elif t == C["bos_id"]: s, kind = "", "special"
            elif t == C["eos_id"]: s, kind = "<eos>", "eos"
            else:
                s = C["vocab"].get(str(t), "?"); kind = "prompt" if i < C["prompt_len"] else "gen"
            toks[i] = (s, kind)
        # cut at <eos> for display
        if any(k == "eos" for _, k in toks):
            toks = toks[: [k for _, k in toks].index("eos") + 1]
        colors = {"mask": ROSE, "pad": CREAM, "prompt": BLUE, "gen": GREEN, "eos": DARKG, "special": CREAM}
        # token-level layout (monospace: width = nchars * char_w)
        y, line_h, x0, char_w = 0.86, 0.115, 0.01, 0.0148
        rows, cur, width = [], [], 0
        for s, kind in toks:
            if width + len(s) > 60:
                rows.append(cur); cur, width = [], 0
            cur.append((s, kind)); width += len(s)
        rows.append(cur)
        y = 0.84
        for row in rows:
            x = x0
            for s, kind in row:
                if s:
                    axC.add_patch(Rectangle((x, y - 0.035), len(s) * char_w, 0.062, fc=colors[kind], ec="none", alpha=0.95 if kind != "pad" else 0.4))
                    axC.text(x + len(s) * char_w / 2, y - 0.004, s, ha="center", va="center", fontsize=11.5,
                             color="white" if kind in ("mask", "prompt", "gen", "eos") else GREY)
                x += len(s) * char_w
            y -= line_h
        masked_frac = sum(1 for _, k in toks if k == "mask") / max(1, len(toks))
        axC.add_patch(Rectangle((0.01, 0.02), 0.98, 0.025, fc="#e3d9cc", ec="none"))
        axC.add_patch(Rectangle((0.01, 0.02), 0.98 * (1 - masked_frac), 0.025, fc=GREEN, ec="none"))
        axC.text(0.01, 0.005, f"revelado {100*(1-masked_frac):.0f}%  ·  paso {step}/{len(C['trace'])-1}  ·  t = fracción enmascarada (el modelo v7 NO lo recibe: Ley A)", fontsize=10, color=DARKG, transform=axC.transAxes)

    def draw_D(title):
        axD.clear(); axD.set_facecolor(CREAM)
        labels = {"ts_train_mdlm": "v4 (8 capas, con camino t→AdaLN) · pérdida media", "ts_v7_notT": "v7 (12 capas, SIN camino t) · pérdida media",
                  "ts_v7_elbo": "v7 (12 capas, SIN camino t) · ELBO exacto (kernel Triton)"}
        cols = {"ts_train_mdlm": GREY, "ts_v7_notT": GREEN, "ts_v7_elbo": ROSE}
        for tag, pts in D.items():
            if not pts: continue
            xs, ys = zip(*pts)
            axD.plot(xs, ys, color=cols.get(tag, "k"), lw=2.5, label=f"{labels.get(tag, tag)}  —  última CE {ys[-1]:.3f} (paso {xs[-1]:,})")
        axD.set_xlabel("pasos de optimización", fontsize=12, color=DARKG); axD.set_ylabel("CE @ t=0.5 (held-out, semilla 1234)", fontsize=12, color=DARKG)
        axD.tick_params(colors=DARKG, labelsize=10); axD.grid(alpha=0.25)
        axD.legend(fontsize=11, loc="upper right", frameon=True, facecolor="white", edgecolor=GREEN)
        axD.set_title(title, fontsize=13, color=DARKG, loc="left")

    nA = len(A["frames"])
    # timeline: part1 = 2 frames per k (nA*2) with B growing; part2 = denoising (every 2nd step, 2 frames); part3 = curves (12 frames)
    frames = []
    for i in range(nA):
        for _ in range(2):
            frames.append(("A", i, min(1.0, (i + 1) / nA * 1.0)))
    n_trace = len(C["trace"])
    for i in range(0, n_trace, 2):
        frames.append(("C", i, None)); frames.append(("C", i, None))
    for _ in range(14):
        frames.append(("D", None, None))
    frames = list(enumerate(frames))
    if a.only:
        frames = [f for f in frames if f[1][0] == a.only]
    for fi, (kind, idx, prog) in frames:
        header("MDLM v7 — leyes verificadas en Lean 4, ejecutadas como kernels Triton (RTX 3090)",
               f"modelo {d['params']/1e6:.1f}M parámetros · checkpoint paso {d['step']:,} · CE@0.5 = {d['eval_loss']:.3f}")
        draw_A(A["frames"][-1] if kind != "A" else A["frames"][idx], "A · Ley B: muestreo del nivel de ruido  k ~ U{1..T}")
        draw_B(1.0 if kind != "A" else prog, "B · Ley B: pesos por token w = T/k (kernel `weighted_ce`, batch real 128×256)")
        draw_C(n_trace - 1 if kind != "C" else min(idx, n_trace - 1), "C · Ley A: el modelo v7 denoisea sin recibir t (12 capas, sin AdaLN)")
        if kind == "D":
            draw_D("D · mismo presupuesto (20K pasos, 655M tokens, 28.8M parámetros): CE de validación")
            axA.set_visible(False); axB.set_visible(False); axC.set_visible(False); axD.set_visible(True)
        else:
            axD.set_visible(False); axA.set_visible(True); axB.set_visible(True); axC.set_visible(True)
        fig.savefig(frames_dir / f"f{fi:04d}.png", dpi=100, facecolor=CREAM)
        if kind == "D":
            axD.set_visible(False)
    plt.close(fig)
    print(f"frames: {len(frames)} -> {frames_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "render"], required=True)
    ap.add_argument("--ckpt", default=str(REPO / "checkpoints" / "ts_v7_notT_best.pt"))
    ap.add_argument("--valid", default=str(S / "ts_valid_256.npy"))
    ap.add_argument("--prompt", default="Once upon a time, there was a little girl named Lily.")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--curves", default="ts_train_mdlm,ts_v7_notT,ts_v7_elbo")
    ap.add_argument("--only", default="", help="render only this panel's frames (A, C or D) — keeps frame indices")
    a = ap.parse_args()
    (stage_data if a.stage == "data" else stage_render)(a)
