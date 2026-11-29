"""
eval_stories — compare MDLM and AR checkpoints on TinyStories with the SAME protocol.

Per checkpoint: (a) CE on data/ts_valid_<L>.npy (MDLM: masked CE at t=0.5 with pad/bos/eos protected,
as eval_ce; AR: next-token CE over non-pad targets — the two CEs are NOT the same quantity, the
judged generation is the fair comparison); (b) generation from eval/prompts_stories.jsonl with the
MDLM sampler v5 (ban of specials, <eos> allowed, ranking = max-prob) or AR sampling (T=0.7, stop at
<eos>), same prompt prefix; (c) judges from scripts/eval_r10: gen-PPL vs eval/refs_stories.jsonl,
CoLA, degeneration, share of samples ending in <eos>, mean words.

Usage:
  python scripts/eval_stories.py --ckpt checkpoints/ts_mdlm_best.pt --kind mdlm --tag ts_mdlm \
      --tokenizer tokenizer/bpe_tokenizer_stories_4096.json --seq-len 256 --steps 128
  python scripts/eval_stories.py --ckpt checkpoints/ar_ts_best.pt --kind ar --tag ts_ar ...
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import eval_r10 as E  # noqa
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig  # noqa
from sampler_v5 import sample_full_parallel_v5  # noqa
from ar_control import ARControlModel, ARConfig, BPETokenizer  # noqa

DEV = "cuda"


@torch.no_grad()
def mdlm_ce(model, arr, tok, n_batches=40, bs=32, t=0.5, seed=1234):
    g = torch.Generator(device=DEV).manual_seed(seed)
    prot = torch.tensor([tok.pad_id, tok.bos_id, tok.eos_id], device=DEV)
    tot = n = 0
    for i in range(n_batches):
        bt = torch.from_numpy(np.ascontiguousarray(arr[i * bs:(i + 1) * bs])).long().to(DEV)
        mp = (torch.rand(bt.shape, device=DEV, generator=g) < t) & ~torch.isin(bt, prot)
        tt = torch.full((bt.shape[0],), t, device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(torch.where(mp, tok.mask_id, bt), tt, return_pre_proj=True)
        sel = mp.reshape(-1)
        hm = hidden.reshape(-1, hidden.shape[-1])[sel]
        logits = F.linear(hm.float(), model.token_emb.weight.float())        # same tied head as train_v5
        loss = F.cross_entropy(logits, bt.reshape(-1)[sel], reduction="sum")
        tot += loss.item(); n += sel.sum().item()
    return tot / n


@torch.no_grad()
def ar_ce(model, arr, tok, n_batches=40, bs=32):
    tot = n = 0
    for i in range(n_batches):
        bt = torch.from_numpy(np.ascontiguousarray(arr[i * bs:(i + 1) * bs])).long().to(DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(bt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), bt[:, 1:].reshape(-1),
                               ignore_index=tok.pad_id, reduction="sum")
        tot += loss.item(); n += (bt[:, 1:] != tok.pad_id).sum().item()
    return tot / n


@torch.no_grad()
def ar_sample(model, tok, prompt, max_new=200, temp=0.7, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = [tok.bos_id] + tok.encode(prompt, add_special=False)
    n0 = len(out)
    for _ in range(max_new):
        x = torch.tensor([out[-(model.config.max_seq_len - 1):]], device=DEV)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[0, -1].float()
        p = F.softmax(logits / temp, -1)
        for sid in (tok.pad_id, tok.mask_id, tok.bos_id, tok.unk_id):
            p[sid] = 0
        nxt = int(torch.multinomial(p / p.sum(), 1, generator=g))
        out.append(nxt)
        if nxt == tok.eos_id:
            break
    return tok.decode(out[n0:]), tok.eos_id in out[n0:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", choices=["mdlm", "ar"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tokenizer", default=str(REPO / "tokenizer" / "bpe_tokenizer_stories_4096.json"))
    ap.add_argument("--data", default=None, help="valid npy (default data/ts_valid_{seq_len}.npy)")
    ap.add_argument("--prompts", default=str(REPO / "eval" / "prompts_stories.jsonl"))
    ap.add_argument("--refs", default=str(REPO / "eval" / "refs_stories.jsonl"))
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=128, help="MDLM sampling steps")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-judges", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    tok = BPETokenizer(args.tokenizer)
    if args.kind == "mdlm":
        if ck.get("version") == "v7" or "time_cond" in ck.get("config", {}):
            from mdlm_v7 import MDLMConfigV7, MDLMV7
            model = MDLMV7(MDLMConfigV7.from_dict(ck["config"])).to(DEV).eval()
        else:
            model = MDLMBPEV4(MDLMConfig.from_dict(ck["config"])).to(DEV).eval()
        model.load_state_dict(ck["model_state"], strict=True)
    else:
        cfg = ARConfig(vocab_size=ck["config"]["vocab_size"], d_model=ck["config"]["d_model"], n_heads=ck["config"]["n_heads"],
                       n_layers=ck["config"]["n_layers"], max_seq_len=ck["config"]["max_seq_len"], d_ff=ck["config"]["d_ff"],
                       dropout=0.0)
        model = ARControlModel(cfg, pad_id=tok.pad_id).to(DEV).eval()
        model.load_state_dict(ck["model_state"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    data = args.data or str(REPO / "data" / f"ts_valid_{args.seq_len}.npy")
    arr = np.load(data, mmap_mode="r")
    ce = mdlm_ce(model, arr, tok) if args.kind == "mdlm" else ar_ce(model, arr, tok)
    print(f"{args.tag}: {n_params/1e6:.1f}M params, CE on {Path(data).name} = {ce:.4f} (PPL {math.exp(ce):.2f}, kind={args.kind})", flush=True)

    prompts = E.load_jsonl(args.prompts)
    refs = [r.get("ref", r.get("prompt", "")) for r in E.load_jsonl(args.refs)]
    texts, n_eos, raw_ids = [], 0, []
    torch.manual_seed(args.seed)          # sampler_v5 draws from the global torch RNG
    t0 = time.time()
    for i, p in enumerate(prompts):
        if args.kind == "mdlm":
            ids = tok.encode(p["prompt"], add_special=False)
            out, full = sample_full_parallel_v5(model, tok, prompt_ids=ids, seq_len=args.seq_len, n_samples=1,
                                                n_steps=args.steps, temperature=args.temp,
                                                ban_specials=True, return_ids=True, return_full=True)
            txt, ids_out = out[0]
            raw_ids.append(full[0].cpu().tolist())
            txt = txt.strip(); has_eos = bool((full[0, len(ids):] == tok.eos_id).any())
        else:
            txt, has_eos = ar_sample(model, tok, p["prompt"], seed=args.seed + i)
        texts.append(txt.strip()); n_eos += int(has_eos)
        if (i + 1) % 10 == 0:
            print(f"  gen {i+1}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)
    rep = {"tag": args.tag, "kind": args.kind, "ckpt": args.ckpt, "params": n_params, "ce": round(ce, 4), "ppl": round(math.exp(ce), 2),
           "steps": args.steps if args.kind == "mdlm" else None, "temp": args.temp, "seed": args.seed,
           "n_prompts": len(prompts), "n_with_eos": n_eos, "mean_words": round(sum(len(t.split()) for t in texts) / len(texts), 1),
           "S1_degeneration": E.stage1_degeneration(texts), "S1_refs_baseline": E.stage1_degeneration(refs)}
    print(f"  S1 done: {json.dumps(rep['S1_degeneration'])}", flush=True)
    if not args.skip_judges:
        print("  S2 ...", flush=True); rep["S2_genppl"] = E.stage2_genppl(texts, refs)
        print("  S6 ...", flush=True); rep["S6_cola"] = round(E.cola_scores(texts), 4); rep["S6_cola_refs"] = round(E.cola_scores(refs), 4)
    out_dir = REPO / "eval" / "reports" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out_dir / "metrics.json", "w"), indent=1)
    json.dump({"texts": texts, "ids": raw_ids}, open(out_dir / "samples.json", "w"))
    print(json.dumps({k: v for k, v in rep.items() if k != "S1_refs_baseline"}, indent=1), flush=True)
    for t_ in texts[:5]:
        print("  >", t_[:300].replace("\n", " "))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
