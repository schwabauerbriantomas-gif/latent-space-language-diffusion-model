"""eval_sampler_ab — isolate sampler/protocol effects on a FIXED checkpoint (no retraining).

Configs (all on the same checkpoint, same 100 prompts, same seed):
  A  v4 sampler, prompt wrapped as <bos>..prompt<eos>  (= eval_r10 run_v1_base protocol, T0.7, 64 steps)
  B  v4 sampler, clean prompt (no <bos>/<eos>)          -> measures the protocol bug alone
  C  v5 sampler (ban <pad>/<mask>/<bos>/<unk> only; confidence as v4), clean prompt
     (C' = v5 sampler with sampled_confidence=True: measured degenerate on v4.1, kept for reference)
Each config: S1 degeneration, S2 gen-PPL dual judge (gpt2-large, pythia-1.4b), S4 drift, S6 CoLA.
Writes eval/reports/<tag>/samples.json + metrics.json (same schema as eval_r10).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch._inductor.config as _ind_cfg
_ind_cfg.compile_threads = 2  # ~500 MB per worker otherwise (see train_v5.py)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig, BPETokenizer, sample_full_parallel_v4  # noqa
from sampler_v5 import sample_full_parallel_v5  # noqa
import eval_r10 as E  # noqa  (metrics; module-level code only sets paths)

DEV = "cuda"


def get_judge(name):
    """transformers v5: dtype= instead of torch_dtype=; fp16 on GPU."""
    if name in E._JUDGES:
        return E._JUDGES[name]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(DEV).eval()
    E._JUDGES[name] = (tok, model)
    return E._JUDGES[name]


E.get_judge = get_judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mdlm_v4.1_published.pt")
    ap.add_argument("--tag", default="sampler_ab")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--configs", default="A,B,C")
    ap.add_argument("--skip-judges", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = MDLMBPEV4(MDLMConfig.from_dict(ck["config"])).to(DEV).eval()
    model.load_state_dict(ck["model_state"], strict=True)
    tok = BPETokenizer()
    prompts = E.load_jsonl("eval/prompts_r10.jsonl"); refs = E.load_jsonl("eval/refs_r10.jsonl")
    refs_text = [r["ref"] for r in refs]

    def gen(sampler, wrap):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        texts, n_eos = [], 0
        t0 = time.time()
        for i, p in enumerate(prompts):
            ids = tok.encode(p["prompt"], add_special=wrap)
            if sampler == "v4":
                out = sample_full_parallel_v4(model, tok, prompt_ids=ids, seq_len=128, n_samples=1,
                                              n_steps=args.steps, temperature=args.temp, device=DEV)[0]
            elif sampler in ("guid", "guid_off"):
                # hf_model_v4/inference_v4.generate_full_parallel: linear-t schedule, top-p 0.95,
                # frequency 0.4 / repetition 1.3 / no-repeat-bigram when guidance is on.
                from inference_v4 import generate_full_parallel
                out = generate_full_parallel(model, tok, prompt=p["prompt"], max_new_tokens=128 - len(ids),
                                             n_samples=1, n_steps=args.steps, temperature=args.temp,
                                             use_guidance=(sampler == "guid"), device=DEV)[0]
                # (generate_full_parallel truncates at <eos> internally; EOS count not tracked here)
            else:
                out, ids_out = sample_full_parallel_v5(model, tok, prompt_ids=ids, seq_len=128, n_samples=1,
                                                       n_steps=args.steps, temperature=args.temp, device=DEV,
                                                       return_ids=True)[0]
                n_eos += int(tok.eos_id in ids_out)
            texts.append(" ".join(out.split()))
            if (i + 1) % 25 == 0:
                print(f"    gen {i+1}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)
        return texts, n_eos

    for cfg in args.configs.split(","):
        sampler, wrap = {"A": ("v4", True), "B": ("v4", False), "C": ("v5", False),
                         "D": ("guid", False), "E": ("guid_off", False)}[cfg]
        tag = f"{args.tag}_{cfg}"
        outdir = f"eval/reports/{tag}"; os.makedirs(outdir, exist_ok=True)
        print(f"\n=== config {cfg}: sampler={sampler} wrap={wrap} T={args.temp} steps={args.steps} ===", flush=True)
        texts, n_eos = gen(sampler, wrap)
        json.dump(texts, open(f"{outdir}/samples.json", "w", encoding="utf-8"), ensure_ascii=False)
        rep = {"tag": tag, "ckpt": args.ckpt, "sampler": sampler, "prompt_wrapped": wrap,
               "temp": args.temp, "steps": args.steps, "seed": args.seed, "n_with_eos": n_eos}
        print("S1 ...", flush=True)
        rep["S1_degeneration"] = E.stage1_degeneration(texts)
        rep["S1_refs_baseline"] = E.stage1_degeneration(refs_text)
        if not args.skip_judges:
            print("S2 ...", flush=True); rep["S2_genppl"] = E.stage2_genppl(texts, refs_text)
            print("S4 ...", flush=True); rep["S4_drift"] = E.stage4_drift(texts, [p["prompt"] for p in prompts])
            print("S6 ...", flush=True)
            rep["S6_cola"] = round(E.cola_scores(texts), 4); rep["S6_cola_refs"] = round(E.cola_scores(refs_text), 4)
        json.dump(rep, open(f"{outdir}/metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(json.dumps({k: v for k, v in rep.items() if k != "S1_refs_baseline"}, indent=1), flush=True)
        for s in texts[:3]:
            print("  >", s[:200], flush=True)


if __name__ == "__main__":
    main()
