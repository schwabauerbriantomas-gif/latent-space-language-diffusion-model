"""A/B: AR loop-breakers transplanted to the MDLM sampler (ts_mdlm 29M, 60 prompts, same seed).
Run: HF_HOME=... HF_HUB_OFFLINE=1 python scripts/ab_loops.py [--configs base,rep,ngram,repngram,remask,all]"""
import argparse, json, sys, time
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import torch
from mdlm_v4_optimized import MDLMBPEV4, MDLMConfig
from sampler_v6 import sample_full_parallel_v6
import eval_r10 as E
from ar_control import BPETokenizer  # noqa: E402  (same loader as eval_stories.py)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/ck_ts_mdlm.pt")
ap.add_argument("--tokenizer", default="tokenizer/bpe_tokenizer_stories_4096.json")
ap.add_argument("--steps", type=int, default=128); ap.add_argument("--seq-len", type=int, default=256)
ap.add_argument("--temp", type=float, default=0.7); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--configs", default="base,rep,ngram,repngram,remask,all")
ap.add_argument("--out", default="results/ab_loops.json")
args = ap.parse_args()
torch.manual_seed(args.seed)
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = MDLMBPEV4(MDLMConfig.from_dict(ck["config"])).cuda().eval(); model.load_state_dict(ck["model_state"], strict=True)
tok = BPETokenizer(args.tokenizer)
prompts = [p["prompt"] for p in E.load_jsonl("eval/prompts_stories.jsonl")][:60]
refs = [r.get("ref", r.get("prompt", "")) for r in E.load_jsonl("eval/refs_stories.jsonl")]
CFG = {"base": {}, "rep": {"rep_penalty": 1.3}, "ngram": {"no_repeat_ngram": 3},
       "repngram": {"rep_penalty": 1.3, "no_repeat_ngram": 3}, "remask": {"remask_loops": 5},
       "all": {"rep_penalty": 1.3, "no_repeat_ngram": 3, "remask_loops": 5},
       "cfg15": {"cfg_scale": 1.5}, "cfg20": {"cfg_scale": 2.0}}
report = json.load(open(args.out)) if __import__("os").path.exists(args.out) else {}
for name in args.configs.split(","):
    t0 = time.time(); texts, n_eos, reps2, d2 = [], 0, [], []
    for p in prompts:
        ids = tok.encode(p, add_special=False)
        out, full = sample_full_parallel_v6(model, tok, prompt_ids=ids, seq_len=args.seq_len, n_samples=1, n_steps=args.steps,
                                            temperature=args.temp, return_full=True, **CFG[name])
        texts.append(out[0]); n_eos += int(tok.eos_id in full[0, len(ids):].tolist())
        w = out[0].lower().split()[len(p.split()):]
        reps2.append(1 - len(set(zip(w, w[1:]))) / max(len(w) - 1, 1)); d2.append(E.distinct_n(w, 2))
    gen_s = (time.time() - t0) / len(prompts)
    s = E.text_ppl("gpt2-large", texts); r = E.text_ppl("gpt2-large", refs)
    report[name] = {"genppl_gpt2": round(s, 2), "ratio": round(s / r, 3), "cola": round(E.cola_scores(texts), 3),
                    "rep2": round(sum(reps2) / len(reps2), 3), "distinct2": round(sum(d2) / len(d2), 3),
                    "n_eos": n_eos, "mean_words": round(sum(len(t.split()) for t in texts) / len(texts), 1),
                    "sec_per_story": round(gen_s, 2)}
    print(name, report[name], flush=True)
    json.dump(report, open(args.out, "w"), indent=1)
    if name in ("base", "all"):
        json.dump([{"prompt": p, "text": t} for p, t in zip(prompts, texts)], open(f"eval/reports/ab_loops_{name}.json", "w"), indent=1)
