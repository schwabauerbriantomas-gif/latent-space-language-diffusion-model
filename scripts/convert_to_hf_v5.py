"""
convert_to_hf_v5 — package a train_v5.py checkpoint as a HuggingFace folder with an HONEST config.

Usage: python scripts/convert_to_hf_v5.py --ckpt checkpoints/r2_data_best.pt --out hf_model_v5 \
          [--ce results/audit_ce_r2_data.json] [--gen eval/reports/gen_r2_data_C/metrics.json]

Writes model.safetensors (fp32 state_dict, same layout as hf_model_v4), config.json (architecture +
the training recipe stored inside the checkpoint + measured CE/PPL when the receipts are given),
tokenizer.json, and copies of the code needed to run it (mdlm_v4_optimized.py, sampler_v5.py,
inference_v4.py). README.md is NOT generated: write it by hand from the measured receipts.
"""
import argparse, json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from mdlm_v4_optimized import MDLMConfig as MDLMConfigV4, MDLMBPEV4  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ce", default=None, help="results/audit_ce_<tag>.json (v4 held-out receipt)")
    ap.add_argument("--gen", default=None, help="eval/reports/gen_<tag>_C/metrics.json")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = MDLMConfigV4.from_dict(ck["config"])
    model = MDLMBPEV4(cfg)
    model.load_state_dict(ck["model_state"], strict=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))

    recipe = ck.get("recipe", {})
    ce = json.load(open(args.ce)) if args.ce else {}
    gen = json.load(open(args.gen)) if args.gen else {}
    config = {
        "architectures": ["MDLMBPEV4"], "model_type": "mdlm", "version": "v5-recipe (v4 architecture)",
        "d_model": cfg.d_model, "n_heads": cfg.n_heads, "n_layers": cfg.n_layers, "vocab_size": cfg.vocab_size,
        "max_seq_len": cfg.max_seq_len, "d_ff": cfg.d_ff, "dropout": cfg.dropout,
        "use_checkpointing": cfg.use_checkpointing, "torch_dtype": "float32",
        "recipe": {k: recipe.get(k) for k in ("data", "t_dist", "dropout", "mask_specials", "mask_pad_input",
                                                "no_wd_1d", "max_steps", "batch_size", "accum", "lr", "seed")},
        "measured": {
            "protocol": "scripts/eval_ce.py — held-out first 5% of data/train_tokens_v4_128.npy, t=0.5, seed 1234, 20x32",
            "ce_t0.5_v4heldout": ce.get("ce_t0.5"), "ppl_t0.5_v4heldout": ce.get("ppl_t0.5"),
            "elbo_hat_nats": ce.get("elbo_hat_nats"), "ce_vs_u": ce.get("ce_vs_u"),
            "genppl_ratio": {k: v.get("ratio_samples_over_refs") for k, v in (gen.get("S2_genppl") or {}).items()},
            "cola": gen.get("S6_cola"), "rep2": (gen.get("S1_degeneration") or {}).get("rep2"),
            "n_samples_with_eos_over_100": gen.get("n_with_eos"),
        },
        "training": {"step": ck.get("step"), "params": sum(p.numel() for p in model.parameters()),
                     "checkpoint_eval_ce": ck.get("eval_loss"), "checkpoint_eval_ppl": ck.get("ppl")},
    }
    json.dump(config, open(out / "config.json", "w"), indent=2, ensure_ascii=False)
    shutil.copy(REPO / "tokenizer" / "bpe_tokenizer.json", out / "tokenizer.json")
    for f in ("mdlm_v4_optimized.py", "sampler_v5.py", "inference_v4.py"):
        shutil.copy(REPO / "src" / f, out / f)
    print(f"saved {out/'model.safetensors'} ({config['training']['params']/1e6:.1f}M), config.json, tokenizer.json, code")
    print(json.dumps(config["measured"], indent=1))


if __name__ == "__main__":
    main()
