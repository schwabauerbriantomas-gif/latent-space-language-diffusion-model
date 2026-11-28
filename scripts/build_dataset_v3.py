"""build_dataset_v3 — intra-doc windows WITH a trainable document end (audit v6).

Why (measured on v4.1, 2026-11-27): <bos>/<eos> were never masked in training,
so the published checkpoint cannot emit <eos> (0/146 correct when forced,
-log p(eos|eos)=10.8). Every sample is therefore a fixed 128-token blob that
runs past the natural end of the text.

Rules (same documents, same truncation as prepare_data in train_v4.py — only
the window composition changes):
  doc -> [BOS] + ids + [EOS]                       (ids truncated to 2*seq_len if > 4*seq_len, as in v4)
  window 1 = ids[0:seq_len]; windows k = ids[k*seq_len:(k+1)*seq_len]
  last partial window: if >= min_tail tokens remain -> kept and PAD-padded
                       (PAD is only ever after EOS), else dropped.
  Tail tokens of a doc are never mixed with the next doc.

Output: data/train_tokens_v6_{seq_len}.npy (int16).  Usage: python scripts/build_dataset_v3.py
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
TOK_PATH = REPO / "tokenizer" / "bpe_tokenizer.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--min-tail", type=int, default=24, help="min tokens in a last partial window to keep it")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    L = args.seq_len

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    bos_id = tok.token_to_id("<bos>"); eos_id = tok.token_to_id("<eos>"); pad_id = tok.token_to_id("<pad>")

    input_file = DATA_DIR / "ultra_fineweb_en_1m.jsonl"
    if not input_file.exists():
        input_file = DATA_DIR / "ultra_fineweb_en.jsonl"
    output_file = Path(args.out) if args.out else DATA_DIR / f"train_tokens_v6_{L}.npy"
    tmp_file = DATA_DIR / "train_tokens_v6_tmp.npy"

    total_docs = sum(1 for _ in open(input_file, encoding="utf-8", errors="ignore"))
    print(f"{total_docs:,} docs ({input_file.name}) -> intra-doc windows of {L} with [BOS]..[EOS]", flush=True)

    max_seqs = total_docs * 4
    arr = np.memmap(str(tmp_file), dtype=np.int16, mode="w+", shape=(max_seqs, L))
    n_seqs = 0
    total_tok_kept = total_tok_seen = 0
    n_win_with_eos = n_win_padded = n_docs_short = 0
    doc_lens = []
    t0 = time.time()
    CHUNK = 2000
    chunk, processed = [], 0

    def flush(texts):
        nonlocal n_seqs, total_tok_kept, total_tok_seen, n_win_with_eos, n_win_padded, n_docs_short
        for enc in tok.encode_batch(texts):
            ids = enc.ids
            total_tok_seen += len(ids)
            if len(ids) < 8:
                continue
            if len(ids) > L * 4:
                ids = ids[:L * 2]
            doc = [bos_id] + ids + [eos_id]
            doc_lens.append(len(doc))
            if len(doc) <= L:
                n_docs_short += 1
            k = 0
            while k < len(doc):
                w = doc[k:k + L]
                if len(w) == L:
                    arr[n_seqs] = w
                else:
                    if len(w) < args.min_tail:
                        break
                    row = np.full(L, pad_id, dtype=np.int16)
                    row[:len(w)] = w
                    arr[n_seqs] = row
                    n_win_padded += 1
                n_win_with_eos += int(arr[n_seqs, :].tolist().count(eos_id) > 0)
                total_tok_kept += len(w)
                n_seqs += 1
                k += L

    with open(input_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                chunk.append(json.loads(line)["content"])
            except Exception:
                continue
            if len(chunk) >= CHUNK:
                flush(chunk); chunk = []
                processed += CHUNK
                if processed % 100000 == 0:
                    print(f"  [{processed:,}/{total_docs:,}] seqs={n_seqs:,} ({time.time()-t0:.0f}s)", flush=True)
        if chunk:
            flush(chunk)

    out = np.array(arr[:n_seqs])
    np.save(str(output_file), out)
    if tmp_file.exists():
        tmp_file.unlink()
    dl = np.array(doc_lens)
    print(f"DONE: {n_seqs:,} windows ({n_seqs*L:,} slots; {total_tok_kept:,} real tokens kept / "
          f"{total_tok_seen:,} seen = {100*total_tok_kept/max(total_tok_seen,1):.0f}%). "
          f"windows with EOS={n_win_with_eos:,} padded={n_win_padded:,} docs<=L={n_docs_short:,}", flush=True)
    print(f"doc len (incl. specials): mean={dl.mean():.0f} median={np.median(dl):.0f} "
          f"p10={np.percentile(dl,10):.0f} p90={np.percentile(dl,90):.0f} max={dl.max()}", flush=True)
    print(f"file: {output_file} {output_file.stat().st_size/1e6:.0f} MB, elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
