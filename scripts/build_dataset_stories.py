"""build_dataset_stories — TinyStories -> windows of [BOS] ... [EOS] (+ PAD only after EOS).

Supersedes the October draft (10K web tokenizer, 128 window, tail filled with repeated EOS).
Same packing rules as build_dataset_v3 (intra-document windows, trainable document end); input is the
raw TinyStories txt (stories separated by '<|endoftext|>'), lines of a story joined with spaces.
Tokenized with tokenizer/bpe_tokenizer_stories_4096.json (ids: pad 0, mask 1, bos 2, eos 3, unk 4).

Outputs: data/ts_train_{L}.npy, data/ts_valid_{L}.npy  (int16). Held-out = the official TinyStories
validation file (never seen in training).

Usage: python scripts/build_dataset_stories.py [--seq-len 256] [--min-tail 32]
"""
import argparse, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"


def stories(path):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if "<|endoftext|>" in line:
                s = " ".join("".join(buf).replace("<|endoftext|>", " ").split())
                if s:
                    yield s
                buf = []
    tail = " ".join("".join(buf).split())
    if tail:
        yield tail


def build(tok, path, L, min_tail, out_file):
    texts = list(stories(path))
    n = len(texts)
    # disk-backed worst case (n*4 windows would be 5.6 GB of RAM for the train set on a 9.9 GB box)
    tmp = out_file.parent / (out_file.name + ".tmp")
    arr = np.memmap(str(tmp), dtype=np.int16, mode="w+", shape=(n * 4, L))
    k = kept = seen = with_eos = padded = 0
    t0 = time.time()
    B = 4096
    for i in range(0, n, B):
        for enc in tok.encode_batch(texts[i:i + B]):
            ids = enc.ids
            seen += len(ids)
            if len(ids) < 8:
                continue
            doc = [2] + ids + [3]                     # [BOS] ... [EOS]
            j = 0
            while j < len(doc):
                w = doc[j:j + L]
                if len(w) == L:
                    arr[k] = w
                else:
                    if len(w) < min_tail:
                        break
                    row = np.full(L, 0, dtype=np.int16); row[:len(w)] = w
                    arr[k] = row; padded += 1
                with_eos += int(3 in arr[k].tolist())
                kept += min(len(w), L)
                k += 1
                j += L
        if (i // B) % 100 == 0:
            print(f"  {i+B:,}/{n:,} stories -> {k:,} windows ({time.time()-t0:.0f}s)", flush=True)
    out = np.array(arr[:k])
    del arr; tmp.unlink(missing_ok=True)
    np.save(str(out_file), out)
    lens = (out != 0).sum(1)
    print(f"{out_file.name}: {k:,} windows x {L} = {k*L:,} slots; {kept:,} real tokens kept / {seen:,} seen "
          f"({100*kept/max(seen,1):.0f}%); windows with EOS {with_eos:,} ({100*with_eos/max(k,1):.0f}%), "
          f"padded {padded:,}; mean real len {lens.mean():.0f}; {time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--min-tail", type=int, default=32)
    ap.add_argument("--tokenizer", default=str(REPO / "tokenizer" / "bpe_tokenizer_stories_4096.json"))
    ap.add_argument("--train-file", default=str(DATA / "TinyStoriesV2-GPT4-train.txt"),
                    help="copy it to ext4 first: reading 2.2 GB line-by-line through 9p takes ~1 h (~140 KB/s)")
    ap.add_argument("--valid-file", default=str(DATA / "TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--out-dir", default=str(DATA),
                    help="where to write the .npy (use ext4 scratch for the 1.2 GB train file: /mnt/d writes at ~2.5 MB/s over 9p)")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    ids = {s: tok.token_to_id(s) for s in ["<pad>", "<mask>", "<bos>", "<eos>"]}
    assert ids == {"<pad>": 0, "<mask>": 1, "<bos>": 2, "<eos>": 3}, ids
    L = a.seq_len
    out_dir = Path(a.out_dir)
    build(tok, Path(a.valid_file), L, a.min_tail, out_dir / f"ts_valid_{L}.npy")
    build(tok, Path(a.train_file), L, a.min_tail, out_dir / f"ts_train_{L}.npy")
