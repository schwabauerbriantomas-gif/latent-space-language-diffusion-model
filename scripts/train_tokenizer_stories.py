"""Train a BPE tokenizer on TinyStories (same recipe as scripts/train_tokenizer.py: ByteLevel, NFKC,
same special ids 0-4, so every MDLM/AR script keeps working). Vocab 4096: TinyStories has a small,
repetitive vocabulary — a 10K web-BPE splits common story words into pieces.

Usage: python scripts/train_tokenizer_stories.py [--vocab 4096] [--mb 300]
Output: tokenizer/bpe_tokenizer_stories.json
"""
import argparse, random, time
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from tokenizers.normalizers import NFKC, Sequence as NormalizerSequence

REPO = Path(__file__).resolve().parent.parent
SPECIAL_TOKENS = ["<pad>", "<mask>", "<bos>", "<eos>", "<unk>"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--mb", type=int, default=300, help="MB of train text to fit on")
    args = ap.parse_args()
    path = REPO / "data" / "TinyStoriesV2-GPT4-train.txt"
    texts = []
    with open(path, encoding="utf-8") as f:
        chunk = f.read(args.mb * 1024 * 1024)
    for story in chunk.split("<|endoftext|>"):
        s = story.strip()
        if s:
            texts.append(" ".join(line.strip() for line in s.splitlines() if line.strip()))
    random.seed(0); random.shuffle(texts)
    texts = texts[:400_000]
    print(f"{len(texts):,} stories, {sum(map(len, texts))/1e6:.0f}M chars", flush=True)

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = NormalizerSequence([NFKC()])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=SPECIAL_TOKENS, min_frequency=2,
                                  show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t0 = time.time(); tok.train_from_iterator(texts, trainer=trainer)
    out = REPO / "tokenizer" / f"bpe_tokenizer_stories_{args.vocab}.json"
    tok.save(str(out))
    lens = [len(tok.encode(t).ids) for t in texts[:5000]]
    print(f"trained in {time.time()-t0:.0f}s, vocab {tok.get_vocab_size():,} -> {out}")
    print(f"story length (first 5k): mean {sum(lens)/len(lens):.0f} tokens, p50 {sorted(lens)[len(lens)//2]}, "
          f"p90 {sorted(lens)[int(.9*len(lens))]}, p99 {sorted(lens)[int(.99*len(lens))]}, max {max(lens)}")
    for s in ["Once upon a time, there was a little girl named Lily.", "She loved to play outside in the sunshine."]:
        e = tok.encode(s); print(f"  {len(e.ids)} tokens: {e.tokens}")
    print("specials:", {s: tok.token_to_id(s) for s in SPECIAL_TOKENS})
