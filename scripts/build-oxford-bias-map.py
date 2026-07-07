"""
Build per-tokenizer Oxford 3000 token-ID bias maps for Phase 2.

For each Oxford 3000 word, generate token-variant set (strict mode per plan):
  - " word"    leading-space variant (most common in mid-sentence text)
  - "Word"     sentence-initial capitalized
  - " Word"    capitalized after quote/punctuation

Then tokenize each variant through the model's tokenizer and union all
resulting token IDs into the bias map.

Configurable via environment variables (mirrors extract-hsk-tokens.py pattern):
  TOKENIZER_REPO   HF repo id (e.g. moonshotai/Kimi-K2.6)
  TOKEN_SUFFIX     output filename suffix (e.g. .kimi)
  USE_AUTO         "1" to use AutoTokenizer with trust_remote_code (for Kimi,
                   Minimax, Nemotron-style custom tokenizers). Default uses
                   the Rust tokenizers library (fast, works for any model that
                   publishes tokenizer.json).

Output:
  data/oxford-3000-{TOKEN_SUFFIX or 'default'}.json
"""
import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DATA = Path(__file__).parent.parent / "data"
WORDS_FILE = DATA / "oxford-3000.txt"
REPO = os.environ.get("TOKENIZER_REPO", "openai/gpt-oss-120b")
SUFFIX = os.environ.get("TOKEN_SUFFIX", "")
USE_AUTO = os.environ.get("USE_AUTO", "") == "1"


def load_words():
    words = []
    for line in WORDS_FILE.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and " " not in w:
            words.append(w)
    return words


def variants_for_word(word):
    """Strict variant set: leading-space and capitalized forms only.
    No inflections (per plan: clean methodological story = 'we biased Oxford 3000 exactly')."""
    cap = word[0].upper() + word[1:] if len(word) > 0 else word
    return [
        f" {word}",   # mid-sentence
        f"{cap}",     # sentence start (no leading space)
        f" {cap}",    # after comma, quote, etc.
    ]


def load_tokenizer():
    if USE_AUTO:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(REPO, trust_remote_code=True), "AutoTokenizer"
    else:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        path = hf_hub_download(repo_id=REPO, filename="tokenizer.json")
        return Tokenizer.from_file(path), "FastTokenizer"


def encode_tokens(tok, text, mode):
    """Encode text to a list of token IDs. Handle both APIs."""
    if mode == "FastTokenizer":
        enc = tok.encode(text, add_special_tokens=False)
        return list(enc.ids)
    else:
        return tok.encode(text, add_special_tokens=False)


def main():
    print(f"Loading tokenizer from {REPO}...")
    tok, mode = load_tokenizer()
    if mode == "FastTokenizer":
        vocab_size = tok.get_vocab_size()
    else:
        vocab_size = getattr(tok, "vocab_size", None)
    print(f"  mode={mode}, vocab size={vocab_size}")

    words = load_words()
    print(f"Oxford 3000 single-word entries: {len(words)}")

    word_to_variant_tokens = {}
    all_ids = set()
    single_token_words = 0
    multi_token_words = 0

    for word in words:
        variant_tokens = {}
        for variant in variants_for_word(word):
            ids = encode_tokens(tok, variant, mode)
            variant_tokens[variant] = ids
            all_ids.update(ids)
        word_to_variant_tokens[word] = variant_tokens
        # Heuristic: if the most-common variant (leading-space form) is one token, count as single
        leading_space_ids = variant_tokens.get(f" {word}", [])
        if len(leading_space_ids) == 1:
            single_token_words += 1
        else:
            multi_token_words += 1

    print(f"  single-token (leading-space): {single_token_words}")
    print(f"  multi-token (leading-space):  {multi_token_words}")
    print(f"  TOTAL unique token IDs:       {len(all_ids)}")

    out_file = DATA / f"oxford-3000{SUFFIX}.json"
    out_file.write_text(json.dumps({
        "word_to_variant_tokens": word_to_variant_tokens,
        "all_unique_token_ids": sorted(all_ids),
        "total_unique_tokens": len(all_ids),
        "single_token_word_count": single_token_words,
        "multi_token_word_count": multi_token_words,
        "tokenizer_repo": REPO,
        "tokenizer_mode": mode,
        "source": "Oxford 3000 (sapbmw/The-Oxford-3000), single-word entries only, strict variant generation (leading-space + capitalization).",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Wrote {out_file}")

    # Round-trip validation on a few common words
    print("\n  Round-trip validation:")
    test_words = ["simple", "explain", "child", "water", "energy", "plant", "tree", "very"]
    all_pass = True
    for w in test_words:
        ids = encode_tokens(tok, f" {w}", mode)
        in_map = all(i in all_ids for i in ids)
        status = "OK" if in_map else "MISSING"
        if not in_map:
            all_pass = False
        print(f"    ' {w}' -> {ids}  [{status}]")
    print(f"\n  Round-trip: {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
