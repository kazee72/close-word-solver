"""
Filters a fastText .vec file down to lowercase English words (>= 2 letters)
that are ALSO real dictionary words, cutting out typo-adjacent junk that
raw fastText picks up from noisy web/news training text (e.g. "expouse",
"suppporting", "parotting").

Also supports capping the output vocab size. fastText .vec files are
ordered by frequency (most common words first), so capping at e.g. 150000
keeps the common, legitimate words and speeds up every downstream
kv.most_similar() call in the solver, since that call's cost scales with
vocab size regardless of topn.

Requires: pip install english-words --break-system-packages

Usage:
    python filter_vectors.py wiki-news-300d-1M.vec filtered.vec
    python filter_vectors.py wiki-news-300d-1M.vec filtered.vec --limit 150000
"""

import argparse
import re
import tempfile
import shutil

from english_words import get_english_words_set

WORD_RE = re.compile(r"^[a-z]+$")


def filter_vec(input_path: str, output_path: str, limit: int | None) -> None:
    print("Loading English wordlist...")
    real_words = get_english_words_set(["web2"], lower=True)
    print(f"Loaded {len(real_words)} real words to check against.")

    with open(input_path, "r", encoding="utf-8", newline="\n") as infile:
        header = infile.readline()  # "<vocab_size> <dim>"
        dim = header.strip().split()[1]

        kept = 0
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", delete=False, dir="."
        ) as tmp:
            tmp_path = tmp.name
            for line in infile:
                if limit is not None and kept >= limit:
                    break

                word, _, vector_str = line.partition(" ")

                if (
                    WORD_RE.match(word)
                    and len(word) >= 2
                    and word in real_words
                ):
                    tmp.write(line)
                    kept += 1

        # Prepend the real header now that we know the final count.
        with open(output_path, "w", encoding="utf-8", newline="\n") as outfile:
            outfile.write(f"{kept} {dim}\n")
            with open(tmp_path, "r", encoding="utf-8") as tmpfile:
                shutil.copyfileobj(tmpfile, outfile)

    print(f"Kept {kept} words (dim={dim}).")
    print(f"Written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path")
    parser.add_argument("output_path")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of words to keep (fastText .vec is frequency-ordered, "
        "so this keeps the most common words). Omit for no cap.",
    )
    args = parser.parse_args()

    filter_vec(args.input_path, args.output_path, args.limit)