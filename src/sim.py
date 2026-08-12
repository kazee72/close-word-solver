"""
Local simulator for CloseWord. Loads the filtered fastText vectors and lets
you "play" against a known secret word entirely offline, so the solver can
be tested without touching the real game.
"""

import random
from gensim.models import KeyedVectors


class LocalGame:
    """
    Mimics the CloseWord guess -> rank interface, but locally.

    Usage:
        kv = KeyedVectors.load_word2vec_format("filtered.vec")
        game = LocalGame(kv, secret="ocean")   # or secret=None for random
        rank = game.guess("wave")
    """

    def __init__(self, kv: KeyedVectors, secret: str | None = None):
        self.kv = kv

        if secret is None:
            secret = random.choice(kv.index_to_key)
        elif secret not in kv.key_to_index:
            raise ValueError(f"'{secret}' is not in the vocabulary")

        self.secret = secret

        # most_similar sorted by similarity descending, from *closest* to
        # *furthest*. topn=len(kv) forces it to rank the entire vocabulary,
        # not just the default top 10.
        sorted_words = self.kv.most_similar(self.secret, topn=len(self.kv))

        # Build word -> rank as a dict once, so guess() is an O(1) lookup
        # instead of re-sorting or scanning on every call.
        # rank 1 is reserved for the secret word itself (most_similar
        # doesn't include the query word, so we account for that with +2).
        self.rank_lookup = {self.secret: 1}
        for i, (word, _similarity) in enumerate(sorted_words):
            self.rank_lookup[word] = i + 2

    def guess(self, word: str) -> int:
        if word not in self.rank_lookup:
            raise ValueError(f"'{word}' is not in the vocabulary")
        return self.rank_lookup[word]


if __name__ == "__main__":
    # Quick sanity check. Adjust the path to wherever your filtered file is.
    kv = KeyedVectors.load_word2vec_format("filtered.vec")

    game = LocalGame(kv, secret="ocean")

    print("guess(secret) ->", game.guess("ocean"))   # expect 1
    print("guess('wave') ->", game.guess("wave"))     # expect low
    print("guess('bureaucracy') ->", game.guess("bureaucracy"))  # expect high