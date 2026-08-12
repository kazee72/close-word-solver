# close-word-solver

A solver for [CloseWord](https://closeword.org/) -- a word-guessing game where
you're given a game ID and need to find the secret word. After each guess the
game tells you how close your word is to the secret, ranked against every other
word in its vocabulary. Rank 1 means you found the word.

This project uses pre-trained word vectors (fastText) to navigate the word
similarity space efficiently and converge on the secret word.

## How it works

1. **filter.py** -- Filters a raw fastText `.vec` file down to real English
   words only. fastText vectors are trained on noisy web/news text and pick up
   misspellings and non-words; this step removes them using a dictionary
   wordlist. It can also cap the vocabulary size (the `.vec` file is
   frequency-ordered, so capping keeps the most common words and speeds up
   downstream similarity lookups).

2. **sim.py** -- A local simulator. Loads the filtered vectors and mimics the
   CloseWord guess-rank interface offline, so the solver can be tested without
   hitting the real game API. You can set a known secret word or pick one at
   random.

3. **solver.py** -- The solver itself. It starts by probing a set of broad
   category words (ocean, music, money, etc.) to find the general region of the
   word space the secret lives in, then narrows down by querying the nearest
   neighbors of the best guess so far. If progress stalls, the search radius
   expands. It can play against the real game via the CloseWord API or against
   the local simulator.

## Setup

Requirements: Python 3.11+ and [gensim](https://radimrehurek.com/gensim/).

```
pip install gensim requests english-words
```

You also need a fastText vector file. Download `wiki-news-300d-1M.vec` from
the [fastText site](https://fasttext.cc/docs/en/pretrained-vectors.html) and
filter it:

```
python src/filter.py wiki-news-300d-1M.vec src/filtered.vec --limit 150000
```

## Usage

Play against the real game (replace the game ID with yours):

```
python src/solver.py
```

Edit the `game_id` in `src/solver.py` or wire up your own game source.

Test locally with a known secret word:

```
python src/sim.py
```

## Project layout

```
src/
  filter.py      -- filters raw fastText vectors to real English words
  sim.py         -- local offline simulator for testing the solver
  solver.py      -- the solver that plays CloseWord via API or simulator
  filtered.vec   -- the filtered vector file (generated, not committed)
```