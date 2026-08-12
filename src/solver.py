import requests
from gensim.models import KeyedVectors

PROBE_WORDS = ["animal", "ocean", "music", "money", "emotion", "tool", "food", "building", 
               "weather", "sport", "love", "war", "science", "color", "family", "travel", 
               "government", "art", "machine", "plant"]

class ApiGame:
    def __init__(self, game_id: str):
        self.game_id = game_id
        self.api_url = "https://closeword.org/api/challenge/guess"

    def guess(self, word: str) -> int:
        payload = {"game_id": self.game_id, "word": word}
        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            data = response.json()
            
            # If the target is found, return 1 to trigger the win condition in your solver
            if data.get("target_found"):
                return 1
                
            # Return the rank from the API response
            return data.get("rank", float('inf'))
            
        except requests.exceptions.RequestException as e:
            print(f"API request failed for word '{word}': {e}")
            return float('inf')

def find_best_word(game, words: list, already_guessed: set) -> tuple[str, int] | None:
    if all(word in already_guessed for word in words):
        return None

    lowest_rank_word: str = ""
    lowest_rank: float = float('inf')

    for word in words:
        if word in already_guessed:
            continue
        
        score = game.guess(word)

        if score < lowest_rank:
            lowest_rank_word = word
            lowest_rank = score
        
    return (lowest_rank_word, int(lowest_rank))

def solve(game, kv, turns) -> tuple[str, int, int]:
    already_guessed = set()

    starting_word = find_best_word(game, PROBE_WORDS, already_guessed)

    assert starting_word is not None, "probe list should never be fully blacklisted"

    already_guessed.update(x for x in PROBE_WORDS if x != starting_word[0])

    prev_best = starting_word
    anchor = starting_word

    search_radius = 10

    for i in range(0, turns):
        print(f"Turn {i + 1}: anchor='{anchor}' rank={anchor[1]} search_radius={search_radius}")
        neighbor_words = kv.most_similar(anchor[0], topn=search_radius)
        neighbor_words_list = [tple[0] for tple in neighbor_words]

        anchor = find_best_word(game, neighbor_words_list, already_guessed)

        if anchor is None:
            anchor = prev_best
            search_radius += 10
            continue

        if anchor[1] == 1:
            print(f"Word '{anchor[0]}' found in {i + 1} turns")
            return (anchor[0], anchor[1], i + 1)
 
        already_guessed.update(x for x in neighbor_words_list if x != anchor[0])

        if prev_best[1] > anchor[1]:
            prev_best = anchor
            search_radius = 10
        else:
            anchor = prev_best
            search_radius += 10
        
    print(f"Word wasn't found in {turns} turns")
    actual_best = min(prev_best, anchor, key=lambda x: x[1])
    return (actual_best[0], actual_best[1], turns)

if __name__ == "__main__":
    kv = KeyedVectors.load_word2vec_format("filtered.vec")
    
    # Replace "bmty" with your actual game_id for the challenge
    game = ApiGame(game_id="bmty")

    word, rank, turns_taken = solve(game, kv, turns=50)
    print(f"Result: {word} (rank {rank}) in {turns_taken} turns")