"""Example demonstrating Persian keyphrase extraction with `SingleRank`."""

from pathlib import Path

from perke import SingleRank

# Define valid universal part-of-speech tags to include in the word graph.
valid_pos_tags = {"NOUN", "ADJ"}

# 1. Create a SingleRank extractor.
extractor = SingleRank(valid_pos_tags=valid_pos_tags)

# 2. Load and preprocess the Persian text.
input_filepath = Path(__file__).parent.parent.parent / "input.txt"
extractor.load_text(
    input=input_filepath,
    word_normalization_method="stemming",
    universal_pos_tags=True,
)

# 3. Select the longest sequences of nouns and adjectives as candidates.
extractor.select_candidates()

# 4. Weight candidates using weighted PageRank over a 10-word window.
extractor.weight_candidates(window_size=10)

# 5. Print the 10 highest-weighted Persian keyphrases.
keyphrases = extractor.get_n_best(n=10)
for rank, (keyphrase, weight) in enumerate(keyphrases, start=1):
    print(f"{rank:>2}.\t{keyphrase}\t({weight:.4f})")
