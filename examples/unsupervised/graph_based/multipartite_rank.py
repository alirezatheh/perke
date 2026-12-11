"""Example Persian keyphrase extraction with `MultipartiteRank`."""

from pathlib import Path

from perke import MultipartiteRank

# Define valid universal part-of-speech tags for candidate selection.
valid_pos_tags = {"NOUN", "ADJ"}

# 1. Create a MultipartiteRank extractor.
extractor = MultipartiteRank(valid_pos_tags=valid_pos_tags)

# 2. Load and preprocess the Persian text.
input_filepath = Path(__file__).parent.parent.parent / "input.txt"
extractor.load_text(
    input=input_filepath,
    word_normalization_method="stemming",
    universal_pos_tags=True,
)

# 3. Select and filter the longest sequences of nouns and adjectives.
extractor.select_candidates()

# 4. Build the directed multipartite graph and weight candidates.
extractor.weight_candidates(
    threshold=0.74,
    metric="jaccard",
    linkage_method="average",
    alpha=1.1,
)

# 5. Print the 10 highest-weighted Persian keyphrases.
keyphrases = extractor.get_n_best(n=10)
for rank, (keyphrase, weight) in enumerate(keyphrases, start=1):
    print(f"{rank:>2}.\t{keyphrase}\t({weight:.4f})")
