"""Example demonstrating Persian keyphrase extraction with `PositionRank`."""

from pathlib import Path

from perke import PositionRank

# Define EZ-aware Persian POS tags for PositionRank.
valid_pos_tags = {"NOUN", "NOUN,EZ", "ADJ", "ADJ,EZ"}

# Define the noun-phrase chunking grammar.
grammar = r"""
    NP:
        {<NOUN>}<VERB>
    NP:
        {<DET(,EZ)?|NOUN(,EZ)?|NUM(,EZ)?|ADJ(,EZ)|PRON><DET(,EZ)|NOUN(,EZ)|NUM(,EZ)|ADJ(,EZ)|PRON>*}
        <NOUN>}{<.*(,EZ)?>
"""

# 1. Create a PositionRank extractor.
extractor = PositionRank(valid_pos_tags=valid_pos_tags)

# 2. Load and preprocess the Persian text with Persian-specific POS tags.
input_filepath = Path(__file__).parent.parent.parent / "input.txt"
extractor.load_text(
    input=input_filepath,
    word_normalization_method="stemming",
    universal_pos_tags=False,
)

# 3. Select noun phrases up to 3 words as keyphrase candidates.
extractor.select_candidates(grammar=grammar, maximum_length=3)

# 4. Weight candidates with position-biased personalized PageRank.
extractor.weight_candidates(window_size=10)

# 5. Print the 10 highest-weighted Persian keyphrases.
keyphrases = extractor.get_n_best(n=10)
for rank, (keyphrase, weight) in enumerate(keyphrases, start=1):
    print(f"{rank:>2}.\t{keyphrase}\t({weight:.4f})")
