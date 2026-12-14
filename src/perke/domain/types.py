"""Domain type aliases and shared Persian NLP constants."""

from typing import TYPE_CHECKING, Any, Literal

import networkx as nx

if TYPE_CHECKING:
    GraphType = nx.Graph[Any]
    DiGraphType = nx.DiGraph[Any]
else:
    GraphType = nx.Graph
    DiGraphType = nx.DiGraph

WordNormalizationMethod = Literal["stemming", "lemmatization"] | None
TopicHeuristic = Literal["first_occurring", "frequent"]
HierarchicalClusteringLinkageMethod = Literal["single", "complete", "average"]
HierarchicalClusteringMetric = Literal["euclidean", "seuclidean", "jaccard"]
ModelName = Literal[
    "text_rank",
    "single_rank",
    "topic_rank",
    "position_rank",
    "multipartite_rank",
]
PlotKind = Literal[
    "keyphrases",
    "graph",
    "topics",
    "positions",
    "comparison",
    "highlights",
]
PlotTheme = Literal["light", "dark"]
GraphMode = Literal[
    "word_cooccurrence",
    "position_biased",
    "topic_graph",
    "multipartite",
]
GraphNodeKind = Literal["word", "candidate", "topic", "topic_member"]
GraphEdgeKind = Literal[
    "cooccurrence",
    "inter_topic",
    "topic_membership",
    "multipartite",
]

PERSIAN_PUNCTUATION_MARKS: str = "ـ؟؛،"
ZERO_WIDTH_NON_JOINER: str = "\u200c"

DEFAULT_VALID_POS_TAGS: frozenset[str] = frozenset({"NOUN", "ADJ"})
DEFAULT_POSITION_RANK_POS_TAGS: frozenset[str] = frozenset(
    {"NOUN", "NOUN,EZ", "ADJ", "ADJ,EZ"}
)

DEFAULT_PERSIAN_NP_GRAMMAR: str = r"""
    NP:
        {<NOUN>}<VERB>
    NP:
        {<DET(,EZ)?|NOUN(,EZ)?|NUM(,EZ)?|ADJ(,EZ)|PRON><DET(,EZ)|NOUN(,EZ)|NUM(,EZ)|ADJ(,EZ)|PRON>*}
        <NOUN>}{<.*(,EZ)?>
"""

MODEL_NAMES: tuple[ModelName, ...] = (
    "text_rank",
    "single_rank",
    "topic_rank",
    "position_rank",
    "multipartite_rank",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "text_rank": "TextRank",
    "single_rank": "SingleRank",
    "topic_rank": "TopicRank",
    "position_rank": "PositionRank",
    "multipartite_rank": "MultipartiteRank",
}
