"""Showcase generating all six Persian RTL visualizations with `perke`."""

from pathlib import Path

from perke import (
    PlotStyle,
    compare_models,
    extract_keyphrases,
    plot_graph,
    plot_keyphrases,
    plot_model_comparison,
    plot_positions,
    plot_text_highlights,
    plot_topics,
)


def main() -> None:
    """Extract Persian keyphrases and export all six RTL plots."""
    input_filepath = Path(__file__).parent / "input.txt"
    output_dir = Path(__file__).parent / "plots"
    style = PlotStyle(theme="light", dpi=180)

    result = extract_keyphrases(
        input_filepath,
        model="multipartite_rank",
        top_n=10,
    )
    topic_result = extract_keyphrases(
        input_filepath,
        model="topic_rank",
        top_n=10,
    )
    comparison = compare_models(input_filepath, top_n=8)

    plot_keyphrases(result, output_path=output_dir / "keyphrases.png", style=style)
    plot_graph(result, max_nodes=18, output_path=output_dir / "graph.png", style=style)
    plot_graph(
        topic_result,
        max_nodes=18,
        output_path=output_dir / "topic_graph.png",
        style=style,
    )
    plot_topics(
        result, max_topics=8, output_path=output_dir / "topics.png", style=style
    )
    plot_positions(result, output_path=output_dir / "positions.png", style=style)
    plot_model_comparison(
        comparison,
        output_path=output_dir / "comparison.png",
        style=style,
    )
    plot_text_highlights(
        result,
        top_n=7,
        output_path=output_dir / "highlights.png",
        style=style,
    )
    print(f"Exported 7 Persian RTL visualizations to {output_dir}")


if __name__ == "__main__":
    main()
