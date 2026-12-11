**********************
Command-Line Interface
**********************
`perke` exposes a Typer CLI via both ``perke`` and ``python -m perke``:

- ``perke extract <input>`` — Extract top Persian keyphrases as text or JSON, with optional RTL chart output.
- ``perke compare <input>`` — Compare multiple graph-based models and optionally export a comparison heatmap.
- ``perke plot <input>`` — Render any of the six Persian RTL charts (``keyphrases``, ``graph``, ``topics``, ``positions``, ``comparison``, ``highlights``).
- ``perke demo`` — Run a self-contained Persian extraction demo and optionally write sample charts.
- ``perke download`` — Pre-download the Hazm POS tagger model from Hugging Face Hub.
- ``perke clear`` — Clear cached POS tagger resources.

.. automodule:: perke.presentation.cli
    :members:
