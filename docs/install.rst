************
Installation
************
`perke` supports Python 3.12 through 3.13. Install it from PyPI:

.. code:: bash

    pip install perke

Alternatively, install directly from GitHub:

.. code:: bash

    pip install git+https://github.com/alirezatheh/perke.git

`perke` uses Hazm's Persian POS tagger (`roshan-research/hazm-postagger` on
Hugging Face Hub). The model downloads automatically into ``~/.cache/perke``
(or ``$PERKE_CACHE_DIR``) on first use, or you can pre-fetch it explicitly:

.. code:: bash

    perke download
