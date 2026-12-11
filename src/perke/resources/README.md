# Model Resources

`perke` downloads the Hazm Persian POS tagger model (`pos_tagger.model`) on demand from Hugging Face Hub (`roshan-research/hazm-postagger`) into `~/.cache/perke` (or the directory specified by `PERKE_CACHE_DIR`).

Run `perke download` to pre-fetch the model or `perke clear` to remove locally cached copies.
