# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""tt-model: publish and pull self-contained tt-metal model bundles over Hugging Face Hub."""

__version__ = "0.1.0"

# HF model-repo tag that marks a repo as a tt-model bundle (used by search).
TT_MODEL_TAG = "tt-model-cache"

# HF model-repo tag that OPTS a (public) bundle into the community catalog. This is a
# deliberate, separate act from `push`: pushing a bundle only tags it TT_MODEL_TAG;
# `--publish` (or `tt-model publish`) additionally adds this tag. The web catalog lists
# ONLY repos carrying this tag. tt-model stores nothing — the catalog is a pure index of
# pointers to public HF repos, which remain under their owners' governance.
TT_MODEL_CATALOG_TAG = "tt-model-catalog"

# The HF organisation that holds verified bundles. Verifying copies a reviewed bundle into
# this namespace, so "has Tenstorrent reviewed this" reduces to "is this repo ours" — a
# question any consumer can answer from the repo id alone, with no index to fetch and
# nothing to keep in sync. Write permission here is the gate, and only the DX team has
# it; an author cannot put anything in this namespace, which is exactly what a repo tag
# on their own bundle could never guarantee.
TT_ORG = "Tenstorrent"

# Filename of the compatibility manifest at the root of every bundle.
MANIFEST_NAME = "tt_kernel_manifest.json"

# Model-card frontmatter key holding a bundle's short one-line summary (the free-text blurb
# shown next to its name in `search`). Stored on the card so it rides on `list_models` and
# can be set or changed with `tt-model describe` without re-pushing the bundle.
TT_MODEL_SUMMARY_KEY = "tt_model_summary"
# Max length for a bundle summary (it shares one terminal line with the model id in `search`).
SUMMARY_MAXLEN = 80

__all__ = [
    "TT_MODEL_TAG",
    "TT_MODEL_CATALOG_TAG",
    "TT_ORG",
    "MANIFEST_NAME",
    "TT_MODEL_SUMMARY_KEY",
    "SUMMARY_MAXLEN",
]
