# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""huggingface_hub's own log records go through ``console``.

Without a token, the Hub answers each file download with an ``X-HF-Warning`` and
huggingface_hub logs it through a handler bound to the stderr it saw at import. On a cold
serve the line landed on the spinner's row, wrapped mid-word ("rate l|imits") and got past
``step()``'s capture.
"""

import logging

import pytest

from tt_kernel import hub

UNAUTHENTICATED = ("Warning: You are sending unauthenticated requests to the HF Hub. Please set "
                   "a HF_TOKEN to enable higher rate limits and faster downloads.")


@pytest.fixture
def routed():
    root = logging.getLogger("huggingface_hub")
    saved = list(root.handlers)
    hub.route_hub_logging()
    yield root
    root.handlers[:] = saved


def test_huggingface_hubs_own_handler_is_replaced_once(routed):
    hub.route_hub_logging()
    assert [type(h).__name__ for h in routed.handlers] == ["_NoteHandler"]


def test_the_anonymous_download_warning_is_a_note_on_stderr(routed, capfd):
    logging.getLogger("huggingface_hub.utils._http").warning(UNAUTHENTICATED)
    out, err = capfd.readouterr()
    assert out == "", "stdout carries JSON for info and search --json"
    text = " ".join(err.split())
    assert text == ("! downloading from Hugging Face without a token, so the Hub's lower rate "
                    "limits apply; tt-model login (or HF_TOKEN) raises them")


def test_any_other_hub_warning_keeps_its_own_text(routed, capfd):
    logging.getLogger("huggingface_hub.file_download").warning("Warning: a new warning")
    assert " ".join(capfd.readouterr().err.split()) == "! a new warning"
