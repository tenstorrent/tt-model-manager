# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Hub-failure classification: the wording matrix, with no network.

``classify_hub_error`` is pure (exception in, dict out) precisely so this can be a plain
unit test. The fixtures below are the *real* messages huggingface_hub produced on this
box — a classifier tested against invented wording only proves it handles the wording you
imagined.
"""

import pytest
from huggingface_hub import utils as _hf_errors
from typer.testing import CliRunner

from tt_kernel import MANIFEST_NAME
from tt_kernel.hub import classify_hub_error, classify_repo_id

runner = CliRunner()


class _Resp:
    def __init__(self, code):
        self.status_code = code


def _exc(name, message, status=None):
    """Build a stand-in for the huggingface_hub exception of that name.

    The REAL class when huggingface_hub ships one, because ``classify_hub_error``
    branches with ``isinstance``: a same-named fake would still be routed by the message
    heuristics and the test would pass while the type evidence went unexercised. Falls
    back to a fabricated class for names the installed version does not define, so this
    file keeps covering exceptions from other hub versions.
    """
    cls = getattr(_hf_errors, name, None)
    if not (isinstance(cls, type) and issubclass(cls, BaseException)):
        cls = type(name, (Exception,), {})
    try:
        e = cls(message)
    except TypeError:
        # 1.x errors that demand a response kwarg; build without running __init__.
        e = cls.__new__(cls)
        Exception.__init__(e, message)
    if status is not None:
        e.response = _Resp(status)
    return e


# Captured verbatim from `tt-model pull mando2222/llama-3.2-3b-e2e`.
REPO_NOT_FOUND = (
    "404 Client Error. (Request ID: Root=1-6a877753-050422286266670657ac89bb;a1af2465)\n"
    "\n"
    "Repository Not Found for url: https://huggingface.co/api/models/x/y/revision/main.\n"
    "Please make sure you specified the correct `repo_id` and `repo_type`."
)
UNAUTHORIZED = "401 Client Error. (Request ID: Root=1-6a878f2d-60019c1d;350dfb25)"

# Captured verbatim from `snapshot_download("jashan/kabadoo")` with huggingface_hub 1.27.0.
# Note the LAST line: every not-found message now mentions a "private or gated repo", which
# is what used to route a plain typo to "the Hub recognised X but refused it".
REPO_NOT_FOUND_HF127 = (
    "404 Client Error. (Request ID: Root=1-6a99c88d-70f4e46d6a289145589a22ea;097dfff0)\n"
    "\n"
    "Repository Not Found for url: https://huggingface.co/api/models/jashan/kabadoo/revision/main.\n"
    "Please make sure you specified the correct `repo_id` and `repo_type`.\n"
    "If you are trying to access a private or gated repo, make sure you are authenticated "
    "and your token has the required permissions.\n"
    "For more details, see https://huggingface.co/docs/huggingface_hub/authentication"
)


def test_404_names_both_possibilities():
    """The Hub answers 404 for "no such repo" AND "private repo you can't see"; it will
    not distinguish them for an unauthorised caller. Asserting either one alone sends half
    of users down the wrong path."""
    d = classify_hub_error(_exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404), "x/y")
    assert d["cause"] == "no such bundle, or no access"
    assert "id is wrong" in d["detail"]
    assert "private" in d["detail"]


def test_not_found_with_gated_boilerplate_is_still_not_found():
    """huggingface_hub 1.27 appends "...a private or gated repo..." to EVERY not-found
    message. A repo that does not exist must not be reported as one the Hub recognised."""
    d = classify_hub_error(
        _exc("RepositoryNotFoundError", REPO_NOT_FOUND_HF127, 404), "jashan/kabadoo")
    assert d["cause"] == "no such bundle, or no access"
    assert "recognised" not in d["detail"]
    assert not any("accept the terms" in a for a in d["actions"])


def test_not_found_type_wins_over_a_401_status():
    """An unauthenticated caller gets 401 from the Hub for a repo that simply does not
    exist; huggingface_hub still raises RepositoryNotFoundError. The type is the signal."""
    d = classify_hub_error(
        _exc("RepositoryNotFoundError", REPO_NOT_FOUND_HF127, 401), "jashan/kabadoo")
    assert d["cause"] == "no such bundle, or no access"


def test_a_bare_401_is_a_credentials_problem_not_a_gate():
    """A bare 401 (not a RepositoryNotFoundError, not a GatedRepoError) means the token
    itself was rejected. It used to share the gated card, so an expired token told the
    user to go "accept the terms" — a button that was never the problem here."""
    d = classify_hub_error(_exc("HfHubHTTPError", UNAUTHORIZED, 401), "x/y")
    assert d["cause"] == "your token was rejected"
    assert any("login" in a for a in d["actions"])
    assert not any("accept the terms" in a for a in d["actions"])


def test_403_is_authorisation():
    d = classify_hub_error(_exc("HfHubHTTPError", "403 Forbidden", 403), "x/y")
    assert d["cause"] == "not authorised"


def test_gated_repo_routes_to_access():
    d = classify_hub_error(_exc("GatedRepoError", "Access to model x/y is restricted"), "x/y")
    assert d["cause"] == "you do not have access"
    assert any("huggingface.co/x/y" in a for a in d["actions"])


def test_offline_beats_not_found():
    """An offline machine reports both a connection failure and an unresolvable repo.
    "You are offline" is the actionable half, so it must win."""
    d = classify_hub_error(
        _exc("LocalEntryNotFoundError", "Max retries exceeded ... not found"), "x/y")
    assert d["cause"] == "cannot reach the Hub"


def test_missing_manifest_is_not_a_bundle():
    d = classify_hub_error(
        _exc("EntryNotFoundError", "tt_kernel_manifest.json does not exist"), "x/y")
    assert d["cause"] == "not a tt-model bundle"


def test_a_real_missing_manifest_404_is_not_reported_as_a_missing_repo():
    """The Hub answers 404 for a missing FILE too, and a real EntryNotFoundError carries
    that exact status code — the earlier fixture above omits both the "404 Client Error."
    prefix and a status, so it never exercised the ``status == 404`` branch at all. With a
    realistic exception, status alone can't tell "no such repo" from "repo exists, no
    manifest" apart; only the class can. Checking the status-404 branch before the class
    check turned "this repo ships no manifest" into "no such bundle, or no access"."""
    real = ("404 Client Error. (Request ID: Root=1-6a9843cb-aaaa;bbbb)\n\n"
            "Entry Not Found for url: https://huggingface.co/x/y/resolve/main/"
            f"{MANIFEST_NAME}.")
    d = classify_hub_error(_exc("EntryNotFoundError", real, 404), "x/y")
    assert d["cause"] == "not a tt-model bundle"


def test_the_subclass_hf_actually_raises_for_a_missing_file_is_recognised():
    """huggingface_hub 1.x does not raise ``EntryNotFoundError`` for a missing file — it
    raises ``RemoteEntryNotFoundError``, a subclass. Matching on the class NAME therefore
    stopped matching with no error anywhere: the branch fell through to the repo-level
    404 and told the user their repo did not exist when only one file in it was missing.

    The message here deliberately carries neither the manifest filename nor a network
    keyword, so the class is the only evidence available — which is the point.
    """
    # Only `huggingface_hub.errors` exports the subclass; production imports the BASE
    # class from `.utils` (the >=0.23 floor has no `.errors` module) and relies on
    # isinstance to cover it, which is exactly what this asserts.
    cls = None
    try:
        from huggingface_hub import errors as _hf_errors_mod

        cls = getattr(_hf_errors_mod, "RemoteEntryNotFoundError", None)
    except ImportError:
        pass
    if cls is None:  # pre-1.x: the base class is what gets raised, covered above
        pytest.skip("this huggingface_hub has no RemoteEntryNotFoundError")
    exc = cls.__new__(cls)
    Exception.__init__(exc, "404 Client Error. (Request ID: Root=1-deadbeef;0001)")
    exc.response = _Resp(404)
    d = classify_hub_error(exc, "x/y")
    assert d["cause"] == "not a tt-model bundle"


def test_an_offline_cache_miss_still_beats_the_missing_file_branch():
    """``LocalEntryNotFoundError`` is ALSO an ``EntryNotFoundError``, so the offline
    branch has to be tested first or an offline read reports "this repo ships no
    manifest". Message carries no network keyword, so only the class ordering can save
    it."""
    exc = _exc("LocalEntryNotFoundError", "An error happened while trying to locate the "
                                          "file on the Hub and we cannot find the "
                                          "requested files in the local cache.")
    d = classify_hub_error(exc, "x/y")
    assert d["cause"] == "cannot reach the Hub"


# ------------------------------------------------------- the same taxonomy, for weights
#
# `pull` classifies a failed WEIGHTS fetch through this same function. The failure modes
# are identical; the subject is not, and the bundle wording is wrong on a weights repo in
# ways that hand the user an action they cannot take.


def test_a_weights_404_does_not_blame_an_id_the_user_never_typed():
    """The weights id is the package AUTHOR's pin, read out of the manifest — the consumer
    could not have mistyped it, so "either the id is wrong" is advice aimed at the wrong
    person. A 404 there means the pin went stale, and that is what it has to say."""
    d = classify_hub_error(
        _exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404), "Qwen/Qwen3-Coder-30B",
        weights=True)
    assert d["cause"] == "no such weights repo, or no access"
    assert "author's pin" in d["detail"]
    assert "renamed or removed" in d["detail"]


def test_a_weights_404_never_offers_a_search_that_cannot_match():
    """`tt-model search` ANDs TT_MODEL_TAG into every query, so it lists tt-model bundles
    and can never return a plain weights repo. Offering it guarantees an empty result."""
    d = classify_hub_error(
        _exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404), "Qwen/Qwen3-Coder-30B",
        weights=True)
    assert not any("tt-model search" in a for a in d["actions"])
    # ... and it points at the one page that answers "does this still exist?"
    assert any("https://huggingface.co/Qwen/Qwen3-Coder-30B" in a for a in d["actions"])


def test_a_weights_repo_is_never_called_not_a_tt_model_bundle():
    """A weights repo is not supposed to carry a manifest. Reporting its absence as a
    fault describes a defect that does not exist."""
    d = classify_hub_error(
        _exc("EntryNotFoundError", "tt_kernel_manifest.json does not exist"), "org/w",
        weights=True)
    assert d["cause"] != "not a tt-model bundle"


def test_the_bundle_wording_is_unchanged_by_the_weights_flag():
    """The flag is additive: every existing caller passes nothing and must be unaffected."""
    for exc in (_exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404),
                _exc("EntryNotFoundError", "tt_kernel_manifest.json does not exist")):
        assert classify_hub_error(exc, "x/y") == classify_hub_error(exc, "x/y", weights=False)
    d = classify_hub_error(_exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404), "x/y")
    assert d["cause"] == "no such bundle, or no access"
    assert any("tt-model search" in a for a in d["actions"])


def test_a_gate_reads_the_same_either_way():
    """_access_denied is already subject-agnostic — a gate is a gate, and the one-click fix
    is the same URL. Pinned so a future edit does not fork it needlessly."""
    exc = _exc("GatedRepoError", "Access to model x/y is restricted")
    assert classify_hub_error(exc, "x/y", weights=True) == classify_hub_error(exc, "x/y")


def test_unknown_error_still_gives_a_card_and_an_escape_hatch():
    d = classify_hub_error(_exc("WeirdError", "something novel"), "x/y")
    assert d["cause"] == "the Hub request failed"
    assert any("--verbose" in a for a in d["actions"])


def test_every_branch_returns_the_full_card_contract():
    """failure_card reads all four keys; a branch missing one would raise at render time,
    i.e. while already reporting another error."""
    cases = [
        _exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404),
        _exc("RepositoryNotFoundError", REPO_NOT_FOUND_HF127, 404),
        _exc("GatedRepoError", "Access to model x/y is restricted", 401),
        _exc("HfHubHTTPError", UNAUTHORIZED, 401),
        _exc("HfHubHTTPError", "403", 403),
        _exc("LocalEntryNotFoundError", "Max retries exceeded"),
        _exc("EntryNotFoundError", "tt_kernel_manifest.json missing"),
        _exc("WeirdError", "novel"),
    ]
    for exc in cases:
        d = classify_hub_error(exc, "x/y")
        assert set(d) == {"cause", "detail", "evidence", "actions"}, type(exc).__name__
        assert d["cause"] and d["detail"] and d["actions"]
    d = classify_repo_id("kabadoo")
    assert set(d) == {"cause", "detail", "evidence", "actions"}
    assert d["cause"] and d["detail"] and d["actions"]


def test_evidence_drops_the_request_id():
    """The Request ID is for a support ticket, not for the person reading the terminal."""
    d = classify_hub_error(_exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404), "x/y")
    assert d["evidence"] == "404 Client Error."
    assert "Request ID" not in d["evidence"]


def test_evidence_survives_an_empty_message():
    d = classify_hub_error(_exc("WeirdError", ""), "x/y")
    assert d["evidence"] == ""


@pytest.mark.parametrize("marker", ["no such host", "dial tcp", "i/o timeout",
                                    "TLS handshake", "Connection refused"])
def test_network_markers_all_classify_as_offline(marker):
    d = classify_hub_error(_exc("OSError", f"failed: {marker}"), "x/y")
    assert d["cause"] == "cannot reach the Hub"


def test_cli_renders_a_card_not_a_traceback(monkeypatch):
    """The end-to-end contract: no stack frames reach the user by default."""
    from tt_kernel import cli, hub

    def boom(*a, **k):
        raise _exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404)

    monkeypatch.setattr(hub, "fetch_manifest", boom)
    res = runner.invoke(cli.app, ["info", "x/y"])
    assert res.exit_code == 1
    assert "no such bundle, or no access" in res.output
    assert "Traceback" not in res.output
    assert "hf_raise_for_status" not in res.output


def test_push_replaces_code_and_image_rather_than_merging(monkeypatch, tmp_path):
    """A push must not leave behind what the bundle stopped shipping.

    `upload_folder` only adds unless told otherwise, so narrowing a `source.code`
    allowlist previously left every dropped file published: the repo advertised `code/`
    as byte-identical to the image while carrying files the image did not have. Image
    blobs are content-addressed and accumulate the same way across rebuilds.
    """
    from tt_kernel import hub

    seen = {}

    class _Api:
        def upload_folder(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(hub, "_api", lambda: _Api())
    hub.push_folder("you/model", tmp_path, "msg")

    assert seen["delete_patterns"] == ["code/**", "image/**"]
    # .gitattributes is HF's own LFS config and the top-level files are rewritten every
    # push, so neither should be swept.
    assert not any(p == "*" or ".gitattributes" in p for p in seen["delete_patterns"])


def _replace_push(monkeypatch, tmp_path, remote):
    from tt_kernel import hub

    (tmp_path / "vllm_models" / "new").mkdir(parents=True)
    (tmp_path / "vllm_models" / "new" / "vllm_metadata.json").write_text("{}")
    (tmp_path / "wheels").mkdir()
    (tmp_path / "wheels" / "plugin.whl").write_text("w")
    (tmp_path / MANIFEST_NAME).write_text("{}")
    seen = {}

    class _Api:
        def list_repo_files(self, **kw):
            return remote

        def upload_folder(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(hub, "_api", lambda: _Api())
    hub.push_folder("you/model", tmp_path, "msg", replace=True)
    return seen["delete_patterns"]


def test_exact_push_removes_stale_files_only_under_shipped_dirs(monkeypatch, tmp_path):
    """README, LICENSE, weights and dirs the stage does not ship are not the bundle's to sweep."""
    patterns = _replace_push(monkeypatch, tmp_path, [
        ".gitattributes", MANIFEST_NAME, "README.md", "LICENSE", "model.safetensors",
        "config.json", "tokenizer.json", "images/card.png", "wheels/old.whl",
        "wheels/plugin.whl", "vllm_models/old/vllm_metadata.json",
    ])
    assert patterns == ["vllm_models/old/vllm_metadata.json", "wheels/old.whl"]


def test_exact_push_removes_old_wheels_when_the_stage_ships_none(monkeypatch, tmp_path):
    """wheels/ and vllm_models/ are tt-model's own, even in a stage that no longer has them."""
    from tt_kernel import hub

    (tmp_path / MANIFEST_NAME).write_text("{}")
    seen = {}

    class _Api:
        def list_repo_files(self, **kw):
            return [MANIFEST_NAME, "README.md", "wheels/old.whl", "images/a.png"]

        def upload_folder(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(hub, "_api", lambda: _Api())
    hub.push_folder("you/model", tmp_path, "msg", replace=True)
    assert seen["delete_patterns"] == ["wheels/old.whl"]


def test_exact_push_escapes_glob_characters(monkeypatch, tmp_path):
    """An unescaped ``[i]mages/x`` would also delete a foreign ``images/x``."""
    from fnmatch import fnmatchcase

    (tmp_path / "[i]mages").mkdir()
    (tmp_path / "[i]mages" / "a.whl").write_text("w")
    remote = [MANIFEST_NAME, "[i]mages/x", "images/x"]
    patterns = _replace_push(monkeypatch, tmp_path, remote)
    assert [f for f in remote if any(fnmatchcase(f, p) for p in patterns)] == ["[i]mages/x"]


def test_exact_push_sweeps_nothing_in_a_repo_that_is_not_a_bundle_yet(monkeypatch, tmp_path):
    patterns = _replace_push(monkeypatch, tmp_path, ["model.safetensors", "wheels/theirs.whl"])
    assert patterns == []


def test_large_push_prunes_what_the_bundle_stopped_shipping(monkeypatch, tmp_path):
    """The CONTAINER path is push_large_folder, and upload_large_folder has no
    delete_patterns, so it only ever adds. Narrowing an allowlist previously left every
    dropped file published. Prune must run against the same folder that was uploaded."""
    from tt_kernel import hub

    (tmp_path / "code" / "models").mkdir(parents=True)
    (tmp_path / "code" / "models" / "keep.py").write_text("x")
    (tmp_path / "image" / "blobs").mkdir(parents=True)
    (tmp_path / "image" / "blobs" / "sha-keep").write_text("y")
    (tmp_path / "README.md").write_text("z")

    calls = {}

    class _Api:
        def upload_large_folder(self, **kw):
            calls["uploaded"] = True

        def list_repo_files(self, **kw):
            return [
                "code/models/keep.py",
                "code/models/tests/gone.py",      # dropped by a narrowed allowlist
                "image/blobs/sha-keep",
                "image/blobs/sha-stale",          # superseded blob from an older build
                "README.md",                      # rewritten every push
                ".gitattributes",                 # HF's own LFS config
            ]

        def delete_files(self, **kw):
            calls["deleted"] = sorted(kw["delete_patterns"])

    monkeypatch.setattr(hub, "_api", lambda: _Api())
    hub.push_large_folder("you/model", tmp_path)

    assert calls["uploaded"] is True
    assert calls["deleted"] == ["code/models/tests/gone.py", "image/blobs/sha-stale"]


def test_large_push_uses_upload_folder_when_the_hub_has_no_upload_large_folder(
    monkeypatch, tmp_path
):
    """huggingface_hub 2.0 removed ``upload_large_folder``; the push must not crash.

    Every other test here fakes an API object that has the method, so the suite stayed
    green while a real `tt-model push` of a container package died with AttributeError on
    any hub >= 2.0. Fake the 2.x surface instead: upload_folder only, and the prune still
    runs afterwards so the two directories a bundle owns stay in step.
    """
    from tt_kernel import hub

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.py").write_text("x")

    calls = {}

    class _Api2x:  # no upload_large_folder, as on huggingface_hub >= 2.0
        def upload_folder(self, **kw):
            calls["upload"] = kw

        def list_repo_files(self, **kw):
            return ["code/a.py", "code/gone.py"]

        def delete_files(self, **kw):
            calls["deleted"] = sorted(kw["delete_patterns"])

    monkeypatch.setattr(hub, "_api", lambda: _Api2x())
    hub.push_large_folder("you/model", tmp_path)

    assert calls["upload"]["folder_path"] == str(tmp_path)
    assert calls["upload"]["repo_id"] == "you/model"
    # prune-after is the invariant: deleting as we write could empty a repo mid-push
    assert "delete_patterns" not in calls["upload"]
    assert calls["deleted"] == ["code/gone.py"]


def test_large_push_makes_no_delete_commit_when_nothing_is_stale(monkeypatch, tmp_path):
    from tt_kernel import hub

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.py").write_text("x")

    calls = {}

    class _Api:
        def upload_large_folder(self, **kw):
            pass

        def list_repo_files(self, **kw):
            return ["code/a.py", ".gitattributes"]

        def delete_files(self, **kw):
            calls["deleted"] = True

    monkeypatch.setattr(hub, "_api", lambda: _Api())
    hub.push_large_folder("you/model", tmp_path)
    assert "deleted" not in calls


# ------------------------------------------------------------------ bare ids never reach the Hub
# `tt-model serve kabadoo` used to ask the Hub for a canonical (namespace-less) model, get a
# 404, and — worse — misreport it as "gated". A bundle is always namespace/name, so a bare
# name is refused with a definite card before any request is made.


def test_bare_name_is_not_a_repo_id():
    d = classify_repo_id("kabadoo")
    assert d["cause"] == "not a repo id"
    assert "namespace/name" in d["detail"]
    assert any(a.startswith("tt-model search kabadoo") for a in d["actions"])


@pytest.mark.parametrize("repo_id", ["ns/name", "tenstorrent/llama-3.1-8b"])
def test_namespaced_id_passes(repo_id):
    assert classify_repo_id(repo_id) is None


def _hub_must_not_be_called(monkeypatch):
    from tt_kernel import hub

    def boom(*a, **k):
        raise AssertionError("the Hub was asked about a bare id")

    for fn in ("latest_revision", "download_bundle", "fetch_manifest"):
        monkeypatch.setattr(hub, fn, boom)


@pytest.mark.parametrize("argv", [["pull", "kabadoo"], ["info", "kabadoo"]])
def test_pull_and_info_refuse_a_bare_name_before_the_hub(monkeypatch, argv):
    from tt_kernel import cli

    _hub_must_not_be_called(monkeypatch)
    res = runner.invoke(cli.app, argv)
    assert res.exit_code == 1, res.output
    assert "not a repo id" in res.output
    assert "recognised" not in res.output
    assert "Traceback" not in res.output


def test_serve_refuses_a_bare_name_that_is_not_installed(monkeypatch, tmp_path):
    from tt_kernel import cli, container_cli

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # empty localdb
    monkeypatch.setattr(container_cli, "resolve_target", lambda *a, **k: None)
    _hub_must_not_be_called(monkeypatch)
    res = runner.invoke(cli.app, ["serve", "kabadoo"])
    assert res.exit_code == 1, res.output
    assert "not a repo id" in res.output
    assert "recognised" not in res.output


def test_serve_still_serves_an_installed_bare_name(monkeypatch):
    """The shape check sits AFTER local resolution: whatever localdb already holds under a
    bare name keeps serving; only what would be sent to the Hub is judged."""
    from tt_kernel import cli, container_cli

    served = []
    monkeypatch.setattr(container_cli, "resolve_target", lambda *a, **k: None)
    monkeypatch.setattr(cli.localdb, "get", lambda rid: {"self_contained": True, "repo_id": rid})
    monkeypatch.setattr(cli, "_serve_self_contained", lambda entry, **k: served.append(entry))
    _hub_must_not_be_called(monkeypatch)
    res = runner.invoke(cli.app, ["serve", "kabadoo", "--no-update-check"])
    assert res.exit_code == 0, res.output
    assert served and served[0]["repo_id"] == "kabadoo"


# ------------------------------------------------------------- card writes (describe)
from tt_kernel import auth, cli, hub  # noqa: E402
from tt_kernel.hub import classify_write_error  # noqa: E402

FORBIDDEN = "403 Forbidden: You don't have the rights to create a commit on this repo."


def _describe_failing_with(monkeypatch, exc, *, logged_in):
    def boom(*_a, **_k):
        raise exc
    monkeypatch.setattr(hub, "set_summary", boom)
    monkeypatch.setattr(auth, "has_token", lambda: logged_in)
    res = runner.invoke(cli.app, ["describe", "me/bundle", "fast"])
    assert res.exit_code != 0
    return " ".join(res.output.replace("│", " ").split())


def test_describe_logged_out_says_log_in_not_404(monkeypatch):
    """Logged out, the Hub folds the write's 401 into RepositoryNotFoundError."""
    out = _describe_failing_with(
        monkeypatch, _exc("RepositoryNotFoundError", UNAUTHORIZED, 401), logged_in=False)
    assert "not logged in" in out and "tt-model login" in out
    assert "404" not in out and "id is wrong" not in out


def test_describe_without_write_access_names_the_repo(monkeypatch):
    out = _describe_failing_with(
        monkeypatch, _exc("HfHubHTTPError", FORBIDDEN, 403), logged_in=True)
    assert "do not have write access to me/bundle" in out
    assert "read scope" not in out


def test_describe_on_a_missing_repo_keeps_the_404_card(monkeypatch):
    out = _describe_failing_with(
        monkeypatch, _exc("RepositoryNotFoundError", REPO_NOT_FOUND, 404), logged_in=True)
    assert "no such bundle, or no access" in out
    assert "not logged in" not in out


def test_write_401_with_a_token_is_a_rejected_token():
    d = classify_write_error(_exc("HfHubHTTPError", UNAUTHORIZED, 401), "me/bundle",
                             logged_in=True)
    assert d["cause"] == "your token was rejected"
    assert "read scope" not in d["detail"]


def test_write_offline_still_says_offline_when_logged_out():
    exc = _exc("ConnectionError", "Max retries exceeded with url: /api/models/me/bundle")
    assert (classify_write_error(exc, "me/bundle", logged_in=False)["cause"]
            == "cannot reach the Hub")
