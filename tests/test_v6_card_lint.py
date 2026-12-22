# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""`package-thin` lints the model card at package time with the same warnings
`package --container` prints: missing required sections, an LLM performance table without
its columns, and retired card keys. Warnings only; staging still succeeds. No hardware."""

from typer.testing import CliRunner

from tt_kernel import cli

runner = CliRunner()


def _run(tmp_path, card_text=None, *extra, kind="vllm"):
    model = tmp_path / "model.py"
    model.write_text("class C:\n    pass\n")
    argv = ["package-thin", "--model-py", str(model), "--arch", "blackhole",
            "--weights", "o/w", "--out", str(tmp_path / "out"), *extra]
    argv += (["--arch-name", "A", "--main-class", "model:C"] if kind == "vllm" else
             ["--kind", kind, "--app", "app:app", "--pipeline-tag", "text-to-image"])
    if card_text is not None:
        card = tmp_path / "card.yaml"
        card.write_text(card_text)
        argv += ["--card", str(card)]
    res = runner.invoke(cli.app, argv, env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    return " ".join(res.output.split())


TABLE = ("performance: |\n"
         "  | profile | ISL | OSL | concurrency | N | TTFT (ms) | prefill (tok/s) |"
         " decode (tok/s/u) | E2EL (s) |\n"
         "  | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
         "  | default | 128 | 128 | 1 | 10 | 80 | 1600 | 30 | 4.3 |\n")


def test_no_card_warns_about_both_required_sections(tmp_path):
    out = _run(tmp_path)
    assert "card.performance or card.limitations" in out
    assert "is refused without them" in out
    assert "--card <file>" in out


def test_a_missing_section_is_warned_about(tmp_path):
    out = _run(tmp_path, TABLE)
    assert "has no card.limitations" in out and "without it" in out
    assert "pass it with --card" not in out          # the author already uses --card


def test_an_llm_performance_table_without_its_columns_is_warned_about(tmp_path):
    out = _run(tmp_path, "performance: about 30 tok/s\nlimitations: none\n")
    assert "card.performance has no table with the required columns" in out


def test_a_complete_card_prints_no_card_warning(tmp_path):
    out = _run(tmp_path, TABLE + "limitations: Text only.\n")
    assert "card." not in out


def test_a_non_llm_kind_needs_no_performance_table(tmp_path):
    out = _run(tmp_path, "performance: 2 s per image\nlimitations: none\n", kind="tt-dit-server")
    assert "card." not in out


def test_retired_keys_are_named_with_the_file_to_update(tmp_path):
    out = _run(tmp_path, TABLE + "limitations: Text only.\nrisks: bias\nstatus: beta\n")
    assert "card.risks is retired; its text was moved into card.limitations" in out
    assert "card.status is retired and was dropped" in out
    assert "update card.yaml" in out
