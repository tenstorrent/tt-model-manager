# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Tests for `tt-model bench`: cx-tools' sweep and gates (vendored) against a served model.

Offline: server discovery is stubbed, and every sweep runs against cx-tools' fake server (bench_fakeserver.py, a
stepped engine whose step time follows an inventory's floors) with a small grid and short replies, so each takes a
second or two.
"""

import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

import bench_fakeserver as fakeserver
from tt_kernel import bench, benchmark, cli, console, probe, runtime
from tt_kernel.bench import prompts

runner = CliRunner()
HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "bench"
SPDX = b"# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.\n"

# sha256 of each copied cx-tools-v1 file below its two SPDX lines. client, gates, roofline and stats are the tag's
# bytes; the rest are the tag's files with the edits the vendoring commit lists (fixed local paths turned into
# parameters, entry points bench does not use dropped, and the fake server's import of roofline).
VENDORED = {
    "__init__.py": "9df3e1140e5661465690ec3a2d2aee279d786f5e6b61eb19e57661367a853476",
    "client.py": "af2cd1eb70331ecba83957e36520931b069e3642aa857ff8d8a0e70efe1efe98",
    "gates.py": "a9cd6084dc59ee2c087e88554e07fbe8723f450a5918b6d05bade7768bd798b5",
    "prompts.py": "b258989d1375e566b1f45e2286a02d4f3fbbb8b4504d02cea8dc698853516bd8",
    "roofline.py": "9da0df18e3f8fbb3892f5efc94c32036f0f8909ead61a4507b32e87279b7c8ee",
    "stats.py": "998d1d844149760eece231470b9b3d81ad2533f9b5c3cbba4e1fe25b9bfde9a1",
    "sweep.py": "5f5fed2809b2359dc6b0364309f88cc8e23de10e605e5095b60001d7ab94e3e1",
    "thermal.py": "a250a96f7e217f2d3b2c44d91110b53f269d740bcdf9d48d119688cb8f633550",
}
FAKESERVER = "6792390fc4564e81ba81a9ce60fd735b81c5ad43612592e990c779a0aefb61fb"  # tests/bench_fakeserver.py


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch, tmp_path):
    """No installed bundles, no env-provided endpoint."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv(runtime.ENV_BASE_URL, raising=False)
    monkeypatch.delenv(runtime.ENV_API_KEY, raising=False)


@pytest.fixture
def small(monkeypatch):
    """The contract's settings shrunk: 72-token replies (still >= 64 steps together), one short canary."""
    monkeypatch.setattr(benchmark, "OSL", 72)
    monkeypatch.setattr(benchmark, "OSL_LONG", 72)
    monkeypatch.setattr(benchmark, "WARMUPS", 0)
    monkeypatch.setattr(benchmark, "CANARY", ["128:1"])


KEY = "s3cret"


class _Keyed:
    """Answers 401 to any request without the bearer token."""

    def _allowed(self):
        if self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_json(401, {"error": {"message": "missing API key"}})
        return False

    def do_GET(self):
        if self._allowed():
            super().do_GET()

    def do_POST(self):
        if self._allowed():
            super().do_POST()


@pytest.fixture
def fake():
    """Start fake servers (``keyed=True``: one that wants the API key); returns their URLs."""
    started = []

    def start(keyed=False, **cfg):
        server, engine, url = fakeserver.start(cfg)
        if keyed:
            server.RequestHandlerClass = type("Keyed", (_Keyed, server.RequestHandlerClass), {})
        started.append((server, engine))
        return url

    yield start
    for server, engine in started:
        fakeserver.stop(server, engine)


@pytest.fixture
def inventory(tmp_path):
    """cx-tools' fake-dense inventory with a tenth of its weights, so decode steps take about 2 ms."""
    inv = json.loads((FIXTURES / "fake-dense.json").read_text())
    inv["weights"][0]["bytes"] //= 10
    path = tmp_path / "fake-dense-small.json"
    path.write_text(json.dumps(inv))
    return path


def _strict(text: str) -> dict:
    def refuse(name):
        raise ValueError(f"not strict JSON: {name}")
    return json.loads(text, parse_constant=refuse)


def _bench(*args, env=None):
    return runner.invoke(cli.app, ["bench", *args], env=env)


# ------------------------------------------------------------------------------------------- registration
def test_bench_sits_beside_check_in_the_run_a_model_panel():
    run_a_model = [c.name or c.callback.__name__ for c in cli.app.registered_commands
                   if c.rich_help_panel == "Run a model"]
    assert run_a_model[run_a_model.index("check") + 1] == "bench"
    panel = runner.invoke(cli.app, ["--help"], env={"COLUMNS": "100"}).stdout.split("Run a model", 1)[1]
    assert "│ bench " in panel.split("╰", 1)[0]


# --------------------------------------------------------------------------------------- endpoint discovery
SERVERS = [{"repo": "you/other", "url": "http://127.0.0.1:9001"},
           {"repo": "you/model", "url": "http://127.0.0.1:9002"}]


def test_a_served_id_resolves_to_its_url(monkeypatch):
    monkeypatch.setattr(cli, "_running_servers", lambda: SERVERS)
    assert cli._bench_endpoint("you/model", None) == ("http://127.0.0.1:9002", "you/model")
    assert cli._bench_endpoint("you/model", "http://h:1/") == ("http://h:1", "you/model")


def test_the_only_running_server_needs_no_id(monkeypatch):
    monkeypatch.setattr(cli, "_running_servers", lambda: SERVERS[1:])
    assert cli._bench_endpoint(None, None) == ("http://127.0.0.1:9002", "you/model")


def test_several_running_servers_ask_which(monkeypatch):
    monkeypatch.setattr(cli, "_running_servers", lambda: SERVERS)
    res = _bench()
    assert res.exit_code == 1
    assert "Several model servers" in res.stderr and "--url" in res.stderr


def test_nothing_served_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(cli, "_running_servers", lambda: [])
    monkeypatch.setattr(runtime, "list_models", lambda *a, **k: [])
    res = _bench()
    assert res.exit_code == 1 and "Traceback" not in res.output
    assert f"Nothing is serving at {runtime.DEFAULT_BASE_URL}" in res.stderr
    res = _bench("you/model")
    assert res.exit_code == 1
    assert "Nothing is serving you/model" in res.stderr and "tt-model serve you/model" in res.stderr


@pytest.mark.parametrize("option", [["--isl", "infk"], ["--isl", "0"], ["--isl", "abc"], ["--users", "0"]])
def test_a_bad_grid_option_is_a_clean_error(option):
    res = _bench(*option)
    assert res.exit_code == 1 and "Traceback" not in res.output
    assert "--isl takes token counts" in res.stderr


def test_a_package_that_does_not_chat_is_refused(monkeypatch):
    monkeypatch.setattr(cli, "_running_servers", lambda: [{"repo": "you/dit", "url": "http://127.0.0.1:9003"}])
    monkeypatch.setattr(runtime, "list_models", lambda *a, **k: ["org/Weights"])
    monkeypatch.setattr(cli, "_pulled_packages", lambda: [
        cli._Pulled("you/dit", "dit", "org/Weights", "tt-dit-server", probe.Capabilities(probe.TEXT_TO_IMAGE))])
    res = _bench("you/dit")
    assert res.exit_code == 1
    assert "streamed chat replies" in res.stderr and probe.TEXT_TO_IMAGE in res.stderr


# ---------------------------------------------------------------------------------------------- the sweep
def test_a_sweep_without_an_inventory_reports_ttft_and_tpot(small, fake, monkeypatch, tmp_path):
    url = fake(base_ms=1.0)
    monkeypatch.setattr(cli, "_running_servers", lambda: [{"repo": "you/fake", "url": url}])
    switch = sys.getswitchinterval()
    res = _bench("you/fake", "--isl", "128", "--users", "1,2", "--repeats", "1", "--out", str(tmp_path / "run"))
    assert res.exit_code == 0, res.output
    assert sys.getswitchinterval() == switch
    rows = [line.split() for line in res.stdout.splitlines() if line.startswith("  128 ")]
    assert [r[:2] for r in rows] == [["128", "1"], ["128", "2"]]
    assert all(float(r[3]) > 0 for r in rows)  # TPOT ms
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert all(r["ttft_ms"] is not None and r["tpot_ms"] for r in summary["rows"])
    # Without an inventory no gate is judged, and the output says so instead of printing verdicts.
    assert "gates not judged: no inventory" in res.stdout
    assert "P1 context" not in res.stdout and "not a contract result" not in res.stdout


def test_a_sweep_with_an_inventory_judges_the_gates_as_json(small, fake, inventory, monkeypatch, tmp_path):
    url = fake(inventory=str(inventory), gbps=500, slowdown=2.5)
    seen = []
    raw = console.raw
    monkeypatch.setattr(console, "raw", lambda text="": (seen.append(text), raw(text))[1])
    res = _bench("--url", url, "--inventory", str(inventory), "--isl", "2k,4k", "--users", "1", "--users", "2",
                 "--repeats", "1", "--out", str(tmp_path / "run"), "--json", env={"COLUMNS": "40"})
    doc = _strict(res.stdout)  # stdout is one strict JSON document, unwrapped at 40 columns
    assert seen == [res.stdout.rstrip("\n")]
    assert {(c["isl"], c["users"]) for c in doc["cells"]} == {(2048, 1), (2048, 2), (4096, 1), (4096, 2)}
    for c in doc["cells"]:
        assert c["ttft_ms"] is not None and c["tpot_ms"] > 0
        assert c["efficiency"] == pytest.approx(0.4, abs=0.05)  # the fake engine runs at 2.5x the floor
    verdicts = {g["gate"].split()[0]: g for g in doc["gates"]}
    # One repeat on a narrowed grid: cx-tools' gates cannot decide, say why, and nothing passes.
    for name in ("P1", "P2", "J"):
        assert verdicts[name]["verdict"] == "INVALID"
        assert "grid short of the contract grid" in verdicts[name]["detail"]
    assert {verdicts[n]["verdict"] for n in ("P3", "P4", "A1", "A2", "A3", "A4", "A5")} == {"N/A"}
    assert doc["contract_result"] is False
    assert doc["not_contract"] == ["no thermal log: the perf-run requirement was waived"]
    assert doc["source"] == bench.SOURCE and doc["gates_report"] == str(tmp_path / "run" / "gates.md")
    assert res.exit_code == 2  # INVALID, as `cx gates` exits


def test_a_second_run_with_the_same_out_resumes(small, fake, tmp_path):
    url = fake(base_ms=1.0)
    args = ["--url", url, "--isl", "128", "--users", "1", "--repeats", "1", "--out", str(tmp_path / "run")]
    assert _bench(*args).exit_code == 0
    cells = sorted(p.name for p in (tmp_path / "run" / "cells").iterdir())
    res = _bench(*args)
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in (tmp_path / "run" / "cells").iterdir()) == cells  # nothing measured twice
    assert len(json.loads((tmp_path / "run" / "meta.json").read_text())["sessions"]) == 2


def test_the_api_key_reaches_every_request(small, fake, tmp_path):
    url = fake(keyed=True, base_ms=1.0)
    args = ["--url", url, "--isl", "128", "--users", "1", "--repeats", "1"]
    res = _bench(*args, "--out", str(tmp_path / "no-key"))
    assert res.exit_code == 1 and f"Nothing is serving at {url}" in res.stderr
    res = _bench(*args, "--api-key", KEY, "--out", str(tmp_path / "run"), "--json")
    assert res.exit_code == 0, res.output
    assert [(c["isl"], c["users"]) for c in _strict(res.stdout)["cells"]] == [(128, 1)]


def test_the_report_names_an_uncalibrated_rate_and_a_waived_perf_run(capsys):
    benchmark.render({
        "inventory": "inv.json", "dram_gbps": 500.0, "dram_source": "inventory default (spec sheet); uncalibrated",
        "cells": [{"isl": 2048, "users": 1, "ttft_ms": 12.0, "tpot_ms": 2.5, "user_tok_s": 400.0, "efficiency": 0.4,
                   "good": 3, "repeats": 3, "flags": [], "invalid": []}],
        "sweep_exit": 0, "gates": [{"gate": "P1 context", "verdict": "PASS", "detail": "[[2048, 1]] ok"}],
        "gates_not_judged": None, "gates_report": "out/gates.md",
        "not_contract": ["no thermal log: the perf-run requirement was waived"]})
    out = capsys.readouterr().out
    assert "✓ P1 context  PASS  [[2048, 1]] ok" in out  # plain columns: no markup parsed out of a detail
    words = " ".join(out.split())  # notes wrap at the terminal width
    assert "efficiency against 500.0 GB/s per chip: inventory default (spec sheet); uncalibrated" in words
    assert "not a contract result (no thermal log: the perf-run requirement was waived)" in words


def _thermal_sample(t: float) -> str:
    return json.dumps({"t": t, "chips": {"0": {"temp_c": 45, "power_w": 60, "aiclk": 1350, "trips": 0}}}) + "\n"


def test_a_thermal_log_that_misses_the_run_is_not_a_perf_run(small, fake, inventory, tmp_path):
    url = fake(inventory=str(inventory), gbps=500, slowdown=2.5)
    log = tmp_path / "job42.thermal.jsonl"
    log.write_text(_thermal_sample(1.0))  # one sample, long before the run
    res = _bench("--url", url, "--inventory", str(inventory), "--isl", "2k,4k", "--users", "1", "--repeats", "1",
                 "--thermal", str(log), "--out", str(tmp_path / "run"), "--json")
    doc = _strict(res.stdout)
    assert doc["perf_run"] is False and doc["contract_result"] is False
    assert doc["not_contract"] == ["not a perf run: the thermal log misses some cells"]
    p1 = next(g for g in doc["gates"] if g["gate"].startswith("P1"))
    assert p1["verdict"] == "INVALID" and "not a perf run" in p1["detail"]
    assert json.loads((tmp_path / "run" / "meta.json").read_text())["job"] == "job42"


def test_a_thermal_log_that_covers_the_run_makes_it_a_perf_run(small, fake, inventory, tmp_path):
    url = fake(inventory=str(inventory), gbps=500, slowdown=2.5)
    log = tmp_path / "job43.thermal.jsonl"
    log.write_text(_thermal_sample(time.time()))
    done = threading.Event()

    def sample():
        while not done.wait(0.2):
            with log.open("a") as f:
                f.write(_thermal_sample(time.time()))

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        res = _bench("--url", url, "--inventory", str(inventory), "--isl", "2k,4k", "--users", "1",
                     "--repeats", "1", "--thermal", str(log), "--out", str(tmp_path / "run"), "--json")
    finally:
        done.set()
        sampler.join()
    doc = _strict(res.stdout)
    assert doc["perf_run"] is True and doc["contract_result"] is True and doc["not_contract"] == []
    p1 = next(g for g in doc["gates"] if g["gate"].startswith("P1"))
    assert "not a perf run" not in p1["detail"]


# ---------------------------------------------------------------------------------------------- prompt text
def test_default_prompts_are_local_text_distinct_per_user(tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "extra_code" / "mymodel").mkdir(parents=True)
    (bundle / "README.md").write_text("# My model\n" + "It answers questions about ships.\n" * 200)
    (bundle / "extra_code" / "mymodel" / "layers.py").write_text("def step(x):\n    return x + 1\n" * 200)
    (bundle / "venv").mkdir()
    (bundle / "venv" / "site.py").write_text("NOT PROMPT TEXT")
    sources, where = benchmark.sources_for(None, bundle)
    text = "".join(sources.values())
    assert sorted(sources) == ["text1", "text2", "text3"] and "2 doc and code file(s)" in where
    assert sources["text1"].startswith("--- README.md ---\n# My model")
    assert "--- extra_code/mymodel/layers.py ---" in text and "--- bench/gates.py ---" in text
    assert "NOT PROMPT TEXT" not in text
    built = prompts.PromptSet(prompts.Counter("chars:4"), sources).build_set(8, 512)
    assert len({p["text"] for p in built}) == 8
    assert [p["source"] for p in built] == [f"text{u % 3 + 1}" for u in range(8)]
    assert {p["tokens"] for p in built} == {512}


def test_prompts_option_reads_only_the_given_text(tmp_path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("A line of my own notes.\n" * 400)
    (tmp_path / "notes" / "b.bin").write_bytes(b"\0" * 10)
    sources, where = benchmark.sources_for([tmp_path / "notes"], None)
    assert where == "1 file(s) from --prompts"
    assert all("A line of my own notes." in s for s in sources.values())
    (tmp_path / "tiny.txt").write_text("too short")
    with pytest.raises(ValueError, match="characters of prompt text"):
        benchmark.sources_for([tmp_path / "tiny.txt"], None)


def test_finite_makes_strict_json():
    assert benchmark.finite({"a": [float("inf"), 1.5], "b": float("nan")}) == {"a": [None, 1.5], "b": None}


# ------------------------------------------------------------------------------------------- vendored code
def test_the_vendored_cx_tools_modules_are_the_reviewed_copy():
    root = Path(bench.__file__).parent
    assert {p.name for p in root.glob("*.py")} == set(VENDORED)
    pinned = {root / name: sha for name, sha in VENDORED.items()} | {HERE / "bench_fakeserver.py": FAKESERVER}
    for path, sha in pinned.items():
        data = path.read_bytes()
        assert data.startswith(SPDX), f"{path.name}: no SPDX header"
        assert hashlib.sha256(data[len(SPDX):]).hexdigest() == sha, f"{path.name} changed"
    assert bench.VERSION == "1" and "eac41a31b2f8ea6b2ac5d257d29f05079036736e" in bench.SOURCE
