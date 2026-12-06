"""Hardware registry (.github/hardware.json), SKIP_* variables and their consumers."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "ci" / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hw = _load_script("hw_targets", "hw_targets.py")
reach = _load_script("check_self_hosted_reachability", "check-self-hosted-reachability.py")
TARGETS = hw.load()
SKIP_VARS = {spec["skip_var"] for spec in TARGETS.values()}


def _yaml():
    return pytest.importorskip("yaml")


def _workflow(name: str) -> dict:
    return _yaml().safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_registry_is_valid():
    assert hw.validate(TARGETS) == []
    assert {"sm70", "sm86", "sm120", "gfx1012", "metal-arm", "metal-intel"} <= set(TARGETS)


def test_resolve_drops_skipped_targets_in_request_order():
    env = {"SKIP_SM120": "true", "SKIP_SM70": "false", "SKIP_SM86": ""}
    rows, skipped = hw.resolve(["sm120", "sm86", "sm70"], TARGETS, env)
    assert [r["target"] for r in rows] == ["sm86", "sm70"]
    assert skipped == [("sm120", "SKIP_SM120")]
    assert rows[0]["runs_on"] == TARGETS["sm86"]["runs_on"]


def test_skip_comparison_matches_github_expressions():
    # GitHub compares strings case-insensitively; anything but "true" keeps the target.
    for value, skipped in (("TRUE", True), ("True", True), ("1", False), ("yes", False), (" true", False)):
        assert hw.is_skipped(TARGETS["sm70"], {"SKIP_SM70": value}) is skipped


def test_unknown_target_is_an_error():
    with pytest.raises(SystemExit, match="unknown hardware target"):
        hw.resolve(["sm71"], TARGETS, {})


def test_matrix_output_all_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("SKIP_SM70", "true")
    assert hw.main(["matrix", "sm70"]) == 0
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert outputs["any"] == "false"
    assert json.loads(outputs["matrix"]) == {"include": []}
    assert outputs["skipped"] == "sm70"


def test_reusable_workflow_maps_every_skip_var():
    env = _workflow("hw-targets.yml")["jobs"]["resolve"]["env"]
    assert set(env) == SKIP_VARS
    for var, value in env.items():
        assert value == f"${{{{ vars.{var} }}}}"


def test_actionlint_declares_every_skip_var():
    config = _yaml().safe_load((ROOT / ".github" / "actionlint.yaml").read_text(encoding="utf-8"))
    assert SKIP_VARS <= set(config["config-variables"])


def test_workflows_only_reference_registered_skip_vars():
    used: set[str] = set()
    for path in WORKFLOWS.glob("*.yml"):
        used |= set(re.findall(r"vars\.(SKIP_[A-Z0-9_]+)", path.read_text(encoding="utf-8")))
    assert used <= SKIP_VARS
    assert used == SKIP_VARS, f"registered but never read: {sorted(SKIP_VARS - used)}"


def _from_json_runs_on(expr: str) -> dict:
    return json.loads(re.search(r"fromJSON\('(\{.*?\})'\)", expr).group(1))


@pytest.mark.parametrize(
    ("job", "target"),
    [
        ("bench-perf-v100s", "sm70"),
        ("bench-perf-rtx3070", "sm86"),
        ("bench-perf-isolated", "sm86"),
        ("bench-perf-rtx5060ti", "sm120"),
        ("bench-perf-gfx1012", "gfx1012"),
    ],
)
def test_bench_runs_on_matches_registry(job: str, target: str):
    jobs = _workflow("bench.yml")["jobs"]
    assert _from_json_runs_on(jobs[job]["runs-on"]) == TARGETS[target]["runs_on"]


@pytest.mark.parametrize(
    ("job", "target"),
    [("measure-v100s", "sm70"), ("measure-rtx3070", "sm86"), ("measure-rtx5060ti", "sm120")],
)
def test_bench_history_runs_on_matches_registry(job: str, target: str):
    assert _workflow("bench-history.yml")["jobs"][job]["runs-on"] == TARGETS[target]["runs_on"]


# docker_gpus names nvidia-smi indices, which move when a host's GPUs change. docs/ci-toolchain.md#gpu-hosts is the one
# place that says which GPU each index selects; the registry, the harness and bench-history.yml hold the same indices as
# data, and a lock file /tmp/gpu-lock-<host>-N guards device N.
@pytest.mark.parametrize(
    ("job", "target"),
    [("measure-v100s", "sm70"), ("measure-rtx3070", "sm86"), ("measure-rtx5060ti", "sm120")],
)
def test_bench_history_devices_match_registry(job: str, target: str):
    from benchmarks.harness.cli import TARGETS as BENCH_TARGETS

    env = _workflow("bench-history.yml")["jobs"][job]["env"]
    assert env["DOCKER_GPUS"] == TARGETS[target]["docker_gpus"]
    assert env["LOCK_PATH"] == BENCH_TARGETS[env["TARGET"]]["lock_path"]


@pytest.mark.parametrize(
    ("bench_target", "target"),
    [("v100s", "sm70"), ("rtx3070", "sm86"), ("rtx3070-isolated", "sm86"), ("rtx5060ti", "sm120")],
)
def test_bench_harness_devices_match_registry(bench_target: str, target: str):
    from benchmarks.harness.cli import TARGETS as BENCH_TARGETS

    bench = BENCH_TARGETS[bench_target]
    assert bench["gpus"] == TARGETS[target]["docker_gpus"]
    assert bench["device"] == TARGETS[target]["gpu_name"]
    assert bench["lock_path"] == f"/tmp/gpu-lock-{bench['lock_host']}-{bench['gpus'].removeprefix('device=')}"


GPU_HOSTS_DOC = ROOT / "docs" / "ci-toolchain.md"


def _gpu_hosts_section() -> tuple[int, int]:
    """First and last line numbers (1-based) of the GPU hosts section of docs/ci-toolchain.md."""
    lines = GPU_HOSTS_DOC.read_text(encoding="utf-8").splitlines()
    start = lines.index("## GPU hosts") + 1
    end = next((n for n in range(start + 1, len(lines) + 1) if lines[n - 1].startswith("## ")), len(lines) + 1) - 1
    return start, end


def _gpu_hosts_rows() -> list[list[str]]:
    """Cells of each row of the GPU hosts table: host, --gpus, GPU, lock, CI target, bench targets, shared with."""
    start, end = _gpu_hosts_section()
    lines = GPU_HOSTS_DOC.read_text(encoding="utf-8").splitlines()[start - 1 : end]
    table = [line for line in lines if line.startswith("| ")][2:]  # past the header and the delimiter row
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in table]
    assert rows and all(len(row) == 7 for row in rows), rows
    return rows


def _code(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def test_gpu_hosts_table_matches_the_registry_and_the_harness():
    from benchmarks.harness.cli import TARGETS as BENCH_TARGETS

    rows = _gpu_hosts_rows()
    ci_rows = {}
    for host, gpus, gpu, lock, ci_target, bench_targets, _shared in rows:
        name = gpu.split(" (")[0]
        if gpus.startswith("`device="):
            index = _code(gpus)[0].removeprefix("device=")
            assert _code(lock) in ([], [f"/tmp/gpu-lock-{host}-{index}"]), (host, gpus, lock)
        if _code(ci_target):
            ci_rows[_code(ci_target)[0]] = (_code(gpus), name)
        for bench_name in _code(bench_targets):
            bench = BENCH_TARGETS[bench_name]
            assert (bench["lock_host"], [bench["lock_path"]]) == (host, _code(lock)), bench_name
            assert bench["runner"] in _code(ci_target), bench_name
            if bench["gpus"]:
                assert ([bench["gpus"]], bench["device"]) == (_code(gpus), name), bench_name
    self_hosted = {n for n, spec in TARGETS.items() if isinstance(spec["runs_on"], dict)}
    reachable = {n for n in self_hosted if TARGETS[n]["runs_on"]["group"] == "public-ci"}
    assert set(ci_rows) == reachable
    for target, spec in TARGETS.items():
        if spec.get("docker_gpus"):
            assert ci_rows[target] == ([spec["docker_gpus"]], spec["gpu_name"]), target
    listed = {bench_name for row in rows for bench_name in _code(row[5])}
    assert listed == {n for n, bench in BENCH_TARGETS.items() if bench.get("lock_path")}


# A line ties a GPU to a device when it names a device index or lock and a GPU model. Line-based, so it misses a tie
# split across lines; it caught every copy of the old map the GPU hosts section replaced.
_DEVICE_REF = re.compile(r"device=\d|\bGPUs? \d\b|\bindex \d\b|gpu-lock-[a-z]+-(?:amd-)?\d|\block-\d\b")
_TEXT_SUFFIXES = {".md", ".yml", ".yaml", ".json", ".py", ".sh", ".toml", ".txt", ".ts", ".tsx", ".cc", ".h", ".cmake"}
_TOP_LEVEL_SKIPS = {"extern", "input", "build", "dist", "out", "wheelhouse"}  # submodules, models, build trees


def _gpu_model_pattern() -> re.Pattern[str]:
    """The GPU models the hosts table and the registry name, so a new GPU needs no edit here.

    A model is its number with any letter prefix (V100, 3070, 5500, a future A100 or MI210) and its architecture
    (sm_86, gfx1012); any RTX/GTX number and gfx target count too. Matched anywhere, so rtx3070 and v100s count.
    """
    names = [row[2] for row in _gpu_hosts_rows()] + [str(spec["device"]) for spec in TARGETS.values()]
    models = {m for name in names for m in re.findall(r"\b([A-Z]{0,2}\d{3,4})[A-Z]?\b", name)}
    archs = {f"sm_?{arch}" for name in [*names, *TARGETS] for arch in re.findall(r"\bsm_?(\d{2,3})\b", name)}
    alternatives = sorted(map(re.escape, models)) + sorted(archs) + [r"(?:rtx|gtx)[ _]?\d{4}", r"gfx\d{3,4}"]
    return re.compile("|".join(alternatives), re.IGNORECASE)


def test_gpu_model_pattern_covers_the_registry():
    # The scan below passes vacuously if this pattern stops matching the forms the repository writes.
    model = _gpu_model_pattern()
    written = ("Tesla V100S", "v100s", "rtx3070", "rtx_5060ti", "GTX 1660 Super", "Radeon Pro 5500M", "gfx1012")
    for text in (*written, "sm_120", "sm70"):
        assert model.search(text), text
    assert not model.search("8 GB, PCI 06:00.0, macos-26")


def test_only_the_gpu_hosts_section_ties_a_device_to_a_gpu():
    start, end = _gpu_hosts_section()
    model = _gpu_model_pattern()
    offenders = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        top = Path(dirpath) == ROOT
        dirnames[:] = [
            d
            for d in dirnames
            if not (top and d in _TOP_LEVEL_SKIPS)
            and d not in {"node_modules", "__pycache__"}
            and (d == ".github" or not d.startswith("."))
        ]
        for filename in filenames:
            path = Path(dirpath, filename)
            rel = path.relative_to(ROOT).as_posix()
            if rel == "CHANGELOG.md" or not (path.suffix in _TEXT_SUFFIXES or filename.startswith("Dockerfile")):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if path == GPU_HOSTS_DOC and start <= number <= end:
                    continue
                if _DEVICE_REF.search(line) and model.search(line):
                    offenders.append(f"{rel}:{number}: {line.strip()}")
    assert not offenders, "link to docs/ci-toolchain.md#gpu-hosts instead:\n" + "\n".join(offenders)


def test_a_target_with_docker_gpus_names_its_gpu():
    spec = {k: v for k, v in TARGETS["sm86"].items() if k != "gpu_name"}
    assert any("gpu_name" in e for e in hw.validate({"sm86": spec}))


def test_smoke_amd_runs_on_matches_registry():
    assert _workflow("images.yml")["jobs"]["smoke-amd"]["runs-on"] == TARGETS["gfx1012"]["runs_on"]


@pytest.mark.parametrize(
    ("job", "var"),
    [
        ("bench-perf-v100s", "SKIP_SM70"),
        ("bench-perf-rtx3070", "SKIP_SM86"),
        ("bench-perf-rtx5060ti", "SKIP_SM120"),
        ("bench-perf-gfx1012", "SKIP_GFX1012"),
    ],
)
def test_bench_gpu_jobs_honour_skip(job: str, var: str):
    assert f"vars.{var} != 'true'" in _workflow("bench.yml")["jobs"][job]["if"]


def test_matrix_workflows_take_rows_from_the_registry():
    for name, job in (("gpu.yml", "gpu"), ("images.yml", "smoke"), ("gpu-diagnostics.yml", "diagnose")):
        spec = _workflow(name)["jobs"][job]
        assert spec["runs-on"] == "${{ matrix.runs_on }}", name
        assert "fromJSON(needs." in spec["strategy"]["matrix"], name
        assert "outputs.any == 'true'" in spec["if"], name


def test_nvidia_and_amd_targets_pin_a_group():
    # A labels-only runs-on lets any group holding the labels serve the job.
    for name in ("sm70", "sm86", "sm120", "gfx1012"):
        assert TARGETS[name]["runs_on"]["group"] == "public-ci", name


def test_dynamic_runs_on_counts_as_self_hosted(tmp_path: Path):
    yaml = _yaml()
    (tmp_path / "gpu.yml").write_text(
        yaml.safe_dump(
            {
                "on": ["pull_request"],
                "jobs": {
                    "gpu": {
                        "strategy": {"matrix": "${{ fromJSON(needs.targets.outputs.matrix) }}"},
                        "runs-on": "${{ matrix.runs_on }}",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    errors = reach.check_workflows(tmp_path)
    assert errors and "gpu" in errors[0]


def test_bench_comment_marks_disabled_hardware(tmp_path: Path):
    bench_comment = _load_script("bench_comment", "bench_comment.py")
    acc = tmp_path / "accuracy.json"
    acc.write_text(json.dumps({"kind": "accuracy", "verdict": "pass"}), encoding="utf-8")
    broken = tmp_path / "rtx5060ti.json"
    broken.write_text(json.dumps({"kind": "error", "verdict": "error", "error": "oom"}), encoding="utf-8")
    markdown, overall = bench_comment.render(
        jobs={"accuracy": acc, "rtx5060ti": broken, "gfx1012": None},
        run_url="",
        notices=[],
        disabled={"rtx5060ti": "SKIP_SM120", "gfx1012": "SKIP_GFX1012"},
    )
    assert overall == "pass"
    assert "hardware disabled (`SKIP_SM120=true`)" in markdown
    assert "hardware disabled (`SKIP_GFX1012=true`)" in markdown
    assert "oom" not in markdown
