"""The resumable experiment runner, with fake arms: no LLM, no stores."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from cardpilot.agent.state import Answer
from cardpilot.cli import app
from cardpilot.evaluation import runner as runner_mod
from cardpilot.evaluation.runner import (
    EXIT_INTERRUPTED,
    EXIT_PAUSED,
    PROVENANCE_FILE,
    ArmSpec,
    CorruptResultsError,
    ExperimentConfig,
    GoldenHashMismatchError,
    RunnerError,
    build_pipeline,
    load_arm_records,
    load_config,
    read_provenance,
    register_arm,
    registered_arms,
    resolve_factory,
    run_experiment,
    unregister_arm,
)
from cardpilot.evaluation.schema import ResultRecord, append_jsonl, save_golden
from cardpilot.llm.client import QuotaPausedError
from fixtures.fake_arms import GOLDEN_SMOKE, GOLDEN_SMOKE_SHA256, FakePipeline, golden_items

QIDS = sorted(i.qid for i in golden_items())


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    before = set(registered_arms())
    yield
    for arm in set(registered_arms()) - before:
        unregister_arm(arm)


def make_config(tmp_path: Path, arms: list[Any], **extra: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "t",
        "golden": str(GOLDEN_SMOKE),
        "golden_sha256": GOLDEN_SMOKE_SHA256,
        "arms": arms,
        "concurrency": 1,
        "output_dir": str(tmp_path / "raw"),
        "summary_dir": str(tmp_path / "summary"),
    }
    data.update(extra)
    return ExperimentConfig.model_validate(data)


def install(arm: str, pipeline: FakePipeline) -> list[int]:
    """Register ``pipeline`` for ``arm``; the returned list counts factory calls."""
    built: list[int] = []

    def factory(**_: Any) -> FakePipeline:
        built.append(1)
        return pipeline

    register_arm(arm, factory, replace=True)
    return built


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def qids_in(path: Path) -> list[str]:
    return [r["qid"] for r in lines(path)]


def record(arm: str, qid: str, *, error: str | None = None, value: Any = 1) -> ResultRecord:
    answer = None if error else Answer(answer="x", value=value)
    return ResultRecord(exp="t", arm=arm, qid=qid, answer=answer, error=error)


# ---------------------------------------------------------------------------------------------
# Happy path and resume
# ---------------------------------------------------------------------------------------------


def test_full_run_writes_one_record_per_key_with_provenance(tmp_path: Path) -> None:
    a1, a3 = FakePipeline("A1"), FakePipeline("A3")
    install("A1", a1)
    install("A3", a3)
    config = make_config(tmp_path, ["A1", "A3"], concurrency=2)

    report = run_experiment(config, config_path=tmp_path / "t.yaml")

    assert report.status == "complete"
    assert report.exit_code == 0
    assert (report.planned, report.ran, report.errors, report.not_run) == (16, 16, 0, 0)
    assert report.notional_usd == pytest.approx(0.16)
    for arm in ("A1", "A3"):
        assert qids_in(config.arm_file(arm)) == QIDS  # compacted: sorted, one per key
    assert sorted(a1.calls) == QIDS
    # user-specific questions get their user id; the rest get None
    assert a1.user_ids["smoke-04"] == "u0001"
    assert a1.user_ids["smoke-01"] is None
    runs = read_provenance(config.raw_dir)
    assert [r["event"] for r in runs] == ["start", "end"]
    start, end = runs
    assert start["golden_sha256"] == GOLDEN_SMOKE_SHA256
    assert start["golden_frozen"] is True
    assert start["cli_versions"] == ["9.9.9-fake"]
    assert len(start["package_sha256"]) == 64
    assert set(start["factory_module_sha256"]) == {"A1", "A3"}
    assert start["config"]["name"] == "t"
    assert end["status"] == "complete"
    assert end["ran"] == 16


def test_rerun_skips_finished_work_and_builds_no_pipeline(tmp_path: Path) -> None:
    install("A1", FakePipeline("A1"))
    config = make_config(tmp_path, ["A1"])
    run_experiment(config)

    again = FakePipeline("A1")
    built = install("A1", again)
    report = run_experiment(config)

    assert report.status == "complete"
    assert (report.already_done, report.ran) == (8, 0)
    assert built == []  # nothing to do, so the arm is never constructed
    assert again.calls == []
    assert qids_in(config.arm_file("A1")) == QIDS


def test_resume_after_crash_repairs_truncated_line(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    path = config.arm_file("A1")
    for qid in QIDS[:3]:
        append_jsonl(path, record("A1", qid))
    whole = record("A1", QIDS[3]).model_dump_json(by_alias=True)
    with path.open("a") as fh:  # what a process killed mid-write leaves behind
        fh.write(whole[: len(whole) // 2])

    pipeline = FakePipeline("A1")
    install("A1", pipeline)
    report = run_experiment(config)

    assert report.status == "complete"
    assert sorted(pipeline.calls) == QIDS[3:]  # no lost work, nothing re-run
    assert qids_in(path) == QIDS  # no duplicates, every line parses
    assert not path.with_suffix(".jsonl.tmp").exists()


def test_valid_last_line_without_newline_is_kept(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    path = config.arm_file("A1")
    path.parent.mkdir(parents=True)
    path.write_text(record("A1", QIDS[0]).model_dump_json(by_alias=True))  # no trailing newline

    pipeline = FakePipeline("A1")
    install("A1", pipeline)
    run_experiment(config)

    assert sorted(pipeline.calls) == QIDS[1:]
    assert qids_in(path) == QIDS


def test_latest_record_wins_and_file_is_compacted(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    path = config.arm_file("A1")
    append_jsonl(path, record("A1", QIDS[0], error="RuntimeError: old"))
    append_jsonl(path, record("A1", QIDS[0], value=7))  # a later success for the same key

    loaded = load_arm_records(path)
    assert loaded[QIDS[0]].error is None
    assert loaded[QIDS[0]].answer is not None
    assert loaded[QIDS[0]].answer.value == 7

    pipeline = FakePipeline("A1")
    install("A1", pipeline)
    run_experiment(config)
    assert QIDS[0] not in pipeline.calls
    assert qids_in(path) == QIDS
    assert lines(path)[0]["answer"]["value"] == 7


def test_corrupt_middle_line_is_an_error(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    path = config.arm_file("A1")
    path.parent.mkdir(parents=True)
    good = record("A1", QIDS[0]).model_dump_json(by_alias=True)
    path.write_text(good + "\n{not json\n" + good + "\n")
    install("A1", FakePipeline("A1"))
    with pytest.raises(CorruptResultsError, match=":2:"):
        run_experiment(config)


def test_records_of_another_experiment_are_refused(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    path = config.arm_file("A1")
    append_jsonl(path, ResultRecord(exp="other", arm="A1", qid=QIDS[0], answer=None, error="x"))
    install("A1", FakePipeline("A1"))
    with pytest.raises(CorruptResultsError, match="share an output directory"):
        run_experiment(config)


# ---------------------------------------------------------------------------------------------
# Errors and --retry-errors
# ---------------------------------------------------------------------------------------------


def test_exceptions_become_error_records_and_retry_errors_reruns_only_them(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, ["A1"])
    flaky = FakePipeline("A1", {"smoke-03": RuntimeError("boom"), "smoke-05": ValueError()})
    install("A1", flaky)

    report = run_experiment(config)
    assert report.status == "complete"
    assert (report.ran, report.errors) == (8, 2)
    by_qid = {r["qid"]: r for r in lines(config.arm_file("A1"))}
    assert by_qid["smoke-03"]["answer"] is None
    assert by_qid["smoke-03"]["error"] == "RuntimeError: boom"
    assert by_qid["smoke-05"]["error"] == "ValueError"
    assert by_qid["smoke-01"]["error"] is None

    # A plain resume keeps the error records (no quota burnt on deterministic failures).
    plain = FakePipeline("A1")
    install("A1", plain)
    report = run_experiment(config)
    assert plain.calls == []
    assert report.errored_kept == 2

    # --retry-errors re-runs exactly the errored keys; successes are never re-run.
    fixed = FakePipeline("A1")
    install("A1", fixed)
    report = run_experiment(config, retry_errors=True)
    assert sorted(fixed.calls) == ["smoke-03", "smoke-05"]
    assert (report.ran, report.errors) == (2, 0)
    assert qids_in(config.arm_file("A1")) == QIDS
    assert all(r["error"] is None for r in lines(config.arm_file("A1")))


def test_wrong_return_type_is_an_error_record(tmp_path: Path) -> None:
    class Bad(FakePipeline):
        def run(self, question: str, *, user_id: str | None = None) -> Any:
            return {"answer": "not a PipelineResult"}

    install("A1", Bad("A1"))
    config = make_config(tmp_path, ["A1"], filters={"limit": 1})
    run_experiment(config)
    (rec,) = lines(config.arm_file("A1"))
    assert rec["error"].startswith("TypeError: arm returned dict")


# ---------------------------------------------------------------------------------------------
# Pause (QuotaPausedError) and interrupt
# ---------------------------------------------------------------------------------------------


def test_quota_pause_stops_cleanly_and_resume_completes(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1", "A3"])
    install("A1", FakePipeline("A1", {"smoke-03": QuotaPausedError("session limit")}))
    install("A3", FakePipeline("A3"))

    report = run_experiment(config, config_path=Path("configs/experiments/t.yaml"))

    assert report.status == "paused"
    assert report.exit_code == EXIT_PAUSED == 75
    # Question-major order: smoke-01 (A1, A3), smoke-02 (A1, A3), then A1 smoke-03 pauses.
    assert qids_in(config.arm_file("A1")) == ["smoke-01", "smoke-02"]
    assert qids_in(config.arm_file("A3")) == ["smoke-01", "smoke-02"]
    assert (report.ran, report.not_run) == (4, 12)
    assert report.resume_command == "uv run cardpilot eval run configs/experiments/t.yaml"
    assert read_provenance(config.raw_dir)[-1]["status"] == "paused"

    a1, a3 = FakePipeline("A1"), FakePipeline("A3")
    install("A1", a1)
    install("A3", a3)
    report = run_experiment(config)
    assert report.status == "complete"
    assert sorted(a1.calls) == QIDS[2:]  # the paused item runs now; nothing done is repeated
    assert sorted(a3.calls) == QIDS[2:]
    for arm in ("A1", "A3"):
        assert qids_in(config.arm_file(arm)) == QIDS


def test_pause_lets_running_items_finish(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"], concurrency=2)
    slow_then_pause = FakePipeline(
        "A1", {"smoke-02": QuotaPausedError("limit")}, delay={"smoke-01": 0.3}
    )
    install("A1", slow_then_pause)

    report = run_experiment(config)

    assert report.status == "paused"
    assert qids_in(config.arm_file("A1")) == ["smoke-01"]  # finished while pausing, recorded
    assert "smoke-03" not in slow_then_pause.calls  # nothing new started
    assert report.not_run == 7


def test_keyboard_interrupt_stops_cleanly(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    install("A1", FakePipeline("A1", {"smoke-04": KeyboardInterrupt()}))

    report = run_experiment(config, limit=6, config_path=Path("e.yaml"))

    assert report.status == "interrupted"
    assert report.exit_code == EXIT_INTERRUPTED
    assert qids_in(config.arm_file("A1")) == QIDS[:3]
    assert "--limit 6" in (report.resume_command or "")

    pipeline = FakePipeline("A1")
    install("A1", pipeline)
    assert run_experiment(config, limit=6).status == "complete"
    assert sorted(pipeline.calls) == QIDS[3:6]


def test_cli_run_exits_75_on_pause_and_prints_resume(tmp_path: Path) -> None:
    install("A1", FakePipeline("A1", {"smoke-02": QuotaPausedError("limit")}))
    config_file = tmp_path / "t.yaml"
    config = make_config(tmp_path, ["A1"])
    config_file.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    result = CliRunner().invoke(app, ["eval", "run", str(config_file)])
    assert result.exit_code == 75, result.output
    assert "Resume with" in result.output

    install("A1", FakePipeline("A1"))
    result = CliRunner().invoke(app, ["eval", "run", str(config_file), "--arms", "A1"])
    assert result.exit_code == 0, result.output
    assert qids_in(config.arm_file("A1")) == QIDS


# ---------------------------------------------------------------------------------------------
# Golden-set freeze
# ---------------------------------------------------------------------------------------------


def test_golden_hash_mismatch_is_refused(tmp_path: Path) -> None:
    install("A1", FakePipeline("A1"))
    wrong = make_config(tmp_path, ["A1"], golden_sha256="0" * 64)
    with pytest.raises(GoldenHashMismatchError, match="frozen"):
        run_experiment(wrong)
    assert not wrong.arm_file("A1").exists()

    unfrozen = make_config(tmp_path, ["A1"], golden_sha256=None)
    with pytest.raises(GoldenHashMismatchError, match="not frozen"):
        run_experiment(unfrozen)

    report = run_experiment(wrong, allow_unfrozen=True, limit=1)
    assert report.status == "complete"
    assert read_provenance(wrong.raw_dir)[0]["golden_frozen"] is False


def test_resume_refuses_results_from_another_golden_set(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    shutil.copy(GOLDEN_SMOKE, golden)
    install("A1", FakePipeline("A1"))
    run_experiment(make_config(tmp_path, ["A1"], golden=str(golden)), limit=2)

    items = golden_items()[:-1]  # the golden set changes, and its new hash is put in the config
    new_sha = save_golden(golden, items)
    install("A1", FakePipeline("A1", items=items))
    changed = make_config(tmp_path, ["A1"], golden=str(golden), golden_sha256=new_sha)
    with pytest.raises(GoldenHashMismatchError, match="another golden set"):
        run_experiment(changed)


# ---------------------------------------------------------------------------------------------
# Registry and config
# ---------------------------------------------------------------------------------------------


def test_factory_resolution_by_dotted_path_with_overrides() -> None:
    spec = ArmSpec(id="E1", factory="fixtures.fake_arms:make_echo", overrides={"arm": "A1"})
    pipeline, factory = build_pipeline(spec)
    assert factory.__name__ == "make_echo"
    assert isinstance(pipeline, FakePipeline)
    assert pipeline.arm == "A1"  # overrides reach the factory

    with pytest.raises(RunnerError, match="cannot import"):
        resolve_factory(ArmSpec(id="X", factory="fixtures.no_such_module:make"))
    with pytest.raises(RunnerError, match="no attribute"):
        resolve_factory(ArmSpec(id="X", factory="fixtures.fake_arms:make_nothing"))
    with pytest.raises(RunnerError, match="not callable"):
        resolve_factory(ArmSpec(id="X", factory="fixtures.fake_arms:NOT_CALLABLE"))
    with pytest.raises(RunnerError, match="does not implement Pipeline"):
        build_pipeline(ArmSpec(id="X", factory="fixtures.fake_arms:make_not_a_pipeline"))
    with pytest.raises(ValueError, match=r"package\.module:callable"):
        ArmSpec(id="X", factory="not a path")


def test_registry_then_convention(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = FakePipeline("ZZ")
    register_arm("ZZ", lambda **_: pipeline)
    assert build_pipeline(ArmSpec(id="ZZ"))[0] is pipeline
    with pytest.raises(ValueError, match="already registered"):
        register_arm("ZZ", lambda **_: pipeline)

    # Unregistered, no factory: falls back to <DEFAULT_FACTORY_MODULE>:make_<id>.
    monkeypatch.setattr(runner_mod, "DEFAULT_FACTORY_MODULE", "fixtures.fake_arms")
    assert resolve_factory(ArmSpec(id="ECHO")).__name__ == "make_echo"
    with pytest.raises(RunnerError, match="none registered"):
        resolve_factory(ArmSpec(id="Q9"))


def test_config_yaml_round_trip_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "e.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "e1",
                "golden": "evals/golden/v1/golden.jsonl",
                "arms": [
                    "A1",
                    {"id": "A1-sonnet", "factory": "x.y:make_a1", "overrides": {"model": "mid"}},
                ],
                "comparisons": [["A1", "A1-sonnet"]],
                "filters": {"types": ["T2", "T3"], "limit": 5},
            }
        )
    )
    config = load_config(path)
    assert config.arm_ids == ["A1", "A1-sonnet"]
    assert config.arm("A1-sonnet").overrides == {"model": "mid"}
    assert config.concurrency == 2
    assert config.raw_dir.parts[-4:] == ("evals", "results", "raw", "e1")
    assert config.results_dir.parts[-3:] == ("evals", "results", "e1")

    bad = {"name": "e", "golden": "g.jsonl", "arms": ["A1"]}
    for change in (
        {"concurrency": 5},
        {"arms": ["A1", "A1"]},
        {"comparisons": [["A1", "A2"]]},
        {"golden_sha256": "abc"},
        {"unknown_key": 1},
        {"arms": ["a b"]},
    ):
        with pytest.raises(ValueError):  # noqa: PT011 (pydantic messages vary)
            ExperimentConfig.model_validate({**bad, **change})


def test_smoke_experiment_file_is_valid() -> None:
    config = load_config(Path(__file__).parents[2] / "configs" / "experiments" / "smoke.yaml")
    assert config.golden_path == GOLDEN_SMOKE
    assert config.golden_sha256 == GOLDEN_SMOKE_SHA256
    assert [a.factory for a in config.arms] == [
        "cardpilot.agent.pipelines:make_a1",
        "cardpilot.agent.pipelines:make_a3",
    ]


def test_filters_select_and_limit(tmp_path: Path) -> None:
    pipeline = FakePipeline("A1")
    install("A1", pipeline)
    config = make_config(tmp_path, ["A1"], filters={"types": ["T2", "T3"], "limit": 3})
    run_experiment(config)
    assert sorted(pipeline.calls) == ["smoke-02", "smoke-03", "smoke-04"]

    with pytest.raises(RunnerError, match="not in the golden set"):
        run_experiment(make_config(tmp_path, ["A1"], filters={"qids": ["nope"]}))
    with pytest.raises(RunnerError, match="not in experiment"):
        run_experiment(config, arms=["A9"])


def test_concurrency_is_bounded(tmp_path: Path) -> None:
    pipeline = FakePipeline("A1", delay=0.05)
    install("A1", pipeline)
    report = run_experiment(make_config(tmp_path, ["A1"], concurrency=3))
    assert report.ran == 8
    assert 1 <= pipeline.max_active <= 3


def test_second_runner_on_same_directory_is_refused(tmp_path: Path) -> None:
    config = make_config(tmp_path, ["A1"])
    install("A1", FakePipeline("A1"))
    with runner_mod._directory_lock(config.raw_dir), pytest.raises(RunnerError, match="another"):
        run_experiment(config)
    assert not (config.raw_dir / PROVENANCE_FILE).exists()


def test_find_config_by_name_or_path(tmp_path: Path) -> None:
    by_name = runner_mod.find_config("smoke")
    assert by_name.name == "smoke.yaml"
    assert runner_mod.find_config(str(by_name)) == by_name
    with pytest.raises(RunnerError, match="no experiment"):
        runner_mod.find_config("no-such-experiment")
    with pytest.raises(RunnerError, match="not found"):
        runner_mod.find_config(str(tmp_path / "missing.yaml"))
