"""The gate: promote or reject a candidate against the champion, per the config.

The rule comes from configs/eval.yaml and is not negotiable at run
time: overall must exceed the champion, and no category may drop
beyond the tolerance. Promotion is explicit: with --promote the
candidate's scored artifacts copy into runs/promoted/ (the one
corner of runs/ under version control) and the champion pointer in
the config moves. Rejections print their reasons; nothing is
deleted, and the finding documents the rejected variant.

Scores are only evidence when they are comparable, so before any
arithmetic the gate checks provenance: the candidate must be a full
run scored by the pinned judge (backend, model, and prompt version
from configs/judge.yaml; never the mock, which exists for tests and
CI), and the champion must carry the same judge pins and the same
question set hash. A run that fails these checks is rejected with the
reason named, whatever its numbers say.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

from corpusgate.evals.judge import category_means
from corpusgate.evals.schema import CATEGORIES

CONFIG_PATH = "configs/eval.yaml"
JUDGE_CONFIG_PATH = "configs/judge.yaml"
JUDGE_PINS = ("backend", "model", "prompt_version")


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def provenance_problems(role: str, run_dir: str | Path, judge_config: dict) -> list[str]:
    """Why this run's scores cannot stand as gate evidence; empty when they can."""
    run_dir = Path(run_dir)
    run_meta = _read_json(run_dir / "run.json")
    judge_meta = _read_json(run_dir / "judge.json")
    if run_meta is None:
        return [f"{role} {run_dir} has no run.json"]
    if judge_meta is None or not (run_dir / "scores.jsonl").exists():
        return [f"{role} {run_dir} has not been scored by a judge"]
    problems = []
    if run_meta.get("smoke_only"):
        problems.append(f"{role} is a smoke slice run, not the full question set")
    if not run_meta.get("questions_sha256"):
        problems.append(f"{role} run.json records no question set hash")
    if judge_meta.get("backend") == "mock":
        problems.append(
            f"{role} was scored by the mock judge, which exists for tests and CI only"
        )
    pinned = judge_config["judge"]
    for pin in JUDGE_PINS:
        if judge_meta.get(pin) != pinned[pin]:
            problems.append(
                f"{role} judge {pin} is {judge_meta.get(pin)!r}; "
                f"configs/judge.yaml pins {pinned[pin]!r}"
            )
    return problems


def comparability_problems(
    candidate_run: str | Path, champion_run: str | Path | None, judge_config: dict
) -> list[str]:
    problems = provenance_problems("candidate", candidate_run, judge_config)
    if champion_run is None:
        return problems
    problems += provenance_problems("champion", champion_run, judge_config)
    if not problems:
        candidate_hash = _read_json(Path(candidate_run) / "run.json")["questions_sha256"]
        champion_hash = _read_json(Path(champion_run) / "run.json")["questions_sha256"]
        if candidate_hash != champion_hash:
            problems.append(
                "candidate and champion answered different question sets "
                f"({candidate_hash[:12]} vs {champion_hash[:12]}); re-run the champion"
            )
    return problems


def verdict(
    candidate_run: str | Path,
    champion_run: str | Path | None,
    config: dict,
    judge_config: dict | None = None,
) -> dict:
    if judge_config is None:
        judge_config = yaml.safe_load(Path(JUDGE_CONFIG_PATH).read_text())
    problems = comparability_problems(candidate_run, champion_run, judge_config)
    if problems:
        return {
            "verdict": "reject",
            "reasons": [f"not comparable: {p}" for p in problems],
            "candidate": None,
            "champion": None,
            "deltas": None,
        }
    candidate = category_means(candidate_run)
    if champion_run is None:
        return {
            "verdict": "promote",
            "reasons": ["no champion exists; the first scored candidate takes the title"],
            "candidate": candidate,
            "champion": None,
            "deltas": None,
        }
    champion = category_means(champion_run)
    tolerance = config["gate"]["category_tolerance"]
    reasons = []
    deltas = {}
    for category in (*CATEGORIES, "overall"):
        deltas[category] = round(candidate[category] - champion[category], 1)
    if config["gate"]["require_overall_gain"] and candidate["overall"] <= champion["overall"]:
        reasons.append(
            f"overall must rise: candidate {candidate['overall']} vs champion "
            f"{champion['overall']}"
        )
    for category in CATEGORIES:
        drop = champion[category] - candidate[category]
        if drop > tolerance:
            reasons.append(
                f"{category} drops {round(drop, 1)} beyond tolerance {tolerance}"
            )
    return {
        "verdict": "reject" if reasons else "promote",
        "reasons": reasons or ["overall rose and every category held within tolerance"],
        "candidate": candidate,
        "champion": champion,
        "deltas": deltas,
    }


def promote_run(candidate_run: str | Path, config_path: str | Path = CONFIG_PATH) -> Path:
    """Copy the scored artifacts into runs/promoted/ and move the champion pointer."""
    candidate_run = Path(candidate_run)
    promoted_dir = Path("runs/promoted") / candidate_run.name
    promoted_dir.mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "scores.jsonl", "judge.json", "retrieval.json"):
        source = candidate_run / name
        if source.exists():
            shutil.copy2(source, promoted_dir / name)
    config_text = Path(config_path).read_text()
    config = yaml.safe_load(config_text)
    previous = config["gate"]["champion"]
    updated = config_text.replace(
        f"champion: {previous if previous is not None else 'null'}",
        f"champion: {promoted_dir}",
        1,
    )
    Path(config_path).write_text(updated)
    return promoted_dir


def render_verdict(result: dict) -> str:
    lines = [f"gate verdict: {result['verdict'].upper()}"]
    for reason in result["reasons"]:
        lines.append(f"  - {reason}")
    if result["deltas"]:
        lines.append("  deltas vs champion: " + json.dumps(result["deltas"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, help="scored candidate run directory")
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--promote", action="store_true",
                        help="on a promote verdict, move the champion pointer")
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    champion_run = config["gate"]["champion"]
    result = verdict(args.candidate, champion_run, config)
    print(render_verdict(result))
    if result["verdict"] == "promote" and args.promote:
        promoted = promote_run(args.candidate, args.config)
        print(f"champion is now {promoted}")
    elif result["verdict"] == "promote":
        print("run again with --promote to move the champion pointer")
    return 0 if result["verdict"] == "promote" else 1


if __name__ == "__main__":
    sys.exit(main())
