"""
Runs the LLM judge over the generated texts of a VLM experiment.

The parameters are stated in the config (configs/evaluation.yaml).
The texts to judge come from the generations.jsonl of a generation run.

Every run lives in its own folder results/<experiment>_judge_<time>/:
    manifest.json     facts about the run: config, judge model, prompt, inputs, status
    judgments.jsonl   one line per judged text, appended (and fsynced) right after the call

Each line keeps the metadata of the generation (model, prompt, seed, image), the judged
text and the judge's answer. If a run fails or is interrupted, it can be continued:
the texts that are already in judgments.jsonl are skipped.

Usage:
    python -m vlmexp.pipeline.evaluate configs/evaluation.yaml
    python -m vlmexp.pipeline.evaluate configs/evaluation.yaml --resume <run_id>
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from tqdm import tqdm

from vlmexp.llm.base import LLMClient, LLMError, Request, Response, create_client
from vlmexp.llm.prompts import Prompt, load_prompt

# vlmexp/pipeline/evaluate.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROMPTS_DIR = PROJECT_ROOT / "prompts"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "evaluation.yaml"
MANIFEST_NAME = "manifest.json"
JUDGMENTS_NAME = "judgments.jsonl"

MAX_ATTEMPTS = 3        # per backend call, only for backend errors
RETRY_DELAY_S = 5       # grows linearly: 5 s, 10 s, ...

# metadata of a generation that is copied to the result
GENERATION_META = ("model", "prompt", "seed", "image")


class ConfigError(ValueError):
    """The config (or a file it refers to) is invalid."""


class ResumeError(RuntimeError):
    """The run cannot be continued (not found, or something changed since it started)."""


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def resolve_path(path: str | Path) -> Path:
    """Relative paths in configs are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_run_id(experiment: str) -> str:
    return f"{experiment}_{datetime.now():%Y%m%d-%H%M%S}"


def write_json_atomic(path: Path, data: dict) -> None:
    """A crash in the middle of writing never leaves a broken manifest."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class JsonlWriter:
    """Append-only JSON lines file; every record is flushed to disk immediately."""

    def __init__(self, path: Path):
        needs_newline = False
        if path.exists() and path.stat().st_size > 0:
            with path.open("rb") as file:  # a crash can leave the last line unfinished
                file.seek(-1, os.SEEK_END)
                needs_newline = file.read(1) != b"\n"
        self._file = path.open("a", encoding="utf-8", newline="\n")
        if needs_newline:
            self._file.write("\n")
            self._file.flush()

    def write(self, record: dict) -> None:
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._file.close()


def read_jsonl(path: Path) -> list[dict]:
    """All records of a JSON lines file; unfinished or broken lines (left by a crash) are skipped."""
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def read_yaml_mapping(config_path: Path) -> dict:
    config_path = Path(config_path)
    if not config_path.is_file():
        raise ConfigError(f"Config not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{config_path}: cannot parse YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path}: expected a mapping at the top level")
    return raw


def generate_with_retry(client: LLMClient, request: Request) -> Response:
    """Backend errors are retried a few times; if the backend stays down, the error is raised."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return client.generate(request)
        except LLMError as error:
            if attempt == MAX_ATTEMPTS:
                raise
            delay = RETRY_DELAY_S * attempt
            tqdm.write(f"{error} - retry {attempt}/{MAX_ATTEMPTS - 1} in {delay} s")
            time.sleep(delay)


# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationConfig:
    experiment: str
    backend: str
    model: str
    temperature: float
    prompt: str
    dataset_path: str
    generated_path: str
    schema: dict
    max_tokens: int | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-compatible form, used in the manifest."""
        return json.loads(json.dumps(asdict(self)))


def load_config(config_path: Path) -> EvaluationConfig:
    """Loads the config; the fields are taken as is, without validation."""
    raw = read_yaml_mapping(config_path)
    paths = raw.get("path") or {}
    return EvaluationConfig(
        experiment=raw["experiment"],
        backend=raw.get("backend", "ollama"),
        model=raw["model"],
        temperature=float(raw.get("temperature", 0.0)),
        prompt=raw["prompt"],
        dataset_path=paths.get("dataset", ""),
        generated_path=paths["generated_texts"],
        schema=raw["schema"],
        max_tokens=raw.get("max_tokens"),
        extra=raw.get("extra") or {},
    )


# ----------------------------------------------------------------------------
# inputs: generated texts
# ----------------------------------------------------------------------------
# A task is one text to judge:
#   {"meta": {...}, "text": str | None, "skip_reason": str | None}

def task_key(meta: dict) -> tuple:
    """Identity of a task; the same for the task and for the line saved for it."""
    return (meta.get("model"), meta["prompt"], meta.get("seed"), meta["image"])


def extract_generated_text(record: dict) -> tuple[str | None, str | None]:
    """Returns (text, skip reason) for one generation record."""
    if record.get("valid") is False:
        return None, "generation is marked invalid (empty or cut off)"
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, "empty generation text"
    return text, None


def load_generated_tasks(path: Path) -> list[dict]:
    """
    Reads generations.jsonl. A text generated twice (e.g. after a repeated run): the last
    record counts. Each task keeps the generation metadata and the image name.
    """
    if not path.is_file():
        raise ConfigError(f"Generations not found: {path}")
    latest = {}
    for record in read_jsonl(path):
        if all(key in record for key in ("model", "prompt", "seed", "image")):
            latest[(record["model"], record["prompt"], record["seed"], record["image"])] = record
    if not latest:
        raise ConfigError(f"No generations in {path}")

    tasks = []
    for record in latest.values():
        text, skip_reason = extract_generated_text(record)
        tasks.append({
            "meta": {key: record.get(key) for key in GENERATION_META},
            "text": text,
            "skip_reason": skip_reason,
        })
    return tasks


def image_path_for(cfg: EvaluationConfig, image_name: str) -> Path:
    """Absolute path of the image the generation was made from."""
    return resolve_path(cfg.dataset_path) / image_name


# ----------------------------------------------------------------------------
# judge answer
# ----------------------------------------------------------------------------

def validate_answer(answer, schema: dict) -> list[str]:
    """Checks the answer against the (flat) JSON schema: required, types, ranges, extra keys."""
    if not isinstance(answer, dict):
        return ["the answer is not a JSON object"]
    problems = []
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in answer:
            problems.append(f"missing '{key}'")
    if schema.get("additionalProperties") is False:
        unexpected = sorted(set(answer) - set(properties))
        if unexpected:
            problems.append(f"unexpected keys {unexpected}")
    for key, spec in properties.items():
        if key not in answer:
            continue
        value, kind = answer[key], spec.get("type")
        if kind == "integer":
            right_type = isinstance(value, int) and not isinstance(value, bool)
        elif kind == "number":
            right_type = is_number(value)
        elif kind == "string":
            right_type = isinstance(value, str)
        else:
            right_type = True
        if not right_type:
            problems.append(f"'{key}' must be {kind}")
            continue
        if kind in ("integer", "number"):
            if "minimum" in spec and value < spec["minimum"]:
                problems.append(f"'{key}'={value} is below {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                problems.append(f"'{key}'={value} is above {spec['maximum']}")
    return problems


def parse_answer(text: str, schema: dict) -> tuple[dict | None, str | None]:
    """Returns (answer, None) or (None, what is wrong)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):  # some models wrap JSON in a code fence
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    try:
        answer = json.loads(cleaned)
    except json.JSONDecodeError as error:
        return None, f"the answer is not valid JSON ({error.msg})"
    problems = validate_answer(answer, schema)
    if problems:
        return None, "; ".join(problems)
    return answer, None


def judge_task(client: LLMClient, cfg: EvaluationConfig, prompt: Prompt, task: dict) -> dict:
    """One line of judgments.jsonl: metadata, the judged text and the judge's answer."""
    record = {**task["meta"], "text": task["text"]}
    if task["skip_reason"]:
        return {**record, "status": "skipped", "reason": task["skip_reason"], "answer": None,
                "judge_text": None, "created_at": now_iso()}

    image = image_path_for(cfg, task["meta"]["image"])
    request = Request(
        model=cfg.model,
        prompt=prompt.render(text=task["text"]),
        images=(str(image),),
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        schema=cfg.schema,
        extra=dict(cfg.extra),
    )
    response = generate_with_retry(client, request)
    answer, problem = parse_answer(response.text, cfg.schema)
    if problem and response.finish_reason != "stop":
        problem += f" (finish_reason={response.finish_reason!r})"
    return {
        **record,
        "status": "ok" if answer is not None else "invalid_answer",
        "reason": problem,
        "answer": answer,
        "judge_text": response.text,
        "finish_reason": response.finish_reason,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "latency_s": round(response.latency_s, 3),
        "judge_model": response.model,
        "created_at": now_iso(),
        "raw": response.raw,
    }


# ----------------------------------------------------------------------------
# run folder: manifest and results
# ----------------------------------------------------------------------------

def read_done_keys(path: Path) -> set[tuple]:
    """Keys of the texts that already have a line in judgments.jsonl."""
    return {task_key(r) for r in read_jsonl(path) if "prompt" in r and "image" in r}


def build_manifest_header(
    cfg: EvaluationConfig,
    config_path: Path,
    client: LLMClient,
    prompt: Prompt,
    tasks: list[dict],
) -> dict:
    """
    Everything that is known before the first judgment.
    model_info() raises LLMError if the judge model is not available, so a run fails before it starts.
    """
    generated_path = resolve_path(cfg.generated_path)
    return {
        "experiment": cfg.experiment,
        "started_at": now_iso(),
        "status": "running",
        "config_path": str(config_path),
        "config": cfg.to_dict(),
        "backend": client.describe(),
        "judge_model": client.model_info(cfg.model),
        "prompt": {"name": prompt.name, "variables": list(prompt.variables), "template": prompt.template},
        "inputs": {
            "dataset": cfg.dataset_path,
            "generated": cfg.generated_path,
            "generation_run": generated_path.parent.name,
            "n_tasks": len(tasks),
        },
        "n_planned": len(tasks),
        "resumes": [],
    }


def check_resume_compatible(manifest: dict, header: dict) -> None:
    """A run is continued only if the config, the prompt text and the inputs are the same."""
    problems = []
    if manifest.get("config") != header["config"]:
        problems.append("the config differs from the one the run was started with")
    if manifest.get("prompt", {}).get("template") != header["prompt"]["template"]:
        problems.append(f"prompt {header['prompt']['name']!r} has changed")
    if manifest.get("inputs", {}).get("n_tasks") != header["inputs"]["n_tasks"]:
        problems.append("the number of texts to judge has changed (the input file is not the same)")
    if problems:
        raise ResumeError("Cannot resume:\n  - " + "\n  - ".join(problems))


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------

def runner(config_path: Path, resume_run_id: str | None = None, results_dir: Path = RESULTS_DIR) -> Path:
    """Runs (or continues) the evaluation; returns the run folder."""
    config_path = Path(config_path)
    cfg = load_config(config_path)

    prompt_path = PROMPTS_DIR / f"{cfg.prompt}.txt"
    if not prompt_path.is_file():
        raise ConfigError(f"Prompt file not found: {prompt_path}")
    prompt = load_prompt(prompt_path)

    tasks = load_generated_tasks(resolve_path(cfg.generated_path))
    client = create_client(cfg.backend)

    # everything above can fail without leaving an empty run folder behind
    header = build_manifest_header(cfg, config_path, client, prompt, tasks)

    if resume_run_id:
        run_id = resume_run_id
        out = results_dir / run_id
        if not (out / MANIFEST_NAME).is_file():
            raise ResumeError(f"Run {run_id!r} not found in {results_dir}")
        manifest = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
        check_resume_compatible(manifest, header)
        manifest["status"] = "running"
        manifest.pop("error", None)
        manifest["resumes"].append({"at": now_iso(), "backend": header["backend"]})
    else:
        run_id = make_run_id(f"{cfg.experiment}_judge")
        out = results_dir / run_id
        out.mkdir(parents=True)
        manifest = {"run_id": run_id, **header}

    judgments_path = out / JUDGMENTS_NAME
    done = read_done_keys(judgments_path)
    manifest["n_done"] = len(done)
    write_json_atomic(out / MANIFEST_NAME, manifest)

    status, error = "completed", None
    try:
        with JsonlWriter(judgments_path) as writer, tqdm(
            total=len(tasks), initial=len(done), desc=run_id, unit="text"
        ) as bar:
            for task in tasks:
                key = task_key(task["meta"])
                if key in done:
                    continue
                bar.set_postfix(model=task["meta"].get("model"), prompt=task["meta"]["prompt"])
                record = judge_task(client, cfg, prompt, task)
                writer.write(record)
                done.add(key)
                bar.update(1)
                if record["status"] != "ok":
                    tqdm.write(f"[{record['status']}] {key}: {record['reason']}")
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["status"] = status
        manifest["n_done"] = len(done)
        manifest["status_counts"] = dict(Counter(r.get("status") for r in read_jsonl(judgments_path)))
        manifest["updated_at"] = now_iso()
        if error:
            manifest["error"] = error
        write_json_atomic(out / MANIFEST_NAME, manifest)
        if status != "completed":
            print(f"\nProgress saved ({len(done)}/{len(tasks)}). To continue:\n"
                  f"  python -m vlmexp.pipeline.evaluate {config_path} --resume {run_id}")

    print(f"Done: {out}  {manifest['status_counts']}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the LLM judge over generated texts.")
    parser.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG,
                        help=f"path to the config (default: {DEFAULT_CONFIG.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--resume", metavar="RUN_ID",
                        help="continue an existing run (folder name in results/)")
    args = parser.parse_args(argv)
    try:
        runner(args.config, resume_run_id=args.resume)
    except (ConfigError, ResumeError, LLMError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())