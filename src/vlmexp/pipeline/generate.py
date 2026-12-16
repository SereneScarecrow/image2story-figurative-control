"""
Runs the generation cycle for a vision-language experiment: one image + one prompt -> one answer.
The parameters of the experiment are stated in the config (configs/generation.yaml).

Every run lives in its own folder results/<run_id>/:
    manifest.json      facts about the run: config, models, prompts, images, status
    generations.jsonl  one line per generated answer, appended (and fsynced) right after
                       the generation, so a crash never loses finished work

If a run fails or is interrupted, it can be continued: the answers that are already in
generations.jsonl are skipped.

Prompts carry no placeholders: a prompt file is used as is. Images are all files in the
dataset folder (any names, any order); the folder is scanned on every run, so the run
manifest lists the exact images it was planned for.

Usage:
    python -m vlmexp.pipeline.generate_vlm configs/generation.yaml
    python -m vlmexp.pipeline.generate_vlm configs/generation.yaml --resume <run_id>
"""

import argparse
import itertools
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from tqdm import tqdm

from vlmexp.llm.base import LLMClient, LLMError, Request, Response, create_client
from vlmexp.llm.prompts import Prompt, load_prompt

# vlm/pipeline/generate_vlm.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "generation.yaml"
MANIFEST_NAME = "manifest.json"
GENERATIONS_NAME = "generations.jsonl"

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

MAX_ATTEMPTS = 3        # per backend call, only for backend errors (server down, rate limit, ...)
RETRY_DELAY_S = 5       # grows linearly: 5 s, 10 s, ...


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

_ALLOWED_KEYS = {
    "experiment", "backend", "temperature", "prompts", "models",
    "dataset", "seeds", "max_tokens", "schema", "extra",
}


@dataclass(frozen=True)
class VLMConfig:
    experiment: str
    backend: str
    temperature: float
    prompts: tuple[str, ...]
    models: tuple[str, ...]
    dataset_path: str
    seeds: tuple[int, ...]
    max_tokens: int | None = None
    schema: dict | None = None
    extra: dict = field(default_factory=dict)   # backend options, e.g. {num_ctx: 8192}

    def to_dict(self) -> dict:
        """JSON-compatible form (lists instead of tuples), used in the manifest."""
        return json.loads(json.dumps(asdict(self)))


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


def check_llm_options(raw: dict, errors: list[str]) -> dict:
    """
    Validates the fields every config has (experiment, backend, temperature, max_tokens, extra).
    Problems are appended to `errors`; the returned values are safe placeholders in that case.
    """
    experiment = raw.get("experiment")
    if not isinstance(experiment, str) or not re.fullmatch(r"[\w.-]+", experiment):
        errors.append("'experiment' must be a string of letters, digits, '_', '-', '.' (it becomes a folder name)")
        experiment = ""

    backend = raw.get("backend", "ollama")
    if not isinstance(backend, str) or not backend:
        errors.append("'backend' must be a string (default: ollama)")
        backend = ""

    temperature = raw.get("temperature")
    if not is_number(temperature) or temperature < 0:
        errors.append("'temperature' must be a number >= 0")
        temperature = 0.0

    max_tokens = raw.get("max_tokens")
    if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0):
        errors.append("'max_tokens' must be a positive integer or empty")
        max_tokens = None

    extra = raw.get("extra") or {}
    if not isinstance(extra, dict):
        errors.append("'extra' must be a mapping")
        extra = {}

    return {
        "experiment": experiment,
        "backend": backend,
        "temperature": float(temperature),
        "max_tokens": max_tokens,
        "extra": extra,
    }


def load_and_validate_config(config_path: Path) -> VLMConfig:
    """
    Loads the config and validates existing fields.
    All problems are collected and reported together.
    """
    raw = read_yaml_mapping(config_path)
    errors: list[str] = []

    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        errors.append(f"unknown keys: {unknown} (typo?)")

    options = check_llm_options(raw, errors)

    def string_list(key: str) -> tuple[str, ...]:
        value = raw.get(key)
        if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
            errors.append(f"'{key}' must be a non-empty list of strings")
            return ()
        if len(set(value)) != len(value):
            errors.append(f"'{key}' contains duplicates")
        return tuple(value)

    prompts = string_list("prompts")
    models = string_list("models")

    dataset = raw.get("dataset")
    dataset_path = dataset.get("path") if isinstance(dataset, dict) else None
    if not isinstance(dataset_path, str) or not dataset_path:
        errors.append("'dataset.path' must be a string")
        dataset_path = ""

    seeds = raw.get("seeds")
    if (not isinstance(seeds, list) or not seeds
            or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        errors.append("'seeds' must be a non-empty list of integers")
        seeds = []
    elif len(set(seeds)) != len(seeds):
        errors.append("'seeds' contains duplicates")

    schema = raw.get("schema")
    if schema is not None and not isinstance(schema, dict):
        errors.append("'schema' must be a mapping (valid JSON Schema object)")
        schema = None

    if errors:
        raise ConfigError(f"Invalid config {config_path}:\n  - " + "\n  - ".join(errors))

    return VLMConfig(
        experiment=options["experiment"],
        backend=options["backend"],
        temperature=options["temperature"],
        prompts=prompts,
        models=models,
        dataset_path=dataset_path,
        seeds=tuple(seeds),
        max_tokens=options["max_tokens"],
        schema=schema,
        extra=options["extra"],
    )


# ----------------------------------------------------------------------------
# inputs: images and prompts
# ----------------------------------------------------------------------------

def list_images(folder: Path) -> list[Path]:
    """All image files in the folder, sorted by name (independent of naming scheme)."""
    folder = resolve_path(folder)
    if not folder.is_dir():
        raise ConfigError(f"Dataset folder not found: {folder}")
    images = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )
    if not images:
        raise ConfigError(f"No image files in {folder} (known suffixes: {sorted(IMAGE_SUFFIXES)})")
    return images


def load_prompts(cfg: VLMConfig) -> dict[str, Prompt]:
    """
    Loads all prompts of the config. Prompts take no placeholders, so any placeholder in
    the file is an error: it would not be filled at generation time.
    """
    prompts = {}
    for name in cfg.prompts:
        path = PROMPTS_DIR / f"{name}.txt"
        if not path.is_file():
            raise ConfigError(f"Prompt file not found: {path}")
        prompt = load_prompt(path)
        if prompt.variables:
            raise ConfigError(f"Prompt {name!r} has placeholders {list(prompt.variables)}, "
                              f"which the VLM runner does not fill")
        prompts[name] = prompt
    return prompts


# ----------------------------------------------------------------------------
# run folder: manifest and generations
# ----------------------------------------------------------------------------

def build_manifest_header(
    cfg: VLMConfig,
    config_path: Path,
    client: LLMClient,
    prompts: dict[str, Prompt],
    images: list[Path],
) -> dict:
    """
    Generates the manifest header before the experiment is started: everything that is
    known before the first generation. model_info() raises LLMError if a model is not
    available, so a run fails before it starts. Prompt texts are stored in full.
    """
    return {
        "experiment": cfg.experiment,
        "started_at": now_iso(),
        "status": "running",
        "config_path": str(config_path),
        "config": cfg.to_dict(),
        "backend": client.describe(),
        "models": {model: client.model_info(model) for model in cfg.models},
        "prompts": {
            name: {"variables": list(p.variables), "template": p.template}
            for name, p in prompts.items()
        },
        "dataset": {"path": cfg.dataset_path, "images": [p.name for p in images]},
        "seeds": list(cfg.seeds),
        "n_planned": total_generations(cfg, images),
        "resumes": [],
    }


def check_resume_compatible(manifest: dict, header: dict) -> None:
    """
    A run is continued only if nothing that affects the generations has changed:
    the config, the prompt texts, the models (by digest) and the set of images.
    """
    problems = []
    if manifest.get("config") != header["config"]:
        problems.append("the config differs from the one the run was started with")
    for name, info in header["prompts"].items():
        old = manifest.get("prompts", {}).get(name)
        if old is None or old["template"] != info["template"]:
            problems.append(f"prompt {name!r} has changed")
    for model, info in header["models"].items():
        old = manifest.get("models", {}).get(model)
        if old is None or old.get("digest") != info.get("digest"):
            problems.append(f"model {model!r} is not the same build (digest differs)")
    if manifest.get("dataset", {}).get("images") != header["dataset"]["images"]:
        problems.append("the set of images differs from the one the run was started with")
    if problems:
        raise ResumeError("Cannot resume:\n  - " + "\n  - ".join(problems))


def read_done_keys(path: Path) -> set[tuple]:
    """Keys (model, prompt, seed, image) of the generations that are already saved."""
    return {
        (r["model"], r["prompt"], r["seed"], r["image"])
        for r in read_jsonl(path)
        if all(key in r for key in ("model", "prompt", "seed", "image"))
    }


# ----------------------------------------------------------------------------
# generation
# ----------------------------------------------------------------------------

def total_generations(cfg: VLMConfig, images: list[Path]) -> int:
    return len(cfg.models) * len(cfg.prompts) * len(cfg.seeds) * len(images)


def make_record(model: str, prompt: Prompt, seed: int, image: Path, request: Request, response: Response) -> dict:
    """One line of generations.jsonl: the full result of one generation."""
    valid = bool(response.text.strip()) and response.finish_reason == "stop"
    return {
        "model": model,
        "prompt": prompt.name,
        "seed": seed,
        "image": image.name,
        "temperature": request.temperature,
        "text": response.text,
        "valid": valid,  # False: empty answer or cut off by the token limit
        "finish_reason": response.finish_reason,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "latency_s": round(response.latency_s, 3),
        "backend_model": response.model,
        "reasoning": response.reasoning,
        "created_at": now_iso(),
        "raw": response.raw,
    }


def run_single_experiment(
    client: LLMClient,
    cfg: VLMConfig,
    model: str,
    prompt: Prompt,
    seed: int,
    images: list[Path],
    done: set[tuple],
    writer: JsonlWriter,
    bar: tqdm,
) -> None:
    """
    Runs a single experiment in a config grid: one (model, prompt, seed) over all images.
    Images that are already saved are skipped.
    """
    bar.set_postfix(model=model, prompt=prompt.name, seed=seed)
    for image in images:
        key = (model, prompt.name, seed, image.name)
        if key in done:
            continue
        request = Request(
            model=model,
            prompt=prompt.template,
            images=(str(image),),
            temperature=cfg.temperature,
            seed=seed,
            max_tokens=cfg.max_tokens,
            schema=cfg.schema,
            extra=dict(cfg.extra),
        )
        response = generate_with_retry(client, request)
        record = make_record(model, prompt, seed, image, request, response)
        writer.write(record)
        done.add(key)
        bar.update(1)
        if not record["valid"]:
            tqdm.write(f"[warning] {model} / {prompt.name} / seed {seed} / image {image.name}: "
                       f"finish_reason={response.finish_reason!r}, {len(response.text)} chars")


def runner(config_path: Path, resume_run_id: str | None = None, results_dir: Path = RESULTS_DIR) -> Path:
    """Runs (or continues) an experiment; returns the run folder."""
    config_path = Path(config_path)
    cfg = load_and_validate_config(config_path)
    images = list_images(Path(cfg.dataset_path))
    prompts = load_prompts(cfg)
    client = create_client(cfg.backend)

    # everything above can fail without leaving an empty run folder behind
    header = build_manifest_header(cfg, config_path, client, prompts, images)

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
        run_id = make_run_id(cfg.experiment)
        out = results_dir / run_id
        out.mkdir(parents=True)
        manifest = {"run_id": run_id, **header}

    generations_path = out / GENERATIONS_NAME
    done = read_done_keys(generations_path)
    manifest["n_done"] = len(done)
    write_json_atomic(out / MANIFEST_NAME, manifest)

    status, error = "completed", None
    try:
        with JsonlWriter(generations_path) as writer, tqdm(
            total=manifest["n_planned"], initial=len(done), desc=run_id, unit="image"
        ) as bar:
            for model, prompt_name, seed in itertools.product(cfg.models, cfg.prompts, cfg.seeds):
                run_single_experiment(client, cfg, model, prompts[prompt_name], seed, images, done, writer, bar)
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["status"] = status
        manifest["n_done"] = len(done)
        manifest["updated_at"] = now_iso()
        if error:
            manifest["error"] = error
        write_json_atomic(out / MANIFEST_NAME, manifest)
        if status != "completed":
            print(f"\nProgress saved ({len(done)}/{manifest['n_planned']}). To continue:\n"
                  f"  python -m vlm.pipeline.generate_vlm {config_path} --resume {run_id}")

    print(f"Done: {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate answers for a VLM experiment.")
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