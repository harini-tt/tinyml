"""Study settings, experiment conditions, and schedule grids."""

import math
import random
import tomllib
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

HEAD_PRECISIONS = {"bf16", "nvfp4", "int8", "int4", "int2", "int1"}


REPLICA_PRECISIONS = HEAD_PRECISIONS - {"bf16"}


OUTER_MODES = {"direct", "hierarchical", "replica_to_target"}


HEAD_MODES = {"direct", "hierarchical", "head_to_replica"}


REPLICA_MODES = {"hierarchical", "replica_to_target", "replica_ar", "head_to_replica"}


MODES = OUTER_MODES | HEAD_MODES | REPLICA_MODES | {"bf16_ar"}

DATASETS = ("gsm8k", "humaneval")


def study_datasets(study: dict) -> tuple[str, ...]:
    """The study's datasets: GSM8K and HumanEval unless it lists its own.

    `datasets = [...]` is an explicit opt-in for prompt sets outside the two scored
    benchmarks (for example Spec-Bench categories); those are ungraded.
    """
    names = study.get("datasets", DATASETS)
    if (
        not isinstance(names, (list, tuple))
        or not names
        or len(set(names)) != len(names)
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("datasets must be a nonempty list of distinct names")
    return tuple(names)


def split_counts(study: dict, split: str) -> dict[str, int]:
    """Accept a shared count or explicit counts for the study's datasets."""
    if split not in {"calibration", "evaluation"}:
        raise ValueError(f"Unknown split: {split}")
    key = f"{split}_per_dataset"
    value = study[key]
    datasets = study_datasets(study)
    counts = {dataset: value for dataset in datasets} if type(value) is int else value
    if not isinstance(counts, dict) or set(counts) != set(datasets):
        raise ValueError(
            f"{key} must be an integer or a table with {' and '.join(datasets)} counts"
        )
    if any(type(count) is not int or count < 1 for count in counts.values()):
        raise ValueError(f"{key} counts must be positive integers")
    return dict(counts)


def generation_budget(study: dict, prompt_tokens: int, requested: int | None = None) -> int:
    """Limit output by both the completion cap and remaining context space."""
    budget = (
        study["max_new_tokens"]
        if requested is None
        else min(requested, study.get("max_new_tokens", requested))
    )
    limit = study.get("max_seq_len")
    if limit is not None:
        if prompt_tokens >= limit:
            raise ValueError(
                f"Prompt has {prompt_tokens} tokens; max_seq_len={limit} leaves no output space"
            )
        budget = min(budget, limit - prompt_tokens)
    return budget


@dataclass(frozen=True)
class Schedule:
    block_size: int = 8
    buffer_cap: int = 32
    round_budget: int | None = None

    def __post_init__(self):
        if self.block_size < 1 or self.buffer_cap < 1:
            raise ValueError("Block size and buffer cap must be positive")
        if self.round_budget is not None and self.round_budget < 1:
            raise ValueError("Round budget must be positive")


@dataclass(frozen=True)
class Experiment:
    model: str
    mode: str
    head_precision: str | None = None
    replica_precision: str | None = None
    delta: float = 0.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode: {self.mode}")
        if (self.mode in HEAD_MODES) != (self.head_precision is not None):
            raise ValueError("Head precision must match the selected decoding mode")
        if (self.mode in REPLICA_MODES) != (self.replica_precision is not None):
            raise ValueError("Replica precision must match the selected decoding mode")
        if self.head_precision is not None and self.head_precision not in HEAD_PRECISIONS:
            raise ValueError("Unsupported head precision")
        if self.replica_precision is not None and self.replica_precision not in REPLICA_PRECISIONS:
            raise ValueError("Unsupported replica precision")
        if not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("Delta must be finite and nonnegative")
        if self.delta and self.mode not in OUTER_MODES:
            raise ValueError("Only BF16 outer verification may be relaxed")

    @property
    def key(self) -> str:
        """Precision identity shared by exact and relaxed schedule locks."""
        return "/".join(
            (self.model, self.mode, self.head_precision or "none", self.replica_precision or "none")
        )

    @property
    def id(self) -> str:
        return f"{self.key}/delta={self.delta:g}"

    @property
    def requires_bf16_match(self) -> bool:
        return self.delta == 0 and self.mode in OUTER_MODES

    @property
    def compares_to_bf16(self) -> bool:
        """Record exact_match / divergence_index against an in-run BF16 reference.

        Every BF16-verified mode, relaxed thresholds included: at delta > 0 the
        divergence is the quantity being traded for speed, so it is measured too.
        """
        return self.mode in OUTER_MODES


@dataclass(frozen=True)
class Trial:
    experiment: Experiment
    schedule: Schedule
    phase: str
    index: int = 0
    verification_width: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict):
        return cls(
            **{k: v for k, v in row.items() if k not in {"experiment", "schedule"}},
            experiment=Experiment(**row["experiment"]),
            schedule=Schedule(**row["schedule"]),
        )


def study_path(path: str | Path) -> Path:
    """Resolve a supplied path or a legacy study basename, without staging copies."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    root = Path(__file__).resolve().parents[1]
    if path.parent == Path("."):
        for folder in ("configs", "experiments/studies"):
            candidate = root / folder / path
            if candidate.is_file():
                return candidate
    return root / path


def load_study(path: str | Path = "configs/study.toml") -> dict:
    with study_path(path).open("rb") as stream:
        study = tomllib.load(stream)
    if study["batch_size"] != 1:
        raise ValueError("This study and reference engine require batch size one")
    for key in ("max_new_tokens", "timed_repetitions"):
        if study[key] < 1:
            raise ValueError(f"{key} must be positive")
    if "max_seq_len" in study and (
        type(study["max_seq_len"]) is not int or study["max_seq_len"] < 2
    ):
        raise ValueError("max_seq_len must be an integer of at least two tokens")
    for split in ("calibration", "evaluation"):
        split_counts(study, split)
    if study["warmup_repetitions"] < 0:
        raise ValueError("warmup_repetitions cannot be negative")
    if not isinstance(study["thinking"], bool):
        raise ValueError("thinking must be a boolean")
    matrix = study["matrix"]
    if not set(matrix["head_precisions"]) <= HEAD_PRECISIONS:
        raise ValueError("Invalid head precision in matrix")
    if not set(matrix["replica_precisions"]) <= REPLICA_PRECISIONS:
        raise ValueError("Invalid replica precision in matrix")
    if 0 not in matrix["deltas"] or any(not math.isfinite(x) or x < 0 for x in matrix["deltas"]):
        raise ValueError("The delta grid must include zero and contain nonnegative finite values")
    # The BF16 target cache must stay lossless; only replicas may store a quantized KV cache.
    replica_cache = study.get("replica_cache", {})
    if not set(replica_cache) <= REPLICA_PRECISIONS or not set(replica_cache.values()) <= (
        HEAD_PRECISIONS
    ):
        raise ValueError("replica_cache maps replica precisions to KV cache precisions")
    return study


def configurations(study: dict):
    for model in study["models"]:
        yield Experiment(model, "bf16_ar")
        for head in study["matrix"]["head_precisions"]:
            yield Experiment(model, "direct", head)
        for replica in study["matrix"]["replica_precisions"]:
            yield Experiment(model, "replica_ar", replica_precision=replica)
            yield Experiment(model, "replica_to_target", replica_precision=replica)
            for head in study["matrix"]["head_precisions"]:
                yield Experiment(model, "hierarchical", head, replica)
                yield Experiment(model, "head_to_replica", head, replica)


def schedules(mode: str, study: dict) -> list[Schedule]:
    p = study["pilot"]
    if mode in {"bf16_ar", "replica_ar"}:
        return [Schedule()]
    if mode in {"direct", "head_to_replica"}:
        return [Schedule(block_size=b) for b in p["block_sizes"]]
    blocks = p["block_sizes"] if mode == "hierarchical" else [1]
    return [Schedule(b, k) for b, k in product(blocks, p["buffer_caps"])] + [
        Schedule(b, p["round_budget_ceiling"], r) for b, r in product(blocks, p["round_budgets"])
    ]


def build_plan(study: dict, phase: str, locks: dict | None = None, modes=None) -> list[Trial]:
    result = []
    rng = random.Random(study["seed"])
    for experiment in configurations(study):
        if modes and experiment.mode not in modes:
            continue
        grid = schedules(experiment.mode, study)
        if phase == "profile":
            if experiment.mode in {"bf16_ar", "replica_ar"}:
                result.extend(
                    Trial(experiment, Schedule(), phase, i, width)
                    for i, width in enumerate(study["pilot"]["verification_widths"])
                )
        elif phase == "tune":
            rng.shuffle(grid)
            count = 1 if len(grid) == 1 else study["pilot"]["trials_per_configuration"]
            if count < len(grid):
                raise ValueError("Tuning budget must cover the largest schedule grid")
            result.extend(Trial(experiment, grid[i % len(grid)], phase, i) for i in range(count))
        elif phase == "evaluation":
            if len(grid) == 1:
                schedule = grid[0]
            elif locks is not None and experiment.key in locks:
                schedule = Schedule(**locks[experiment.key])
                if schedule not in grid:
                    raise ValueError(f"Locked schedule outside pilot grid: {experiment.key}")
            else:
                raise ValueError(f"Missing calibration schedule lock: {experiment.key}")
            deltas = study["matrix"]["deltas"] if experiment.mode in OUTER_MODES else [0.0]
            result.extend(Trial(replace(experiment, delta=d), schedule, phase) for d in deltas)
        else:
            raise ValueError(f"Unknown phase: {phase}")
    return result
