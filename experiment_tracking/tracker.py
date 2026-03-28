"""
Experiment Tracking Infrastructure — run registry, metric store, and
artifact manager for Isomorphic Labs AI drug discovery experiments.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum
import time
import uuid


class ExperimentStatus(Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"


class MetricDirection(Enum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


@dataclass
class ExperimentConfig:
    name: str
    description: str
    tags: List[str] = field(default_factory=list)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    metric_name: str = "loss"
    metric_direction: MetricDirection = MetricDirection.MINIMIZE

    def validate(self) -> bool:
        if not self.name:
            raise ValueError("Experiment name cannot be empty")
        if not self.description:
            raise ValueError("Experiment description cannot be empty")
        return True


@dataclass
class RunRecord:
    run_id: str
    experiment_id: str
    status: ExperimentStatus
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, List[float]] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    notes: str = ""

    def duration_seconds(self) -> Optional[float]:
        if self.ended_at is None:
            return None
        return self.ended_at - self.started_at

    def best_metric(self, metric_name: str, direction: MetricDirection = MetricDirection.MINIMIZE) -> Optional[float]:
        values = self.metrics.get(metric_name, [])
        if not values:
            return None
        return min(values) if direction == MetricDirection.MINIMIZE else max(values)

    def log_metric(self, metric_name: str, value: float) -> None:
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        self.metrics[metric_name].append(value)

    def add_artifact(self, gcs_path: str) -> None:
        if gcs_path not in self.artifacts:
            self.artifacts.append(gcs_path)


class ExperimentRegistry:
    """Central registry for ML experiments and runs at Isomorphic Labs."""

    def __init__(self, project: str, storage_bucket: str):
        self.project = project
        self.storage_bucket = storage_bucket
        self._experiments: Dict[str, Dict] = {}
        self._runs: Dict[str, RunRecord] = {}

    def create_experiment(self, config: ExperimentConfig) -> str:
        config.validate()
        exp_id = f"exp-{uuid.uuid4().hex[:8]}"
        self._experiments[exp_id] = {
            "id": exp_id,
            "config": config,
            "status": ExperimentStatus.CREATED,
            "run_ids": [],
            "created_at": time.time(),
        }
        return exp_id

    def get_experiment(self, experiment_id: str) -> Optional[Dict]:
        return self._experiments.get(experiment_id)

    def list_experiments(self, tag: Optional[str] = None) -> List[Dict]:
        exps = list(self._experiments.values())
        if tag:
            exps = [e for e in exps if tag in e["config"].tags]
        return exps

    def start_run(self, experiment_id: str, hyperparameters: Dict[str, Any],
                  tags: Optional[List[str]] = None) -> str:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment {experiment_id} not found")
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        run = RunRecord(
            run_id=run_id,
            experiment_id=experiment_id,
            status=ExperimentStatus.RUNNING,
            hyperparameters=hyperparameters,
            tags=tags or [],
        )
        self._runs[run_id] = run
        self._experiments[experiment_id]["run_ids"].append(run_id)
        self._experiments[experiment_id]["status"] = ExperimentStatus.RUNNING
        return run_id

    def log_metric(self, run_id: str, metric_name: str, value: float) -> None:
        if run_id not in self._runs:
            raise KeyError(f"Run {run_id} not found")
        self._runs[run_id].log_metric(metric_name, value)

    def log_artifact(self, run_id: str, gcs_path: str) -> None:
        if run_id not in self._runs:
            raise KeyError(f"Run {run_id} not found")
        self._runs[run_id].add_artifact(gcs_path)

    def complete_run(self, run_id: str, success: bool = True) -> None:
        if run_id not in self._runs:
            raise KeyError(f"Run {run_id} not found")
        run = self._runs[run_id]
        run.status = ExperimentStatus.COMPLETED if success else ExperimentStatus.FAILED
        run.ended_at = time.time()

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        return self._runs.get(run_id)

    def list_runs(self, experiment_id: str, status: Optional[ExperimentStatus] = None) -> List[RunRecord]:
        runs = [r for r in self._runs.values() if r.experiment_id == experiment_id]
        if status:
            runs = [r for r in runs if r.status == status]
        return runs

    def get_best_run(self, experiment_id: str) -> Optional[RunRecord]:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment {experiment_id} not found")
        exp = self._experiments[experiment_id]
        config: ExperimentConfig = exp["config"]
        completed_runs = self.list_runs(experiment_id, ExperimentStatus.COMPLETED)
        if not completed_runs:
            return None
        def score(run: RunRecord):
            val = run.best_metric(config.metric_name, config.metric_direction)
            return val if val is not None else (float("inf") if config.metric_direction == MetricDirection.MINIMIZE else float("-inf"))
        reverse = config.metric_direction == MetricDirection.MAXIMIZE
        return sorted(completed_runs, key=score, reverse=reverse)[0]

    def archive_experiment(self, experiment_id: str) -> bool:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment {experiment_id} not found")
        self._experiments[experiment_id]["status"] = ExperimentStatus.ARCHIVED
        return True

    def compare_runs(self, run_ids: List[str], metric_name: str) -> List[Dict]:
        results = []
        for run_id in run_ids:
            run = self._runs.get(run_id)
            if not run:
                continue
            values = run.metrics.get(metric_name, [])
            results.append({
                "run_id": run_id,
                "experiment_id": run.experiment_id,
                "metric": metric_name,
                "values": values,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "final": values[-1] if values else None,
            })
        return results

    def get_experiment_summary(self, experiment_id: str) -> Dict:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment {experiment_id} not found")
        runs = self.list_runs(experiment_id)
        completed = [r for r in runs if r.status == ExperimentStatus.COMPLETED]
        failed = [r for r in runs if r.status == ExperimentStatus.FAILED]
        return {
            "experiment_id": experiment_id,
            "total_runs": len(runs),
            "completed_runs": len(completed),
            "failed_runs": len(failed),
            "running_runs": len([r for r in runs if r.status == ExperimentStatus.RUNNING]),
            "best_run": self.get_best_run(experiment_id),
        }
