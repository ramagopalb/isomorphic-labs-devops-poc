"""
Tests for experiment tracking infrastructure: registry, runs, metrics, and artifacts.
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from experiment_tracking.tracker import (
    ExperimentRegistry, ExperimentConfig, ExperimentStatus,
    MetricDirection, RunRecord
)
import time


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def registry():
    return ExperimentRegistry(project="isomorphic-labs-dev", storage_bucket="isomorphic-artifacts")

@pytest.fixture
def minimize_config():
    return ExperimentConfig(
        name="alphafold-binding-affinity",
        description="Predict binding affinity for candidate molecules",
        tags=["drug-discovery", "alphafold", "binding"],
        hyperparameters={"lr": 1e-4, "batch_size": 32, "epochs": 100},
        metric_name="loss",
        metric_direction=MetricDirection.MINIMIZE,
    )

@pytest.fixture
def maximize_config():
    return ExperimentConfig(
        name="molecule-generation-accuracy",
        description="Maximize accuracy of generated molecule properties",
        tags=["generative", "accuracy"],
        hyperparameters={"lr": 5e-4, "latent_dim": 256},
        metric_name="accuracy",
        metric_direction=MetricDirection.MAXIMIZE,
    )

@pytest.fixture
def exp_id(registry, minimize_config):
    return registry.create_experiment(minimize_config)


# ─── ExperimentConfig Tests ───────────────────────────────────────────────────

class TestExperimentConfig:
    def test_empty_name_raises(self):
        config = ExperimentConfig(name="", description="desc")
        with pytest.raises(ValueError, match="name"):
            config.validate()

    def test_empty_description_raises(self):
        config = ExperimentConfig(name="exp", description="")
        with pytest.raises(ValueError, match="description"):
            config.validate()

    def test_valid_config(self, minimize_config):
        assert minimize_config.validate() is True

    def test_default_metric_direction_is_minimize(self):
        config = ExperimentConfig(name="exp", description="desc")
        assert config.metric_direction == MetricDirection.MINIMIZE

    def test_tags_default_empty(self):
        config = ExperimentConfig(name="exp", description="desc")
        assert config.tags == []


# ─── ExperimentRegistry Tests ─────────────────────────────────────────────────

class TestExperimentRegistry:
    def test_create_experiment_returns_id(self, registry, minimize_config):
        exp_id = registry.create_experiment(minimize_config)
        assert exp_id.startswith("exp-")
        assert len(exp_id) == 12

    def test_get_experiment(self, registry, exp_id, minimize_config):
        exp = registry.get_experiment(exp_id)
        assert exp is not None
        assert exp["config"].name == "alphafold-binding-affinity"

    def test_get_nonexistent_experiment_returns_none(self, registry):
        assert registry.get_experiment("exp-nonexistent") is None

    def test_list_experiments(self, registry, minimize_config, maximize_config):
        registry.create_experiment(minimize_config)
        registry.create_experiment(maximize_config)
        exps = registry.list_experiments()
        assert len(exps) == 2

    def test_list_experiments_by_tag(self, registry, minimize_config, maximize_config):
        registry.create_experiment(minimize_config)
        registry.create_experiment(maximize_config)
        tagged = registry.list_experiments(tag="drug-discovery")
        assert len(tagged) == 1
        assert tagged[0]["config"].name == "alphafold-binding-affinity"

    def test_start_run_returns_run_id(self, registry, exp_id):
        run_id = registry.start_run(exp_id, {"lr": 1e-4, "batch_size": 32})
        assert run_id.startswith("run-")

    def test_start_run_nonexistent_experiment_raises(self, registry):
        with pytest.raises(KeyError):
            registry.start_run("exp-nonexistent", {})

    def test_run_initial_status_is_running(self, registry, exp_id):
        run_id = registry.start_run(exp_id, {"lr": 1e-4})
        run = registry.get_run(run_id)
        assert run.status == ExperimentStatus.RUNNING

    def test_log_metric(self, registry, exp_id):
        run_id = registry.start_run(exp_id, {"lr": 1e-4})
        registry.log_metric(run_id, "loss", 1.5)
        registry.log_metric(run_id, "loss", 1.2)
        run = registry.get_run(run_id)
        assert run.metrics["loss"] == [1.5, 1.2]

    def test_log_metric_nonexistent_run_raises(self, registry):
        with pytest.raises(KeyError):
            registry.log_metric("run-nonexistent", "loss", 1.0)

    def test_log_artifact(self, registry, exp_id):
        run_id = registry.start_run(exp_id, {})
        registry.log_artifact(run_id, "gs://bucket/model.pt")
        run = registry.get_run(run_id)
        assert "gs://bucket/model.pt" in run.artifacts

    def test_complete_run_success(self, registry, exp_id):
        run_id = registry.start_run(exp_id, {})
        registry.complete_run(run_id, success=True)
        run = registry.get_run(run_id)
        assert run.status == ExperimentStatus.COMPLETED
        assert run.ended_at is not None

    def test_complete_run_failure(self, registry, exp_id):
        run_id = registry.start_run(exp_id, {})
        registry.complete_run(run_id, success=False)
        run = registry.get_run(run_id)
        assert run.status == ExperimentStatus.FAILED

    def test_list_runs_by_status(self, registry, exp_id):
        r1 = registry.start_run(exp_id, {"lr": 1e-4})
        r2 = registry.start_run(exp_id, {"lr": 5e-4})
        registry.complete_run(r1, success=True)
        completed = registry.list_runs(exp_id, ExperimentStatus.COMPLETED)
        running = registry.list_runs(exp_id, ExperimentStatus.RUNNING)
        assert len(completed) == 1
        assert len(running) == 1

    def test_get_best_run_minimize(self, registry, exp_id):
        r1 = registry.start_run(exp_id, {"lr": 1e-4})
        r2 = registry.start_run(exp_id, {"lr": 5e-4})
        registry.log_metric(r1, "loss", 0.8)
        registry.log_metric(r1, "loss", 0.5)
        registry.log_metric(r2, "loss", 0.9)
        registry.log_metric(r2, "loss", 0.7)
        registry.complete_run(r1, success=True)
        registry.complete_run(r2, success=True)
        best = registry.get_best_run(exp_id)
        assert best.run_id == r1   # r1 has lower min loss

    def test_get_best_run_no_completed_returns_none(self, registry, exp_id):
        registry.start_run(exp_id, {"lr": 1e-4})
        assert registry.get_best_run(exp_id) is None

    def test_compare_runs(self, registry, exp_id):
        r1 = registry.start_run(exp_id, {"lr": 1e-4})
        r2 = registry.start_run(exp_id, {"lr": 5e-4})
        registry.log_metric(r1, "loss", 1.0)
        registry.log_metric(r2, "loss", 0.8)
        comparison = registry.compare_runs([r1, r2], "loss")
        assert len(comparison) == 2
        assert all("min" in c for c in comparison)
        assert all("max" in c for c in comparison)

    def test_archive_experiment(self, registry, exp_id):
        result = registry.archive_experiment(exp_id)
        assert result is True
        exp = registry.get_experiment(exp_id)
        assert exp["status"] == ExperimentStatus.ARCHIVED

    def test_archive_nonexistent_raises(self, registry):
        with pytest.raises(KeyError):
            registry.archive_experiment("exp-nonexistent")

    def test_get_experiment_summary(self, registry, exp_id):
        r1 = registry.start_run(exp_id, {})
        r2 = registry.start_run(exp_id, {})
        registry.complete_run(r1, success=True)
        registry.complete_run(r2, success=False)
        summary = registry.get_experiment_summary(exp_id)
        assert summary["total_runs"] == 2
        assert summary["completed_runs"] == 1
        assert summary["failed_runs"] == 1


# ─── RunRecord Tests ──────────────────────────────────────────────────────────

class TestRunRecord:
    def test_duration_none_when_not_ended(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.RUNNING, {})
        assert run.duration_seconds() is None

    def test_duration_calculated(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.RUNNING, {})
        run.started_at = 1000.0
        run.ended_at = 1060.0
        assert run.duration_seconds() == 60.0

    def test_best_metric_minimize(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.COMPLETED, {})
        run.log_metric("loss", 1.0)
        run.log_metric("loss", 0.5)
        run.log_metric("loss", 0.8)
        assert run.best_metric("loss", MetricDirection.MINIMIZE) == 0.5

    def test_best_metric_maximize(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.COMPLETED, {})
        run.log_metric("accuracy", 0.7)
        run.log_metric("accuracy", 0.92)
        run.log_metric("accuracy", 0.85)
        assert run.best_metric("accuracy", MetricDirection.MAXIMIZE) == 0.92

    def test_best_metric_empty_returns_none(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.COMPLETED, {})
        assert run.best_metric("loss") is None

    def test_log_metric_appends(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.RUNNING, {})
        run.log_metric("loss", 1.0)
        run.log_metric("loss", 0.9)
        assert len(run.metrics["loss"]) == 2

    def test_add_artifact_no_duplicates(self):
        run = RunRecord("r1", "exp-1", ExperimentStatus.RUNNING, {})
        run.add_artifact("gs://bucket/model.pt")
        run.add_artifact("gs://bucket/model.pt")
        assert len(run.artifacts) == 1
