"""
Tests for ML training pipeline orchestrator, Kubernetes Jobs, and artifact management.
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml_pipeline.pipeline_orchestrator import (
    PipelineOrchestrator, TrainingJobSpec, NamespaceQuota,
    ArtifactManager, JobStatus, ResourceTier, RESOURCE_PROFILES
)


# ─── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def orchestrator():
    return PipelineOrchestrator(cluster_name="ml-research-cluster")

@pytest.fixture
def small_job_spec():
    return TrainingJobSpec(
        name="alphafold-test-run",
        image="gcr.io/isomorphic/trainer:latest",
        command=["python", "train.py", "--epochs=10"],
        resource_tier=ResourceTier.SMALL,
        namespace="ml-training",
        experiment_id="exp-001",
        artifact_bucket="gs://isomorphic-artifacts",
    )

@pytest.fixture
def gpu_job_spec():
    return TrainingJobSpec(
        name="molecule-gpu-run",
        image="gcr.io/isomorphic/gpu-trainer:latest",
        command=["python", "train_gpu.py"],
        resource_tier=ResourceTier.GPU_SINGLE,
        namespace="ml-gpu",
        experiment_id="exp-002",
    )

@pytest.fixture
def quota():
    return NamespaceQuota(
        namespace="ml-training",
        max_cpu=16,
        max_memory_gi=64,
        max_gpu=2,
        max_jobs=5,
    )

@pytest.fixture
def artifact_manager():
    return ArtifactManager(bucket="isomorphic-artifacts", project="isomorphic-labs-dev")


# ─── TrainingJobSpec Tests ────────────────────────────────────────────────────

class TestTrainingJobSpec:
    def test_validate_empty_name(self):
        spec = TrainingJobSpec(name="", image="img:latest", command=["run"],
                               resource_tier=ResourceTier.SMALL)
        with pytest.raises(ValueError, match="name"):
            spec.validate()

    def test_validate_empty_image(self):
        spec = TrainingJobSpec(name="job", image="", command=["run"],
                               resource_tier=ResourceTier.SMALL)
        with pytest.raises(ValueError, match="image"):
            spec.validate()

    def test_validate_empty_command(self):
        spec = TrainingJobSpec(name="job", image="img:latest", command=[],
                               resource_tier=ResourceTier.SMALL)
        with pytest.raises(ValueError, match="command"):
            spec.validate()

    def test_validate_negative_retries(self):
        spec = TrainingJobSpec(name="job", image="img:latest", command=["run"],
                               resource_tier=ResourceTier.SMALL, max_retries=-1)
        with pytest.raises(ValueError, match="max_retries"):
            spec.validate()

    def test_validate_zero_ttl(self):
        spec = TrainingJobSpec(name="job", image="img:latest", command=["run"],
                               resource_tier=ResourceTier.SMALL, ttl_seconds=0)
        with pytest.raises(ValueError, match="ttl_seconds"):
            spec.validate()

    def test_valid_spec(self, small_job_spec):
        assert small_job_spec.validate() is True

    def test_k8s_manifest_structure(self, small_job_spec):
        manifest = small_job_spec.to_k8s_job_manifest()
        assert manifest["kind"] == "Job"
        assert manifest["apiVersion"] == "batch/v1"
        assert manifest["metadata"]["name"] == "alphafold-test-run"
        assert manifest["metadata"]["namespace"] == "ml-training"

    def test_k8s_manifest_resource_tier(self, small_job_spec):
        manifest = small_job_spec.to_k8s_job_manifest()
        container = manifest["spec"]["template"]["spec"]["containers"][0]
        assert container["resources"]["requests"]["cpu"] == "2"
        assert container["resources"]["requests"]["memory"] == "8Gi"

    def test_k8s_manifest_gpu_adds_limit(self, gpu_job_spec):
        manifest = gpu_job_spec.to_k8s_job_manifest()
        container = manifest["spec"]["template"]["spec"]["containers"][0]
        assert "nvidia.com/gpu" in container["resources"]["limits"]
        assert container["resources"]["limits"]["nvidia.com/gpu"] == 1

    def test_small_job_no_gpu_in_manifest(self, small_job_spec):
        manifest = small_job_spec.to_k8s_job_manifest()
        container = manifest["spec"]["template"]["spec"]["containers"][0]
        assert "nvidia.com/gpu" not in container["resources"]["limits"]

    def test_manifest_backoff_limit(self, small_job_spec):
        manifest = small_job_spec.to_k8s_job_manifest()
        assert manifest["spec"]["backoffLimit"] == small_job_spec.max_retries


# ─── NamespaceQuota Tests ─────────────────────────────────────────────────────

class TestNamespaceQuota:
    def test_negative_cpu_raises(self):
        q = NamespaceQuota("ns", max_cpu=-1, max_memory_gi=64, max_gpu=2, max_jobs=5)
        with pytest.raises(ValueError, match="max_cpu"):
            q.validate()

    def test_negative_gpu_raises(self):
        q = NamespaceQuota("ns", max_cpu=8, max_memory_gi=64, max_gpu=-1, max_jobs=5)
        with pytest.raises(ValueError, match="max_gpu"):
            q.validate()

    def test_valid_quota(self, quota):
        assert quota.validate() is True


# ─── PipelineOrchestrator Tests ───────────────────────────────────────────────

class TestPipelineOrchestrator:
    def test_submit_job_returns_id(self, orchestrator, small_job_spec):
        job_id = orchestrator.submit_job(small_job_spec)
        assert job_id is not None
        assert len(job_id) == 8

    def test_submitted_job_is_running(self, orchestrator, small_job_spec):
        job_id = orchestrator.submit_job(small_job_spec)
        assert orchestrator.get_job_status(job_id) == JobStatus.RUNNING

    def test_complete_job_success(self, orchestrator, small_job_spec):
        job_id = orchestrator.submit_job(small_job_spec)
        orchestrator.complete_job(job_id, success=True)
        assert orchestrator.get_job_status(job_id) == JobStatus.SUCCEEDED

    def test_complete_job_failure(self, orchestrator, small_job_spec):
        job_id = orchestrator.submit_job(small_job_spec)
        orchestrator.complete_job(job_id, success=False)
        assert orchestrator.get_job_status(job_id) == JobStatus.FAILED

    def test_cancel_job(self, orchestrator, small_job_spec):
        job_id = orchestrator.submit_job(small_job_spec)
        orchestrator.cancel_job(job_id)
        assert orchestrator.get_job_status(job_id) == JobStatus.CANCELLED

    def test_get_status_nonexistent_raises(self, orchestrator):
        with pytest.raises(KeyError):
            orchestrator.get_job_status("nonexistent")

    def test_quota_enforced_max_jobs(self, orchestrator, quota):
        orchestrator.set_namespace_quota(quota)
        specs = [
            TrainingJobSpec(f"job-{i}", "img:latest", ["run"],
                            ResourceTier.SMALL, "ml-training")
            for i in range(5)
        ]
        for spec in specs:
            orchestrator.submit_job(spec)
        extra = TrainingJobSpec("job-overflow", "img:latest", ["run"],
                                ResourceTier.SMALL, "ml-training")
        with pytest.raises(RuntimeError, match="quota"):
            orchestrator.submit_job(extra)

    def test_quota_enforced_gpu(self, orchestrator):
        gpu_quota = NamespaceQuota("ml-gpu", max_cpu=8, max_memory_gi=64, max_gpu=0, max_jobs=10)
        orchestrator.set_namespace_quota(gpu_quota)
        gpu_spec = TrainingJobSpec("gpu-job", "img:latest", ["run"],
                                   ResourceTier.GPU_SINGLE, "ml-gpu")
        with pytest.raises(RuntimeError, match="GPU"):
            orchestrator.submit_job(gpu_spec)

    def test_list_jobs_by_status(self, orchestrator, small_job_spec, gpu_job_spec):
        jid1 = orchestrator.submit_job(small_job_spec)
        jid2 = orchestrator.submit_job(gpu_job_spec)
        orchestrator.complete_job(jid1, success=True)
        running = orchestrator.list_jobs(status=JobStatus.RUNNING)
        succeeded = orchestrator.list_jobs(status=JobStatus.SUCCEEDED)
        assert len(running) == 1
        assert len(succeeded) == 1

    def test_resource_utilisation(self, orchestrator, small_job_spec):
        orchestrator.submit_job(small_job_spec)
        util = orchestrator.get_resource_utilisation("ml-training")
        assert util["running_jobs"] == 1
        assert util["total_cpu_cores"] == 2

    def test_cleanup_completed_jobs(self, orchestrator, small_job_spec):
        jid = orchestrator.submit_job(small_job_spec)
        orchestrator.complete_job(jid, success=True)
        removed = orchestrator.cleanup_completed_jobs("ml-training")
        assert removed == 1
        assert orchestrator.list_jobs(namespace="ml-training") == []


# ─── ArtifactManager Tests ────────────────────────────────────────────────────

class TestArtifactManager:
    def test_store_artifact_returns_gcs_path(self, artifact_manager):
        path = artifact_manager.store_artifact("exp-001", "model", "/tmp/model.pt")
        assert path.startswith("gs://isomorphic-artifacts")
        assert "exp-001" in path
        assert "model" in path

    def test_get_artifact(self, artifact_manager):
        artifact_manager.store_artifact("exp-001", "model", "/tmp/model.pt")
        artifact = artifact_manager.get_artifact("exp-001", "model")
        assert artifact is not None
        assert artifact["experiment_id"] == "exp-001"
        assert artifact["artifact_type"] == "model"

    def test_list_artifacts_for_experiment(self, artifact_manager):
        artifact_manager.store_artifact("exp-001", "model", "/tmp/model.pt")
        artifact_manager.store_artifact("exp-001", "metrics", "/tmp/metrics.json")
        artifact_manager.store_artifact("exp-002", "model", "/tmp/model2.pt")
        artifacts = artifact_manager.list_artifacts("exp-001")
        assert len(artifacts) == 2

    def test_delete_artifact(self, artifact_manager):
        artifact_manager.store_artifact("exp-001", "model", "/tmp/model.pt")
        result = artifact_manager.delete_artifact("exp-001", "model")
        assert result is True
        assert artifact_manager.get_artifact("exp-001", "model") is None

    def test_delete_nonexistent_raises(self, artifact_manager):
        with pytest.raises(KeyError):
            artifact_manager.delete_artifact("exp-999", "model")

    def test_get_gcs_uri(self, artifact_manager):
        artifact_manager.store_artifact("exp-001", "checkpoint", "/tmp/ckpt.pt")
        uri = artifact_manager.get_gcs_uri("exp-001", "checkpoint")
        assert uri.startswith("gs://")

    def test_store_empty_experiment_id_raises(self, artifact_manager):
        with pytest.raises(ValueError, match="experiment_id"):
            artifact_manager.store_artifact("", "model", "/tmp/model.pt")
