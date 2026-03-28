"""
ML Training Pipeline Orchestrator — manages Kubernetes Jobs for model training,
resource quota enforcement, and artifact storage for Isomorphic Labs AI workloads.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum
import uuid
import time


class JobStatus(Enum):
    PENDING = "Pending"
    RUNNING = "Running"
    SUCCEEDED = "Succeeded"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class ResourceTier(Enum):
    SMALL = "small"       # 2 CPU, 8Gi RAM
    MEDIUM = "medium"     # 4 CPU, 16Gi RAM
    LARGE = "large"       # 8 CPU, 32Gi RAM
    GPU_SINGLE = "gpu-1"  # 8 CPU, 64Gi RAM, 1 GPU
    GPU_MULTI = "gpu-4"   # 32 CPU, 256Gi RAM, 4 GPU


RESOURCE_PROFILES = {
    ResourceTier.SMALL:      {"cpu": "2", "memory": "8Gi", "gpu": 0},
    ResourceTier.MEDIUM:     {"cpu": "4", "memory": "16Gi", "gpu": 0},
    ResourceTier.LARGE:      {"cpu": "8", "memory": "32Gi", "gpu": 0},
    ResourceTier.GPU_SINGLE: {"cpu": "8", "memory": "64Gi", "gpu": 1},
    ResourceTier.GPU_MULTI:  {"cpu": "32", "memory": "256Gi", "gpu": 4},
}


@dataclass
class TrainingJobSpec:
    name: str
    image: str
    command: List[str]
    resource_tier: ResourceTier
    namespace: str = "ml-training"
    experiment_id: Optional[str] = None
    env_vars: Dict[str, str] = field(default_factory=dict)
    artifact_bucket: str = ""
    max_retries: int = 2
    ttl_seconds: int = 86400  # 24h

    def validate(self) -> bool:
        if not self.name:
            raise ValueError("Job name cannot be empty")
        if not self.image:
            raise ValueError("Job image cannot be empty")
        if not self.command:
            raise ValueError("Job command cannot be empty")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be > 0, got {self.ttl_seconds}")
        return True

    def to_k8s_job_manifest(self) -> Dict:
        self.validate()
        resources = RESOURCE_PROFILES[self.resource_tier]
        manifest = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": self.name,
                "namespace": self.namespace,
                "labels": {
                    "app": "ml-training",
                    "experiment": self.experiment_id or "none",
                },
            },
            "spec": {
                "backoffLimit": self.max_retries,
                "ttlSecondsAfterFinished": self.ttl_seconds,
                "template": {
                    "spec": {
                        "restartPolicy": "Never",
                        "containers": [{
                            "name": "trainer",
                            "image": self.image,
                            "command": self.command,
                            "env": [{"name": k, "value": v} for k, v in self.env_vars.items()],
                            "resources": {
                                "requests": {"cpu": resources["cpu"], "memory": resources["memory"]},
                                "limits": {"cpu": resources["cpu"], "memory": resources["memory"]},
                            },
                        }],
                    }
                },
            },
        }
        if resources["gpu"] > 0:
            manifest["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] = resources["gpu"]
        return manifest


@dataclass
class NamespaceQuota:
    namespace: str
    max_cpu: int       # cores
    max_memory_gi: int
    max_gpu: int
    max_jobs: int

    def validate(self) -> bool:
        for attr, val in [("max_cpu", self.max_cpu), ("max_memory_gi", self.max_memory_gi),
                          ("max_gpu", self.max_gpu), ("max_jobs", self.max_jobs)]:
            if val < 0:
                raise ValueError(f"{attr} must be >= 0, got {val}")
        return True


class PipelineOrchestrator:
    """Orchestrates ML training pipelines on Kubernetes for Isomorphic Labs."""

    def __init__(self, cluster_name: str, default_namespace: str = "ml-training"):
        self.cluster_name = cluster_name
        self.default_namespace = default_namespace
        self._jobs: Dict[str, Dict] = {}
        self._quotas: Dict[str, NamespaceQuota] = {}
        self._running_counts: Dict[str, int] = {}

    def submit_job(self, spec: TrainingJobSpec) -> str:
        spec.validate()
        # Check quota
        quota = self._quotas.get(spec.namespace)
        if quota:
            current = self._running_counts.get(spec.namespace, 0)
            if current >= quota.max_jobs:
                raise RuntimeError(f"Namespace {spec.namespace} at job quota limit ({quota.max_jobs})")
            resources = RESOURCE_PROFILES[spec.resource_tier]
            if resources["gpu"] > 0 and resources["gpu"] > quota.max_gpu:
                raise RuntimeError(f"GPU request {resources['gpu']} exceeds namespace quota {quota.max_gpu}")

        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = {
            "id": job_id,
            "spec": spec,
            "status": JobStatus.RUNNING,
            "manifest": spec.to_k8s_job_manifest(),
            "submitted_at": time.time(),
        }
        self._running_counts[spec.namespace] = self._running_counts.get(spec.namespace, 0) + 1
        return job_id

    def get_job_status(self, job_id: str) -> JobStatus:
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found")
        return self._jobs[job_id]["status"]

    def complete_job(self, job_id: str, success: bool = True) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found")
        job = self._jobs[job_id]
        job["status"] = JobStatus.SUCCEEDED if success else JobStatus.FAILED
        ns = job["spec"].namespace
        self._running_counts[ns] = max(0, self._running_counts.get(ns, 1) - 1)
        return True

    def cancel_job(self, job_id: str) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job {job_id} not found")
        self._jobs[job_id]["status"] = JobStatus.CANCELLED
        ns = self._jobs[job_id]["spec"].namespace
        self._running_counts[ns] = max(0, self._running_counts.get(ns, 1) - 1)
        return True

    def set_namespace_quota(self, quota: NamespaceQuota) -> bool:
        quota.validate()
        self._quotas[quota.namespace] = quota
        return True

    def get_namespace_quota(self, namespace: str) -> Optional[NamespaceQuota]:
        return self._quotas.get(namespace)

    def list_jobs(self, namespace: Optional[str] = None, status: Optional[JobStatus] = None) -> List[Dict]:
        jobs = list(self._jobs.values())
        if namespace:
            jobs = [j for j in jobs if j["spec"].namespace == namespace]
        if status:
            jobs = [j for j in jobs if j["status"] == status]
        return jobs

    def get_resource_utilisation(self, namespace: str) -> Dict:
        running_jobs = self.list_jobs(namespace=namespace, status=JobStatus.RUNNING)
        total_cpu = sum(int(RESOURCE_PROFILES[j["spec"].resource_tier]["cpu"]) for j in running_jobs)
        total_gpu = sum(RESOURCE_PROFILES[j["spec"].resource_tier]["gpu"] for j in running_jobs)
        return {
            "namespace": namespace,
            "running_jobs": len(running_jobs),
            "total_cpu_cores": total_cpu,
            "total_gpu_units": total_gpu,
        }

    def cleanup_completed_jobs(self, namespace: str) -> int:
        to_remove = [
            jid for jid, j in self._jobs.items()
            if j["spec"].namespace == namespace
            and j["status"] in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED)
        ]
        for jid in to_remove:
            del self._jobs[jid]
        return len(to_remove)


class ArtifactManager:
    """Manages ML model artifacts in GCS for Isomorphic Labs pipelines."""

    def __init__(self, bucket: str, project: str):
        self.bucket = bucket
        self.project = project
        self._artifacts: Dict[str, Dict] = {}

    def store_artifact(self, experiment_id: str, artifact_type: str,
                       local_path: str, metadata: Optional[Dict] = None) -> str:
        if not experiment_id:
            raise ValueError("experiment_id cannot be empty")
        if not artifact_type:
            raise ValueError("artifact_type cannot be empty")
        if not local_path:
            raise ValueError("local_path cannot be empty")
        gcs_path = f"gs://{self.bucket}/{experiment_id}/{artifact_type}/{local_path.split('/')[-1]}"
        artifact_id = f"{experiment_id}_{artifact_type}"
        self._artifacts[artifact_id] = {
            "experiment_id": experiment_id,
            "artifact_type": artifact_type,
            "local_path": local_path,
            "gcs_path": gcs_path,
            "metadata": metadata or {},
        }
        return gcs_path

    def get_artifact(self, experiment_id: str, artifact_type: str) -> Optional[Dict]:
        return self._artifacts.get(f"{experiment_id}_{artifact_type}")

    def list_artifacts(self, experiment_id: str) -> List[Dict]:
        return [a for a in self._artifacts.values() if a["experiment_id"] == experiment_id]

    def delete_artifact(self, experiment_id: str, artifact_type: str) -> bool:
        key = f"{experiment_id}_{artifact_type}"
        if key not in self._artifacts:
            raise KeyError(f"Artifact {key} not found")
        del self._artifacts[key]
        return True

    def get_gcs_uri(self, experiment_id: str, artifact_type: str) -> str:
        artifact = self.get_artifact(experiment_id, artifact_type)
        if not artifact:
            raise KeyError(f"No artifact found for {experiment_id}/{artifact_type}")
        return artifact["gcs_path"]
