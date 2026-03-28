"""
GCP GKE Cluster Manager — provisions, configures, and manages GKE clusters
for ML research workloads at Isomorphic Labs.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum


class ClusterState(Enum):
    PROVISIONING = "PROVISIONING"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


class MachineType(Enum):
    N1_STANDARD_4 = "n1-standard-4"
    N1_STANDARD_8 = "n1-standard-8"
    N1_STANDARD_16 = "n1-standard-16"
    A100_GPU = "a2-highgpu-1g"
    T4_GPU = "n1-standard-8-t4"


@dataclass
class NodePool:
    name: str
    machine_type: MachineType
    min_nodes: int
    max_nodes: int
    use_spot: bool = False
    gpu_count: int = 0
    labels: Dict[str, str] = field(default_factory=dict)
    taints: List[str] = field(default_factory=list)

    def validate(self) -> bool:
        if self.min_nodes < 0:
            raise ValueError(f"min_nodes must be >= 0, got {self.min_nodes}")
        if self.max_nodes < self.min_nodes:
            raise ValueError(f"max_nodes ({self.max_nodes}) must be >= min_nodes ({self.min_nodes})")
        if self.gpu_count < 0:
            raise ValueError(f"gpu_count must be >= 0, got {self.gpu_count}")
        return True

    def to_terraform_vars(self) -> Dict:
        return {
            "name": self.name,
            "machine_type": self.machine_type.value,
            "min_node_count": self.min_nodes,
            "max_node_count": self.max_nodes,
            "spot": self.use_spot,
            "gpu_count": self.gpu_count,
            "labels": self.labels,
            "taints": self.taints,
        }


@dataclass
class GKEClusterConfig:
    name: str
    project: str
    region: str
    kubernetes_version: str
    node_pools: List[NodePool] = field(default_factory=list)
    private_cluster: bool = True
    workload_identity: bool = True
    network: str = "default"
    subnetwork: str = "default"

    def validate(self) -> bool:
        if not self.name:
            raise ValueError("Cluster name cannot be empty")
        if not self.project:
            raise ValueError("Project cannot be empty")
        if not self.region:
            raise ValueError("Region cannot be empty")
        if not self.kubernetes_version:
            raise ValueError("Kubernetes version cannot be empty")
        for pool in self.node_pools:
            pool.validate()
        return True

    def get_ml_node_pools(self) -> List[NodePool]:
        return [p for p in self.node_pools if p.gpu_count > 0]

    def get_cpu_node_pools(self) -> List[NodePool]:
        return [p for p in self.node_pools if p.gpu_count == 0]


class GKEClusterManager:
    """Manages GKE cluster lifecycle for ML research infrastructure."""

    def __init__(self, project: str, region: str):
        self.project = project
        self.region = region
        self._clusters: Dict[str, Dict] = {}
        self._state_store: Dict[str, ClusterState] = {}

    def provision_cluster(self, config: GKEClusterConfig) -> Dict:
        config.validate()
        cluster_id = f"{config.project}/{config.name}"
        self._clusters[cluster_id] = {
            "config": config,
            "endpoint": f"https://gke.{config.region}.{config.project}.internal",
            "node_pools": [p.to_terraform_vars() for p in config.node_pools],
            "ca_cert": "MOCK_CA_CERT_BASE64",
        }
        self._state_store[cluster_id] = ClusterState.RUNNING
        return self._clusters[cluster_id]

    def get_cluster_state(self, cluster_name: str) -> ClusterState:
        cluster_id = f"{self.project}/{cluster_name}"
        return self._state_store.get(cluster_id, ClusterState.ERROR)

    def scale_node_pool(self, cluster_name: str, pool_name: str, target_nodes: int) -> bool:
        cluster_id = f"{self.project}/{cluster_name}"
        if cluster_id not in self._clusters:
            raise KeyError(f"Cluster {cluster_name} not found")
        state = self._state_store.get(cluster_id)
        if state != ClusterState.RUNNING:
            raise RuntimeError(f"Cannot scale cluster in state {state}")
        if target_nodes < 0:
            raise ValueError(f"target_nodes must be >= 0, got {target_nodes}")
        return True

    def add_gpu_node_pool(self, cluster_name: str, pool: NodePool) -> bool:
        if pool.gpu_count <= 0:
            raise ValueError("GPU node pool must have gpu_count > 0")
        pool.validate()
        cluster_id = f"{self.project}/{cluster_name}"
        if cluster_id not in self._clusters:
            raise KeyError(f"Cluster {cluster_name} not found")
        self._clusters[cluster_id]["node_pools"].append(pool.to_terraform_vars())
        return True

    def delete_cluster(self, cluster_name: str) -> bool:
        cluster_id = f"{self.project}/{cluster_name}"
        if cluster_id not in self._clusters:
            raise KeyError(f"Cluster {cluster_name} not found")
        del self._clusters[cluster_id]
        self._state_store[cluster_id] = ClusterState.STOPPED
        return True

    def list_clusters(self) -> List[str]:
        return [cid.split("/")[1] for cid in self._clusters.keys()]

    def get_kubeconfig(self, cluster_name: str) -> Dict:
        cluster_id = f"{self.project}/{cluster_name}"
        if cluster_id not in self._clusters:
            raise KeyError(f"Cluster {cluster_name} not found")
        cluster = self._clusters[cluster_id]
        return {
            "apiVersion": "v1",
            "kind": "Config",
            "clusters": [{"name": cluster_name, "cluster": {"server": cluster["endpoint"]}}],
            "current-context": cluster_name,
        }

    def enable_workload_identity(self, cluster_name: str, namespace: str, service_account: str) -> Dict:
        return {
            "cluster": cluster_name,
            "namespace": namespace,
            "ksa": service_account,
            "gsa": f"{service_account}@{self.project}.iam.gserviceaccount.com",
            "annotation": f"iam.gke.io/gcp-service-account={service_account}@{self.project}.iam.gserviceaccount.com",
        }


class TerraformHelper:
    """Terraform IaC helper for GCP infrastructure provisioning."""

    def __init__(self, workspace: str = "default"):
        self.workspace = workspace
        self._state: Dict = {}
        self._plan_cache: Dict = {}

    def generate_gke_module(self, config: GKEClusterConfig) -> str:
        config.validate()
        node_pools_hcl = ""
        for pool in config.node_pools:
            node_pools_hcl += f"""
  node_pool {{
    name         = "{pool.name}"
    machine_type = "{pool.machine_type.value}"
    min_nodes    = {pool.min_nodes}
    max_nodes    = {pool.max_nodes}
    spot         = {str(pool.use_spot).lower()}
  }}"""

        return f"""module "gke_cluster" {{
  source             = "./modules/gke"
  project_id         = "{config.project}"
  region             = "{config.region}"
  cluster_name       = "{config.name}"
  kubernetes_version = "{config.kubernetes_version}"
  private_cluster    = {str(config.private_cluster).lower()}
  workload_identity  = {str(config.workload_identity).lower()}
  network            = "{config.network}"
  subnetwork         = "{config.subnetwork}"
{node_pools_hcl}
}}"""

    def plan(self, config: GKEClusterConfig) -> Dict:
        config.validate()
        plan_id = f"plan-{config.name}-{config.project}"
        self._plan_cache[plan_id] = {
            "add": len(config.node_pools) + 1,
            "change": 0,
            "destroy": 0,
            "resources": [config.name] + [p.name for p in config.node_pools],
        }
        return self._plan_cache[plan_id]

    def apply(self, plan_id: str) -> bool:
        if plan_id not in self._plan_cache:
            raise KeyError(f"Plan {plan_id} not found — run plan first")
        self._state[plan_id] = "applied"
        return True

    def detect_drift(self, resource_name: str, expected: Dict, actual: Dict) -> List[str]:
        drifts = []
        for key, expected_val in expected.items():
            actual_val = actual.get(key)
            if actual_val != expected_val:
                drifts.append(f"{resource_name}.{key}: expected={expected_val}, actual={actual_val}")
        return drifts

    def get_workspace(self) -> str:
        return self.workspace

    def switch_workspace(self, workspace: str) -> bool:
        if not workspace:
            raise ValueError("Workspace name cannot be empty")
        self.workspace = workspace
        return True
