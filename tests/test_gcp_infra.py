"""
Tests for GCP infrastructure automation: GKE cluster manager and Terraform helpers.
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gcp_infra.cluster_manager import (
    GKEClusterManager, GKEClusterConfig, NodePool, TerraformHelper,
    ClusterState, MachineType
)


# ─── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def manager():
    return GKEClusterManager(project="isomorphic-labs-dev", region="europe-west2")

@pytest.fixture
def cpu_node_pool():
    return NodePool(
        name="cpu-general",
        machine_type=MachineType.N1_STANDARD_8,
        min_nodes=1,
        max_nodes=10,
        use_spot=False,
    )

@pytest.fixture
def gpu_node_pool():
    return NodePool(
        name="gpu-training",
        machine_type=MachineType.A100_GPU,
        min_nodes=0,
        max_nodes=4,
        use_spot=True,
        gpu_count=1,
        labels={"workload": "ml-training"},
        taints=["nvidia.com/gpu=present:NoSchedule"],
    )

@pytest.fixture
def cluster_config(cpu_node_pool, gpu_node_pool):
    return GKEClusterConfig(
        name="ml-research-cluster",
        project="isomorphic-labs-dev",
        region="europe-west2",
        kubernetes_version="1.28",
        node_pools=[cpu_node_pool, gpu_node_pool],
        private_cluster=True,
        workload_identity=True,
    )

@pytest.fixture
def terraform():
    return TerraformHelper(workspace="dev")


# ─── NodePool Tests ───────────────────────────────────────────────────────────

class TestNodePool:
    def test_node_pool_validates_min_nodes(self):
        pool = NodePool("test", MachineType.N1_STANDARD_4, min_nodes=-1, max_nodes=5)
        with pytest.raises(ValueError, match="min_nodes"):
            pool.validate()

    def test_node_pool_validates_max_less_than_min(self):
        pool = NodePool("test", MachineType.N1_STANDARD_4, min_nodes=5, max_nodes=3)
        with pytest.raises(ValueError, match="max_nodes"):
            pool.validate()

    def test_node_pool_valid_config(self, cpu_node_pool):
        assert cpu_node_pool.validate() is True

    def test_node_pool_to_terraform_vars(self, cpu_node_pool):
        vars_ = cpu_node_pool.to_terraform_vars()
        assert vars_["name"] == "cpu-general"
        assert vars_["machine_type"] == "n1-standard-8"
        assert vars_["min_node_count"] == 1
        assert vars_["max_node_count"] == 10
        assert vars_["spot"] is False

    def test_gpu_node_pool_terraform_vars(self, gpu_node_pool):
        vars_ = gpu_node_pool.to_terraform_vars()
        assert vars_["gpu_count"] == 1
        assert vars_["spot"] is True
        assert vars_["labels"] == {"workload": "ml-training"}

    def test_node_pool_gpu_count_negative_fails(self):
        pool = NodePool("test", MachineType.N1_STANDARD_8, 0, 5, gpu_count=-1)
        with pytest.raises(ValueError, match="gpu_count"):
            pool.validate()


# ─── GKEClusterConfig Tests ───────────────────────────────────────────────────

class TestGKEClusterConfig:
    def test_config_validates_empty_name(self):
        config = GKEClusterConfig(name="", project="proj", region="us-central1", kubernetes_version="1.28")
        with pytest.raises(ValueError, match="name"):
            config.validate()

    def test_config_validates_empty_project(self):
        config = GKEClusterConfig(name="c", project="", region="us-central1", kubernetes_version="1.28")
        with pytest.raises(ValueError, match="Project"):
            config.validate()

    def test_config_validates_empty_region(self):
        config = GKEClusterConfig(name="c", project="p", region="", kubernetes_version="1.28")
        with pytest.raises(ValueError, match="Region"):
            config.validate()

    def test_config_valid(self, cluster_config):
        assert cluster_config.validate() is True

    def test_get_ml_node_pools(self, cluster_config):
        ml_pools = cluster_config.get_ml_node_pools()
        assert len(ml_pools) == 1
        assert ml_pools[0].name == "gpu-training"

    def test_get_cpu_node_pools(self, cluster_config):
        cpu_pools = cluster_config.get_cpu_node_pools()
        assert len(cpu_pools) == 1
        assert cpu_pools[0].name == "cpu-general"


# ─── GKEClusterManager Tests ─────────────────────────────────────────────────

class TestGKEClusterManager:
    def test_provision_cluster_returns_endpoint(self, manager, cluster_config):
        result = manager.provision_cluster(cluster_config)
        assert "endpoint" in result
        assert result["endpoint"].startswith("https://gke.")

    def test_provisioned_cluster_is_running(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        state = manager.get_cluster_state("ml-research-cluster")
        assert state == ClusterState.RUNNING

    def test_unknown_cluster_state_is_error(self, manager):
        state = manager.get_cluster_state("nonexistent")
        assert state == ClusterState.ERROR

    def test_scale_node_pool(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        result = manager.scale_node_pool("ml-research-cluster", "cpu-general", 5)
        assert result is True

    def test_scale_nonexistent_cluster_raises(self, manager):
        with pytest.raises(KeyError):
            manager.scale_node_pool("ghost", "pool", 3)

    def test_scale_with_negative_nodes_raises(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        with pytest.raises(ValueError):
            manager.scale_node_pool("ml-research-cluster", "pool", -1)

    def test_add_gpu_node_pool(self, manager, cluster_config, gpu_node_pool):
        manager.provision_cluster(cluster_config)
        extra_gpu = NodePool("gpu-extra", MachineType.A100_GPU, 0, 2, gpu_count=1)
        result = manager.add_gpu_node_pool("ml-research-cluster", extra_gpu)
        assert result is True

    def test_add_non_gpu_pool_raises(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        cpu_pool = NodePool("cpu-only", MachineType.N1_STANDARD_8, 1, 5, gpu_count=0)
        with pytest.raises(ValueError, match="GPU"):
            manager.add_gpu_node_pool("ml-research-cluster", cpu_pool)

    def test_delete_cluster(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        result = manager.delete_cluster("ml-research-cluster")
        assert result is True
        assert manager.get_cluster_state("ml-research-cluster") == ClusterState.STOPPED

    def test_list_clusters(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        clusters = manager.list_clusters()
        assert "ml-research-cluster" in clusters

    def test_get_kubeconfig(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        kube = manager.get_kubeconfig("ml-research-cluster")
        assert kube["kind"] == "Config"
        assert kube["current-context"] == "ml-research-cluster"

    def test_workload_identity_mapping(self, manager, cluster_config):
        manager.provision_cluster(cluster_config)
        result = manager.enable_workload_identity("ml-research-cluster", "ml-training", "trainer-sa")
        assert "iam.gke.io/gcp-service-account" in result["annotation"]
        assert result["ksa"] == "trainer-sa"


# ─── TerraformHelper Tests ────────────────────────────────────────────────────

class TestTerraformHelper:
    def test_generate_gke_module_contains_cluster_name(self, terraform, cluster_config):
        hcl = terraform.generate_gke_module(cluster_config)
        assert "ml-research-cluster" in hcl
        assert "isomorphic-labs-dev" in hcl
        assert "europe-west2" in hcl

    def test_plan_returns_resource_count(self, terraform, cluster_config):
        plan = terraform.plan(cluster_config)
        assert plan["add"] >= 1
        assert "ml-research-cluster" in plan["resources"]

    def test_detect_drift_no_drift(self, terraform):
        expected = {"replicas": 3, "image": "nginx:1.21"}
        actual = {"replicas": 3, "image": "nginx:1.21"}
        drifts = terraform.detect_drift("deployment/app", expected, actual)
        assert len(drifts) == 0

    def test_detect_drift_with_change(self, terraform):
        expected = {"replicas": 3}
        actual = {"replicas": 5}
        drifts = terraform.detect_drift("deployment/app", expected, actual)
        assert len(drifts) == 1
        assert "replicas" in drifts[0]

    def test_switch_workspace(self, terraform):
        result = terraform.switch_workspace("production")
        assert result is True
        assert terraform.get_workspace() == "production"

    def test_switch_empty_workspace_raises(self, terraform):
        with pytest.raises(ValueError):
            terraform.switch_workspace("")
