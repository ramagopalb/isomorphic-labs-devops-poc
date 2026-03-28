"""
DevOps Platform CI/CD Helpers — GitHub Actions workflow generation, security
scanning integration, and deployment automation for Isomorphic Labs.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum


class SecurityScanTool(Enum):
    TRIVY = "trivy"
    CHECKOV = "checkov"
    BANDIT = "bandit"
    OPA = "opa"


class DeployStrategy(Enum):
    ROLLING = "RollingUpdate"
    BLUE_GREEN = "blue-green"
    CANARY = "canary"


@dataclass
class SecurityScanResult:
    tool: SecurityScanTool
    target: str
    passed: bool
    critical_count: int = 0
    high_count: int = 0
    medium_count: int = 0
    findings: List[Dict] = field(default_factory=list)

    def has_blocking_issues(self, block_on_critical: bool = True, block_on_high: bool = False) -> bool:
        if block_on_critical and self.critical_count > 0:
            return True
        if block_on_high and self.high_count > 0:
            return True
        return False

    def summary(self) -> str:
        return (f"{self.tool.value} scan of {self.target}: "
                f"{'PASS' if self.passed else 'FAIL'} | "
                f"Critical={self.critical_count} High={self.high_count} Medium={self.medium_count}")


@dataclass
class DeploymentSpec:
    app_name: str
    image: str
    tag: str
    namespace: str
    replicas: int
    strategy: DeployStrategy = DeployStrategy.ROLLING
    canary_weight: int = 20   # percentage for canary
    health_check_path: str = "/healthz"
    env_vars: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> bool:
        if not self.app_name:
            raise ValueError("app_name cannot be empty")
        if not self.image:
            raise ValueError("image cannot be empty")
        if not self.tag:
            raise ValueError("tag cannot be empty")
        if self.replicas < 1:
            raise ValueError(f"replicas must be >= 1, got {self.replicas}")
        if self.strategy == DeployStrategy.CANARY and not (0 < self.canary_weight < 100):
            raise ValueError(f"canary_weight must be in (0, 100), got {self.canary_weight}")
        return True

    def image_ref(self) -> str:
        return f"{self.image}:{self.tag}"

    def to_k8s_deployment(self) -> Dict:
        self.validate()
        return {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": self.app_name, "namespace": self.namespace},
            "spec": {
                "replicas": self.replicas,
                "strategy": {"type": self.strategy.value},
                "template": {
                    "spec": {
                        "containers": [{
                            "name": self.app_name,
                            "image": self.image_ref(),
                            "env": [{"name": k, "value": v} for k, v in self.env_vars.items()],
                            "livenessProbe": {"httpGet": {"path": self.health_check_path, "port": 8080}},
                        }]
                    }
                },
            },
        }


class GitHubActionsBuilder:
    """Generates GitHub Actions workflow YAML configs for ML infrastructure CI/CD."""

    def __init__(self, repo_name: str):
        self.repo_name = repo_name
        self._jobs: Dict[str, Dict] = {}

    def add_terraform_plan_job(self, environment: str, working_dir: str = ".") -> str:
        job_name = f"terraform-plan-{environment}"
        self._jobs[job_name] = {
            "name": f"Terraform Plan ({environment})",
            "runs-on": "ubuntu-latest",
            "steps": [
                {"uses": "actions/checkout@v4"},
                {"uses": "hashicorp/setup-terraform@v3"},
                {"name": "Terraform Init", "run": f"cd {working_dir} && terraform init"},
                {"name": "Terraform Plan", "run": f"cd {working_dir} && terraform plan -out=tfplan"},
            ],
        }
        return job_name

    def add_security_scan_job(self, tools: List[SecurityScanTool], image: str = "") -> str:
        job_name = "security-scan"
        steps = [{"uses": "actions/checkout@v4"}]
        for tool in tools:
            if tool == SecurityScanTool.TRIVY:
                steps.append({
                    "name": "Trivy Scan",
                    "uses": "aquasecurity/trivy-action@master",
                    "with": {"image-ref": image or "${{ env.IMAGE }}", "exit-code": "1", "severity": "CRITICAL,HIGH"},
                })
            elif tool == SecurityScanTool.CHECKOV:
                steps.append({
                    "name": "Checkov IaC Scan",
                    "uses": "bridgecrewio/checkov-action@master",
                    "with": {"directory": ".", "framework": "terraform"},
                })
        self._jobs[job_name] = {
            "name": "Security Scanning",
            "runs-on": "ubuntu-latest",
            "steps": steps,
        }
        return job_name

    def add_deploy_job(self, spec: DeploymentSpec, needs: List[str] = None) -> str:
        spec.validate()
        job_name = f"deploy-{spec.app_name}-{spec.namespace}"
        self._jobs[job_name] = {
            "name": f"Deploy {spec.app_name} to {spec.namespace}",
            "runs-on": "ubuntu-latest",
            "needs": needs or [],
            "steps": [
                {"uses": "actions/checkout@v4"},
                {"name": "Authenticate to GKE", "uses": "google-github-actions/auth@v2"},
                {"name": "Deploy to GKE", "run": f"kubectl set image deployment/{spec.app_name} {spec.app_name}={spec.image_ref()} -n {spec.namespace}"},
            ],
        }
        return job_name

    def build_workflow(self, name: str, triggers: List[str] = None) -> Dict:
        return {
            "name": name,
            "on": {t: {} for t in (triggers or ["push"])},
            "jobs": self._jobs,
        }

    def get_job_count(self) -> int:
        return len(self._jobs)

    def get_job_names(self) -> List[str]:
        return list(self._jobs.keys())


class SecurityGate:
    """Security gate that enforces scan results before allowing deployments."""

    def __init__(self, block_on_critical: bool = True, block_on_high: bool = False):
        self.block_on_critical = block_on_critical
        self.block_on_high = block_on_high
        self._scan_results: List[SecurityScanResult] = []

    def add_scan_result(self, result: SecurityScanResult) -> None:
        self._scan_results.append(result)

    def evaluate(self) -> Tuple[bool, List[str]]:
        blocking = []
        for result in self._scan_results:
            if result.has_blocking_issues(self.block_on_critical, self.block_on_high):
                blocking.append(result.summary())
        return (len(blocking) == 0, blocking)

    def passed(self) -> bool:
        ok, _ = self.evaluate()
        return ok

    def get_results(self) -> List[SecurityScanResult]:
        return self._scan_results

    def reset(self) -> None:
        self._scan_results = []

    def total_critical(self) -> int:
        return sum(r.critical_count for r in self._scan_results)

    def total_high(self) -> int:
        return sum(r.high_count for r in self._scan_results)


# Re-export Tuple for type hints in test files
from typing import Tuple
