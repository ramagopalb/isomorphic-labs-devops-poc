# Isomorphic Labs DevOps POC

**Senior DevOps Engineer — Cloud Platform Engineer**
**Candidate:** Ram Gopal Reddy Basireddy
**GitHub:** https://github.com/ramagopalb/isomorphic-labs-devops-poc

---

## Overview

This POC demonstrates production-grade DevOps engineering capabilities tailored for Isomorphic Labs' AI drug discovery platform — covering GCP Kubernetes infrastructure automation, ML training pipeline orchestration, experiment tracking infrastructure, and full-stack observability for ML workloads.

---

## Modules

| Module | Description |
|--------|-------------|
| `gcp_infra/` | GCP infrastructure automation: GKE cluster management, Terraform IaC helpers, VPC/IAM tooling |
| `ml_pipeline/` | ML training pipeline orchestration: Kubernetes Jobs, resource quota management, artifact storage |
| `experiment_tracking/` | Experiment tracking infrastructure: run registry, metric store, artifact manager |
| `observability/` | Observability for ML workloads: Prometheus metrics, Grafana dashboards, SLO alerting |
| `devops_platform/` | CI/CD platform tooling: GitHub Actions helpers, security scanning, deployment automation |

---

## Tech Stack

- **Cloud:** GCP (GKE, GCS, Cloud SQL, BigQuery)
- **Orchestration:** Kubernetes, Helm, Kapitan, ArgoCD
- **IaC:** Terraform, OpenTofu
- **CI/CD:** GitHub Actions, security gates (Trivy, Checkov)
- **Observability:** Prometheus, Grafana, Splunk, OpenTelemetry
- **Languages:** Python 3.10+, Bash

---

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v --tb=short
```

---

## Test Coverage

- `tests/test_gcp_infra.py` — GKE cluster manager, Terraform helpers, VPC tooling (20+ tests)
- `tests/test_ml_pipeline.py` — Pipeline orchestrator, Kubernetes Jobs, resource quotas (20+ tests)
- `tests/test_experiment_tracking.py` — Experiment registry, metric store, artifact manager (20+ tests)
- `tests/test_observability.py` — Prometheus metrics, SLO alerting, dashboard config (20+ tests)
