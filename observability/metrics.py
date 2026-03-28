"""
Observability for ML Workloads — Prometheus metrics collector, SLO alerting,
Grafana dashboard configuration, and Splunk log aggregator for Isomorphic Labs.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import time


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    PAGE = "page"


class SLOStatus(Enum):
    HEALTHY = "healthy"
    AT_RISK = "at_risk"
    BREACHED = "breached"


@dataclass
class PrometheusMetric:
    name: str
    metric_type: str   # counter, gauge, histogram, summary
    help_text: str
    labels: List[str] = field(default_factory=list)
    value: float = 0.0
    label_values: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> bool:
        valid_types = {"counter", "gauge", "histogram", "summary"}
        if self.metric_type not in valid_types:
            raise ValueError(f"metric_type must be one of {valid_types}, got {self.metric_type}")
        if not self.name:
            raise ValueError("Metric name cannot be empty")
        return True

    def to_prometheus_format(self) -> str:
        self.validate()
        label_str = ""
        if self.label_values:
            pairs = ",".join(f'{k}="{v}"' for k, v in self.label_values.items())
            label_str = f"{{{pairs}}}"
        return f"# HELP {self.name} {self.help_text}\n# TYPE {self.name} {self.metric_type}\n{self.name}{label_str} {self.value}"


@dataclass
class SLODefinition:
    name: str
    description: str
    target_percentage: float   # e.g. 99.9
    window_hours: int          # e.g. 720 for 30 days
    metric_query: str
    alert_threshold_percentage: float  # trigger alert when burn rate exceeds

    def validate(self) -> bool:
        if not (0 < self.target_percentage <= 100):
            raise ValueError(f"target_percentage must be in (0, 100], got {self.target_percentage}")
        if self.window_hours <= 0:
            raise ValueError(f"window_hours must be > 0, got {self.window_hours}")
        if not (0 < self.alert_threshold_percentage <= 100):
            raise ValueError(f"alert_threshold_percentage must be in (0, 100], got {self.alert_threshold_percentage}")
        return True

    def error_budget_minutes(self) -> float:
        total_minutes = self.window_hours * 60
        return total_minutes * (1 - self.target_percentage / 100)

    def burn_rate_threshold(self) -> float:
        return self.alert_threshold_percentage / (100 - self.target_percentage)


@dataclass
class Alert:
    name: str
    severity: AlertSeverity
    message: str
    metric_name: str
    current_value: float
    threshold: float
    triggered_at: float = field(default_factory=time.time)
    resolved: bool = False

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "severity": self.severity.value,
            "message": self.message,
            "metric": self.metric_name,
            "current_value": self.current_value,
            "threshold": self.threshold,
            "triggered_at": self.triggered_at,
            "resolved": self.resolved,
        }


class PrometheusCollector:
    """Collects and manages Prometheus metrics for ML workloads."""

    def __init__(self, namespace: str = "isomorphic"):
        self.namespace = namespace
        self._metrics: Dict[str, PrometheusMetric] = {}
        self._time_series: Dict[str, List[Tuple[float, float]]] = {}

    def register_metric(self, metric: PrometheusMetric) -> bool:
        metric.validate()
        full_name = f"{self.namespace}_{metric.name}"
        self._metrics[full_name] = metric
        self._time_series[full_name] = []
        return True

    def record(self, metric_name: str, value: float,
               label_values: Optional[Dict[str, str]] = None) -> None:
        full_name = f"{self.namespace}_{metric_name}"
        if full_name not in self._metrics:
            raise KeyError(f"Metric {full_name} not registered")
        metric = self._metrics[full_name]
        if metric.metric_type == "counter" and value < 0:
            raise ValueError("Counter metrics cannot decrease")
        metric.value = value
        if label_values:
            metric.label_values = label_values
        self._time_series[full_name].append((time.time(), value))

    def get_metric(self, metric_name: str) -> Optional[PrometheusMetric]:
        return self._metrics.get(f"{self.namespace}_{metric_name}")

    def get_time_series(self, metric_name: str) -> List[Tuple[float, float]]:
        full_name = f"{self.namespace}_{metric_name}"
        return self._time_series.get(full_name, [])

    def list_metrics(self) -> List[str]:
        return list(self._metrics.keys())

    def export_all(self) -> str:
        lines = []
        for metric in self._metrics.values():
            lines.append(metric.to_prometheus_format())
        return "\n\n".join(lines)

    def increment_counter(self, metric_name: str, amount: float = 1.0) -> None:
        full_name = f"{self.namespace}_{metric_name}"
        if full_name not in self._metrics:
            raise KeyError(f"Metric {full_name} not registered")
        metric = self._metrics[full_name]
        if metric.metric_type != "counter":
            raise TypeError(f"Metric {full_name} is not a counter")
        metric.value += amount
        self._time_series[full_name].append((time.time(), metric.value))


class SLOAlertManager:
    """Manages SLO definitions and burn-rate alerting for ML infrastructure."""

    def __init__(self, collector: PrometheusCollector):
        self.collector = collector
        self._slos: Dict[str, SLODefinition] = {}
        self._active_alerts: List[Alert] = []
        self._alert_history: List[Alert] = []

    def register_slo(self, slo: SLODefinition) -> bool:
        slo.validate()
        self._slos[slo.name] = slo
        return True

    def get_slo(self, slo_name: str) -> Optional[SLODefinition]:
        return self._slos.get(slo_name)

    def evaluate_slo(self, slo_name: str, current_error_rate: float) -> SLOStatus:
        if slo_name not in self._slos:
            raise KeyError(f"SLO {slo_name} not registered")
        slo = self._slos[slo_name]
        slo.validate()
        error_budget = slo.error_budget_minutes()
        # Simplified: current_error_rate as percentage of budget consumed
        if current_error_rate >= slo.target_percentage:
            return SLOStatus.BREACHED
        elif current_error_rate >= slo.alert_threshold_percentage:
            return SLOStatus.AT_RISK
        return SLOStatus.HEALTHY

    def fire_alert(self, name: str, severity: AlertSeverity, message: str,
                   metric_name: str, current_value: float, threshold: float) -> Alert:
        alert = Alert(
            name=name,
            severity=severity,
            message=message,
            metric_name=metric_name,
            current_value=current_value,
            threshold=threshold,
        )
        self._active_alerts.append(alert)
        self._alert_history.append(alert)
        return alert

    def resolve_alert(self, alert_name: str) -> bool:
        for alert in self._active_alerts:
            if alert.name == alert_name and not alert.resolved:
                alert.resolved = True
                self._active_alerts = [a for a in self._active_alerts if a.name != alert_name or not a.resolved]
                return True
        return False

    def get_active_alerts(self, severity: Optional[AlertSeverity] = None) -> List[Alert]:
        alerts = [a for a in self._active_alerts if not a.resolved]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        return alerts

    def get_alert_count(self) -> int:
        return len([a for a in self._active_alerts if not a.resolved])

    def list_slos(self) -> List[str]:
        return list(self._slos.keys())


class GrafanaDashboardBuilder:
    """Builds Grafana dashboard JSON configurations for ML workload observability."""

    def __init__(self, namespace: str = "isomorphic"):
        self.namespace = namespace
        self._panels: List[Dict] = []
        self._panel_id = 1

    def add_time_series_panel(self, title: str, metric_query: str,
                               unit: str = "short", thresholds: Optional[List[float]] = None) -> int:
        panel_id = self._panel_id
        panel = {
            "id": panel_id,
            "type": "timeseries",
            "title": title,
            "targets": [{"expr": metric_query, "legendFormat": "{{instance}}"}],
            "fieldConfig": {
                "defaults": {
                    "unit": unit,
                    "thresholds": {
                        "steps": [{"color": "green", "value": None}]
                        + ([{"color": "red", "value": t} for t in (thresholds or [])])
                    },
                }
            },
        }
        self._panels.append(panel)
        self._panel_id += 1
        return panel_id

    def add_stat_panel(self, title: str, metric_query: str, unit: str = "short") -> int:
        panel_id = self._panel_id
        panel = {
            "id": panel_id,
            "type": "stat",
            "title": title,
            "targets": [{"expr": metric_query}],
            "fieldConfig": {"defaults": {"unit": unit}},
        }
        self._panels.append(panel)
        self._panel_id += 1
        return panel_id

    def add_gauge_panel(self, title: str, metric_query: str,
                         min_val: float = 0, max_val: float = 100) -> int:
        panel_id = self._panel_id
        panel = {
            "id": panel_id,
            "type": "gauge",
            "title": title,
            "targets": [{"expr": metric_query}],
            "fieldConfig": {"defaults": {"min": min_val, "max": max_val}},
        }
        self._panels.append(panel)
        self._panel_id += 1
        return panel_id

    def build_dashboard(self, title: str, refresh: str = "30s") -> Dict:
        return {
            "dashboard": {
                "title": title,
                "uid": title.lower().replace(" ", "-"),
                "refresh": refresh,
                "panels": self._panels,
                "time": {"from": "now-1h", "to": "now"},
                "schemaVersion": 38,
            },
            "overwrite": True,
        }

    def get_panel_count(self) -> int:
        return len(self._panels)

    def reset(self) -> None:
        self._panels = []
        self._panel_id = 1
