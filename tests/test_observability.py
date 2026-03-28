"""
Tests for observability infrastructure: Prometheus metrics, SLO alerting,
and Grafana dashboard builder for ML workloads.
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from observability.metrics import (
    PrometheusCollector, PrometheusMetric, SLOAlertManager,
    SLODefinition, GrafanaDashboardBuilder, Alert,
    AlertSeverity, SLOStatus
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def collector():
    return PrometheusCollector(namespace="isomorphic")

@pytest.fixture
def gauge_metric():
    return PrometheusMetric(
        name="ml_training_loss",
        metric_type="gauge",
        help_text="Current training loss for ML workloads",
        labels=["experiment", "run_id"],
    )

@pytest.fixture
def counter_metric():
    return PrometheusMetric(
        name="model_inferences_total",
        metric_type="counter",
        help_text="Total number of model inferences served",
        labels=["model", "version"],
    )

@pytest.fixture
def histogram_metric():
    return PrometheusMetric(
        name="inference_latency_seconds",
        metric_type="histogram",
        help_text="Inference request latency in seconds",
        labels=["endpoint"],
    )

@pytest.fixture
def slo_definition():
    return SLODefinition(
        name="ml-inference-availability",
        description="ML inference service availability SLO",
        target_percentage=99.9,
        window_hours=720,
        metric_query='sum(rate(ml_errors_total[5m]))/sum(rate(ml_requests_total[5m]))',
        alert_threshold_percentage=99.5,
    )

@pytest.fixture
def alert_manager(collector, slo_definition):
    mgr = SLOAlertManager(collector)
    mgr.register_slo(slo_definition)
    return mgr

@pytest.fixture
def dashboard_builder():
    return GrafanaDashboardBuilder(namespace="isomorphic")


# ─── PrometheusMetric Tests ───────────────────────────────────────────────────

class TestPrometheusMetric:
    def test_invalid_type_raises(self):
        metric = PrometheusMetric("m", "unknown_type", "help")
        with pytest.raises(ValueError, match="metric_type"):
            metric.validate()

    def test_empty_name_raises(self):
        metric = PrometheusMetric("", "gauge", "help")
        with pytest.raises(ValueError, match="name"):
            metric.validate()

    def test_valid_gauge(self, gauge_metric):
        assert gauge_metric.validate() is True

    def test_valid_counter(self, counter_metric):
        assert counter_metric.validate() is True

    def test_prometheus_format_contains_type(self, gauge_metric):
        output = gauge_metric.to_prometheus_format()
        assert "# TYPE ml_training_loss gauge" in output

    def test_prometheus_format_contains_help(self, gauge_metric):
        output = gauge_metric.to_prometheus_format()
        assert "# HELP" in output
        assert "training loss" in output

    def test_prometheus_format_with_labels(self):
        metric = PrometheusMetric(
            name="test_metric", metric_type="gauge", help_text="test",
            value=42.5, label_values={"env": "prod", "region": "eu"}
        )
        output = metric.to_prometheus_format()
        assert 'env="prod"' in output
        assert "42.5" in output


# ─── PrometheusCollector Tests ────────────────────────────────────────────────

class TestPrometheusCollector:
    def test_register_metric(self, collector, gauge_metric):
        result = collector.register_metric(gauge_metric)
        assert result is True

    def test_register_adds_to_list(self, collector, gauge_metric, counter_metric):
        collector.register_metric(gauge_metric)
        collector.register_metric(counter_metric)
        metrics = collector.list_metrics()
        assert "isomorphic_ml_training_loss" in metrics
        assert "isomorphic_model_inferences_total" in metrics

    def test_record_gauge_value(self, collector, gauge_metric):
        collector.register_metric(gauge_metric)
        collector.record("ml_training_loss", 0.42)
        metric = collector.get_metric("ml_training_loss")
        assert metric.value == 0.42

    def test_record_unregistered_metric_raises(self, collector):
        with pytest.raises(KeyError):
            collector.record("unknown_metric", 1.0)

    def test_record_negative_counter_raises(self, collector, counter_metric):
        collector.register_metric(counter_metric)
        with pytest.raises(ValueError, match="Counter"):
            collector.record("model_inferences_total", -1.0)

    def test_increment_counter(self, collector, counter_metric):
        collector.register_metric(counter_metric)
        collector.record("model_inferences_total", 10.0)
        collector.increment_counter("model_inferences_total", 5.0)
        metric = collector.get_metric("model_inferences_total")
        assert metric.value == 15.0

    def test_increment_non_counter_raises(self, collector, gauge_metric):
        collector.register_metric(gauge_metric)
        with pytest.raises(TypeError):
            collector.increment_counter("ml_training_loss")

    def test_get_time_series(self, collector, gauge_metric):
        collector.register_metric(gauge_metric)
        collector.record("ml_training_loss", 1.0)
        collector.record("ml_training_loss", 0.8)
        ts = collector.get_time_series("ml_training_loss")
        assert len(ts) == 2
        assert ts[0][1] == 1.0
        assert ts[1][1] == 0.8

    def test_export_all_includes_all_metrics(self, collector, gauge_metric, counter_metric):
        collector.register_metric(gauge_metric)
        collector.register_metric(counter_metric)
        output = collector.export_all()
        assert "ml_training_loss" in output
        assert "model_inferences_total" in output

    def test_record_with_label_values(self, collector, gauge_metric):
        collector.register_metric(gauge_metric)
        collector.record("ml_training_loss", 0.35, label_values={"experiment": "exp-001", "run_id": "run-abc"})
        metric = collector.get_metric("ml_training_loss")
        assert metric.label_values["experiment"] == "exp-001"


# ─── SLODefinition Tests ──────────────────────────────────────────────────────

class TestSLODefinition:
    def test_invalid_target_percentage(self):
        slo = SLODefinition("s", "d", target_percentage=0, window_hours=720,
                            metric_query="q", alert_threshold_percentage=99.5)
        with pytest.raises(ValueError, match="target_percentage"):
            slo.validate()

    def test_invalid_window_hours(self):
        slo = SLODefinition("s", "d", target_percentage=99.9, window_hours=0,
                            metric_query="q", alert_threshold_percentage=99.5)
        with pytest.raises(ValueError, match="window_hours"):
            slo.validate()

    def test_valid_slo(self, slo_definition):
        assert slo_definition.validate() is True

    def test_error_budget_minutes(self, slo_definition):
        budget = slo_definition.error_budget_minutes()
        # 720h * 60m * (1 - 0.999) = 43200 * 0.001 = 43.2
        assert abs(budget - 43.2) < 0.1

    def test_burn_rate_threshold(self, slo_definition):
        threshold = slo_definition.burn_rate_threshold()
        assert threshold > 0


# ─── SLOAlertManager Tests ────────────────────────────────────────────────────

class TestSLOAlertManager:
    def test_register_slo(self, alert_manager, slo_definition):
        result = alert_manager.register_slo(slo_definition)
        assert result is True

    def test_get_registered_slo(self, alert_manager):
        slo = alert_manager.get_slo("ml-inference-availability")
        assert slo is not None
        assert slo.target_percentage == 99.9

    def test_evaluate_slo_healthy(self, alert_manager):
        status = alert_manager.evaluate_slo("ml-inference-availability", 0.0)
        assert status == SLOStatus.HEALTHY

    def test_evaluate_slo_at_risk(self, alert_manager):
        status = alert_manager.evaluate_slo("ml-inference-availability", 99.6)
        assert status == SLOStatus.AT_RISK

    def test_evaluate_slo_breached(self, alert_manager):
        status = alert_manager.evaluate_slo("ml-inference-availability", 99.95)
        assert status == SLOStatus.BREACHED

    def test_evaluate_nonexistent_slo_raises(self, alert_manager):
        with pytest.raises(KeyError):
            alert_manager.evaluate_slo("nonexistent-slo", 0.5)

    def test_fire_alert(self, alert_manager):
        alert = alert_manager.fire_alert(
            name="high-error-rate",
            severity=AlertSeverity.CRITICAL,
            message="Error rate exceeded threshold",
            metric_name="error_rate",
            current_value=0.05,
            threshold=0.01,
        )
        assert alert.name == "high-error-rate"
        assert alert.severity == AlertSeverity.CRITICAL
        assert not alert.resolved

    def test_get_active_alerts(self, alert_manager):
        alert_manager.fire_alert("alert-1", AlertSeverity.WARNING, "warn", "m", 0.5, 0.3)
        alert_manager.fire_alert("alert-2", AlertSeverity.CRITICAL, "crit", "m", 0.9, 0.3)
        active = alert_manager.get_active_alerts()
        assert len(active) == 2

    def test_get_active_alerts_by_severity(self, alert_manager):
        alert_manager.fire_alert("a1", AlertSeverity.WARNING, "w", "m", 0.5, 0.3)
        alert_manager.fire_alert("a2", AlertSeverity.CRITICAL, "c", "m", 0.9, 0.3)
        critical = alert_manager.get_active_alerts(AlertSeverity.CRITICAL)
        assert len(critical) == 1
        assert critical[0].severity == AlertSeverity.CRITICAL

    def test_resolve_alert(self, alert_manager):
        alert_manager.fire_alert("alert-resolve", AlertSeverity.WARNING, "warn", "m", 0.5, 0.3)
        result = alert_manager.resolve_alert("alert-resolve")
        assert result is True
        active = alert_manager.get_active_alerts()
        assert not any(a.name == "alert-resolve" for a in active)

    def test_alert_count(self, alert_manager):
        alert_manager.fire_alert("a1", AlertSeverity.INFO, "info", "m", 0.1, 0.05)
        alert_manager.fire_alert("a2", AlertSeverity.WARNING, "warn", "m", 0.3, 0.05)
        assert alert_manager.get_alert_count() == 2

    def test_list_slos(self, alert_manager):
        slos = alert_manager.list_slos()
        assert "ml-inference-availability" in slos


# ─── GrafanaDashboardBuilder Tests ───────────────────────────────────────────

class TestGrafanaDashboardBuilder:
    def test_add_time_series_panel(self, dashboard_builder):
        panel_id = dashboard_builder.add_time_series_panel(
            "Training Loss", 'isomorphic_ml_training_loss{experiment="exp-001"}'
        )
        assert panel_id == 1
        assert dashboard_builder.get_panel_count() == 1

    def test_add_stat_panel(self, dashboard_builder):
        panel_id = dashboard_builder.add_stat_panel(
            "Active Training Jobs", "count(isomorphic_jobs_running)"
        )
        assert panel_id == 1

    def test_add_gauge_panel(self, dashboard_builder):
        panel_id = dashboard_builder.add_gauge_panel(
            "GPU Utilisation", "isomorphic_gpu_utilisation", min_val=0, max_val=100
        )
        assert panel_id == 1

    def test_panel_ids_increment(self, dashboard_builder):
        id1 = dashboard_builder.add_time_series_panel("Panel 1", "metric1")
        id2 = dashboard_builder.add_stat_panel("Panel 2", "metric2")
        id3 = dashboard_builder.add_gauge_panel("Panel 3", "metric3")
        assert id1 == 1 and id2 == 2 and id3 == 3

    def test_build_dashboard_structure(self, dashboard_builder):
        dashboard_builder.add_time_series_panel("Loss", "loss_metric")
        dashboard_builder.add_stat_panel("Runs", "runs_metric")
        dash = dashboard_builder.build_dashboard("ML Workload Overview")
        assert dash["dashboard"]["title"] == "ML Workload Overview"
        assert len(dash["dashboard"]["panels"]) == 2
        assert dash["overwrite"] is True

    def test_build_dashboard_with_refresh(self, dashboard_builder):
        dash = dashboard_builder.build_dashboard("Dashboard", refresh="1m")
        assert dash["dashboard"]["refresh"] == "1m"

    def test_reset_clears_panels(self, dashboard_builder):
        dashboard_builder.add_time_series_panel("P1", "m1")
        dashboard_builder.add_stat_panel("P2", "m2")
        dashboard_builder.reset()
        assert dashboard_builder.get_panel_count() == 0

    def test_time_series_with_thresholds(self, dashboard_builder):
        panel_id = dashboard_builder.add_time_series_panel(
            "Error Rate", "error_rate", unit="percent", thresholds=[0.01, 0.05]
        )
        assert panel_id == 1
