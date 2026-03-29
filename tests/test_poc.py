import pytest
import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analytics.metric_layer import (
    AggregationType, MetricType, DimensionType, FilterOperator,
    Dimension, MetricDefinition, MetricLayerRegistry
)
from pipelines.dbt_orchestrator import (
    RunStatus, NodeType, SelectionMethod, InvocationStatus,
    DbtNode, DbtInvocation, DbtOrchestrator
)


def make_dim(did="D1", dname="date_dim", dtype=DimensionType.DATE, card=365):
    return Dimension(did, dname, dtype, card)

def test_dimension_is_date():
    d = make_dim(dtype=DimensionType.DATE)
    assert d.is_date

def test_dimension_is_not_date():
    d = make_dim(dtype=DimensionType.CATEGORICAL)
    assert not d.is_date

def test_dimension_is_categorical():
    d = make_dim(dtype=DimensionType.CATEGORICAL)
    assert d.is_categorical

def test_dimension_is_high_cardinality():
    d = make_dim(card=50000)
    assert d.is_high_cardinality()

def test_dimension_not_high_cardinality():
    d = make_dim(card=100)
    assert not d.is_high_cardinality()

def test_dimension_is_low_cardinality():
    d = make_dim(card=5)
    assert d.is_low_cardinality()

def test_dimension_low_cardinality_boundary():
    d = make_dim(card=10)
    assert d.is_low_cardinality()

def test_dimension_not_low_cardinality():
    d = make_dim(card=11)
    assert not d.is_low_cardinality()

def make_metric(mid="M1", mname="revenue", mtype=MetricType.SIMPLE, agg=AggregationType.SUM, col="amount"):
    return MetricDefinition(mid, mname, mtype, agg, col)

def test_metric_is_simple():
    m = make_metric(mtype=MetricType.SIMPLE)
    assert m.is_simple

def test_metric_is_derived():
    m = make_metric(mtype=MetricType.DERIVED)
    assert m.is_derived

def test_metric_is_ratio():
    m = make_metric(mtype=MetricType.RATIO)
    assert m.is_ratio

def test_metric_is_cumulative():
    m = make_metric(mtype=MetricType.CUMULATIVE)
    assert m.is_cumulative

def test_metric_add_filter():
    m = make_metric()
    m.add_filter("region", FilterOperator.EQ)
    assert "region" in m.filters

def test_metric_add_duplicate_filter_raises():
    m = make_metric()
    m.add_filter("region", FilterOperator.EQ)
    with pytest.raises(ValueError):
        m.add_filter("region", FilterOperator.NE)

def test_metric_add_dimension():
    m = make_metric()
    d = make_dim("D1")
    m.add_dimension(d)
    assert len(m.dimensions) == 1

def test_metric_add_duplicate_dimension_raises():
    m = make_metric()
    d = make_dim("D1")
    m.add_dimension(d)
    with pytest.raises(ValueError):
        m.add_dimension(make_dim("D1"))

def test_metric_has_date_dimension():
    m = make_metric()
    m.add_dimension(make_dim("D1", dtype=DimensionType.DATE))
    assert m.has_date_dimension

def test_metric_no_date_dimension():
    m = make_metric()
    m.add_dimension(make_dim("D1", dtype=DimensionType.CATEGORICAL))
    assert not m.has_date_dimension

def test_metric_complexity_score_simple():
    m = make_metric(mtype=MetricType.SIMPLE)
    m.add_dimension(make_dim("D1"))
    assert m.complexity_score == 1

def test_metric_complexity_score_derived():
    m = make_metric(mtype=MetricType.DERIVED)
    m.add_dimension(make_dim("D1"))
    assert m.complexity_score == 3

def test_metric_complexity_score_no_dims():
    m = make_metric(mtype=MetricType.SIMPLE)
    assert m.complexity_score == 0

def test_registry_register_and_get():
    r = MetricLayerRegistry("REG1")
    m = make_metric("M1")
    r.register_metric(m)
    assert r.get_metric("M1") is m

def test_registry_duplicate_raises():
    r = MetricLayerRegistry("REG1")
    r.register_metric(make_metric("M1"))
    with pytest.raises(ValueError):
        r.register_metric(make_metric("M1"))

def test_registry_simple_metrics():
    r = MetricLayerRegistry("REG1")
    r.register_metric(make_metric("M1", mtype=MetricType.SIMPLE))
    r.register_metric(make_metric("M2", mtype=MetricType.DERIVED))
    assert len(r.simple_metrics) == 1

def test_registry_derived_metrics():
    r = MetricLayerRegistry("REG1")
    r.register_metric(make_metric("M1", mtype=MetricType.DERIVED))
    assert len(r.derived_metrics) == 1

def test_registry_get_by_aggregation():
    r = MetricLayerRegistry("REG1")
    r.register_metric(make_metric("M1", agg=AggregationType.SUM))
    r.register_metric(make_metric("M2", agg=AggregationType.COUNT))
    sums = r.get_by_aggregation(AggregationType.SUM)
    assert len(sums) == 1

def test_registry_high_complexity():
    r = MetricLayerRegistry("REG1")
    m = make_metric("M1", mtype=MetricType.DERIVED)
    m.add_dimension(make_dim("D1"))
    m.add_dimension(make_dim("D2"))
    r.register_metric(m)
    assert len(r.high_complexity_metrics) == 1

def test_registry_summary_keys():
    r = MetricLayerRegistry("REG1")
    s = r.summary
    assert "registry_id" in s
    assert "total_metrics" in s

def test_registry_get_none_missing():
    r = MetricLayerRegistry("REG1")
    assert r.get_metric("MISSING") is None

def make_node(nid="N1", nname="stg_orders", ntype=NodeType.MODEL, tags=None):
    return DbtNode(nid, nname, ntype, tags or [])

def test_node_is_model():
    n = make_node(ntype=NodeType.MODEL)
    assert n.is_model

def test_node_is_test():
    n = make_node(ntype=NodeType.TEST)
    assert n.is_test

def test_node_is_seed():
    n = make_node(ntype=NodeType.SEED)
    assert n.is_seed

def test_node_is_snapshot():
    n = make_node(ntype=NodeType.SNAPSHOT)
    assert n.is_snapshot

def test_node_has_tag():
    n = make_node(tags=["staging", "finance"])
    assert n.has_tag("staging")
    assert not n.has_tag("missing")

def test_node_mark_pass():
    n = make_node()
    n.mark_pass()
    assert n.is_success
    assert n.is_complete

def test_node_mark_fail():
    n = make_node()
    n.mark_fail("Compilation error")
    assert n.is_failed
    assert n.is_complete

def test_node_mark_warn():
    n = make_node()
    n.mark_warn()
    assert n._status == RunStatus.WARN

def test_node_mark_skip():
    n = make_node()
    n.mark_skip()
    assert n._status == RunStatus.SKIPPED
    assert n.is_complete

def test_node_not_complete_initially():
    n = make_node()
    assert not n.is_complete

def make_invocation(iid="INV1", cmd="dbt run", method=SelectionMethod.TAG):
    return DbtInvocation(iid, cmd, method)

def test_invocation_add_and_get_node():
    inv = make_invocation()
    n = make_node("N1")
    inv.add_node(n)
    assert inv.get_node("N1") is n

def test_invocation_add_duplicate_node_raises():
    inv = make_invocation()
    inv.add_node(make_node("N1"))
    with pytest.raises(ValueError):
        inv.add_node(make_node("N1"))

def test_invocation_start_and_complete():
    inv = make_invocation()
    inv.start()
    assert inv.is_running
    inv.complete()
    assert inv.is_success

def test_invocation_fail():
    inv = make_invocation()
    inv.fail("Pipeline error")
    assert inv.is_failed

def test_invocation_pass_rate():
    inv = make_invocation()
    n1 = make_node("N1")
    n1.mark_pass()
    n2 = make_node("N2")
    n2.mark_fail()
    inv.add_node(n1)
    inv.add_node(n2)
    assert inv.pass_rate == 0.5

def test_invocation_pass_rate_empty():
    inv = make_invocation()
    assert inv.pass_rate == 0.0

def test_invocation_failed_nodes():
    inv = make_invocation()
    n = make_node("N1")
    n.mark_fail()
    inv.add_node(n)
    assert len(inv.failed_nodes) == 1

def test_invocation_warned_nodes():
    inv = make_invocation()
    n = make_node("N1")
    n.mark_warn()
    inv.add_node(n)
    assert len(inv.warned_nodes) == 1

def test_invocation_duration():
    inv = make_invocation()
    inv.start()
    time.sleep(0.01)
    inv.complete()
    assert inv.duration_seconds is not None
    assert inv.duration_seconds > 0

def test_invocation_duration_none_before_start():
    inv = make_invocation()
    assert inv.duration_seconds is None

def test_orchestrator_add_and_get_invocation():
    orch = DbtOrchestrator("ORCH1")
    inv = make_invocation("INV1")
    orch.add_invocation(inv)
    assert orch.get_invocation("INV1") is inv

def test_orchestrator_duplicate_raises():
    orch = DbtOrchestrator("ORCH1")
    orch.add_invocation(make_invocation("INV1"))
    with pytest.raises(ValueError):
        orch.add_invocation(make_invocation("INV1"))

def test_orchestrator_successful_invocations():
    orch = DbtOrchestrator("ORCH1")
    inv1 = make_invocation("INV1")
    inv1.complete()
    inv2 = make_invocation("INV2")
    inv2.fail()
    orch.add_invocation(inv1)
    orch.add_invocation(inv2)
    assert len(orch.successful_invocations) == 1

def test_orchestrator_failed_invocations():
    orch = DbtOrchestrator("ORCH1")
    inv = make_invocation("INV1")
    inv.fail()
    orch.add_invocation(inv)
    assert len(orch.failed_invocations) == 1

def test_orchestrator_average_pass_rate_empty():
    orch = DbtOrchestrator("ORCH1")
    assert orch.average_pass_rate == 0.0

def test_orchestrator_average_pass_rate():
    orch = DbtOrchestrator("ORCH1")
    inv1 = make_invocation("INV1")
    n1 = make_node("N1")
    n1.mark_pass()
    inv1.add_node(n1)
    orch.add_invocation(inv1)
    assert orch.average_pass_rate == 1.0

def test_orchestrator_summary_keys():
    orch = DbtOrchestrator("ORCH1")
    s = orch.summary
    assert "orchestrator_id" in s
    assert "total_invocations" in s
    assert "average_pass_rate" in s

def test_aggregation_type_enum():
    assert AggregationType.COUNT_DISTINCT.value == "COUNT_DISTINCT"

def test_selection_method_enum():
    assert SelectionMethod.STATE.value == "STATE"

def test_invocation_status_cancelled():
    assert InvocationStatus.CANCELLED.value == "CANCELLED"

def test_metric_filters_multiple():
    m = make_metric()
    m.add_filter("region", FilterOperator.EQ)
    m.add_filter("status", FilterOperator.IN)
    assert len(m.filters) == 2

def test_dimension_numeric_type():
    d = Dimension("D1", "age", DimensionType.NUMERIC, 100)
    assert not d.is_date
    assert not d.is_categorical

def test_orchestrator_get_none_missing():
    orch = DbtOrchestrator("ORCH1")
    assert orch.get_invocation("MISSING") is None
