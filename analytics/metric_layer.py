from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional


class AggregationType(Enum):
    SUM = "SUM"
    COUNT = "COUNT"
    COUNT_DISTINCT = "COUNT_DISTINCT"
    AVG = "AVG"
    MIN = "MIN"
    MAX = "MAX"
    MEDIAN = "MEDIAN"


class MetricType(Enum):
    SIMPLE = "SIMPLE"
    DERIVED = "DERIVED"
    RATIO = "RATIO"
    CUMULATIVE = "CUMULATIVE"
    WINDOW = "WINDOW"


class DimensionType(Enum):
    CATEGORICAL = "CATEGORICAL"
    DATE = "DATE"
    NUMERIC = "NUMERIC"
    BOOLEAN = "BOOLEAN"
    HIERARCHICAL = "HIERARCHICAL"


class FilterOperator(Enum):
    EQ = "EQ"
    NE = "NE"
    GT = "GT"
    GTE = "GTE"
    LT = "LT"
    LTE = "LTE"
    IN = "IN"
    NOT_IN = "NOT_IN"
    IS_NULL = "IS_NULL"
    IS_NOT_NULL = "IS_NOT_NULL"


@dataclass
class Dimension:
    dim_id: str
    dim_name: str
    dim_type: DimensionType
    cardinality: int

    @property
    def is_date(self) -> bool:
        return self.dim_type == DimensionType.DATE

    @property
    def is_categorical(self) -> bool:
        return self.dim_type == DimensionType.CATEGORICAL

    def is_high_cardinality(self) -> bool:
        return self.cardinality > 10000

    def is_low_cardinality(self) -> bool:
        return self.cardinality <= 10


@dataclass
class MetricDefinition:
    metric_id: str
    metric_name: str
    metric_type: MetricType
    aggregation: AggregationType
    base_column: str
    _filters: Dict[str, FilterOperator] = field(default_factory=dict)
    _dimensions: Dict[str, Dimension] = field(default_factory=dict)

    def add_filter(self, column: str, operator: FilterOperator) -> None:
        if column in self._filters:
            raise ValueError(f"Filter on column {column} already exists")
        self._filters[column] = operator

    def add_dimension(self, dim: Dimension) -> None:
        if dim.dim_id in self._dimensions:
            raise ValueError(f"Dimension {dim.dim_id} already exists")
        self._dimensions[dim.dim_id] = dim

    @property
    def filters(self) -> Dict[str, FilterOperator]:
        return dict(self._filters)

    @property
    def dimensions(self) -> List[Dimension]:
        return list(self._dimensions.values())

    @property
    def is_simple(self) -> bool:
        return self.metric_type == MetricType.SIMPLE

    @property
    def is_derived(self) -> bool:
        return self.metric_type == MetricType.DERIVED

    @property
    def is_ratio(self) -> bool:
        return self.metric_type == MetricType.RATIO

    @property
    def is_cumulative(self) -> bool:
        return self.metric_type == MetricType.CUMULATIVE

    @property
    def has_date_dimension(self) -> bool:
        return any(d.is_date for d in self._dimensions.values())

    @property
    def complexity_score(self) -> int:
        return len(self._dimensions) + (2 if self.is_derived else 0)


@dataclass
class MetricLayerRegistry:
    registry_id: str
    _metrics: Dict[str, MetricDefinition] = field(default_factory=dict)

    def register_metric(self, metric: MetricDefinition) -> None:
        if metric.metric_id in self._metrics:
            raise ValueError(f"Metric {metric.metric_id} already registered")
        self._metrics[metric.metric_id] = metric

    def get_metric(self, metric_id: str) -> Optional[MetricDefinition]:
        return self._metrics.get(metric_id)

    @property
    def metrics(self) -> List[MetricDefinition]:
        return list(self._metrics.values())

    @property
    def simple_metrics(self) -> List[MetricDefinition]:
        return [m for m in self._metrics.values() if m.is_simple]

    @property
    def derived_metrics(self) -> List[MetricDefinition]:
        return [m for m in self._metrics.values() if m.is_derived]

    def get_by_aggregation(self, agg: AggregationType) -> List[MetricDefinition]:
        return [m for m in self._metrics.values() if m.aggregation == agg]

    @property
    def high_complexity_metrics(self) -> List[MetricDefinition]:
        return [m for m in self._metrics.values() if m.complexity_score >= 3]

    @property
    def summary(self) -> dict:
        return {
            "registry_id": self.registry_id,
            "total_metrics": len(self._metrics),
            "simple": len(self.simple_metrics),
            "derived": len(self.derived_metrics),
            "high_complexity": len(self.high_complexity_metrics),
        }
