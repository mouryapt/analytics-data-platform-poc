from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import time


class RunStatus(Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"
    SKIPPED = "SKIPPED"


class NodeType(Enum):
    MODEL = "MODEL"
    TEST = "TEST"
    SEED = "SEED"
    SNAPSHOT = "SNAPSHOT"
    ANALYSIS = "ANALYSIS"
    EXPOSURE = "EXPOSURE"


class SelectionMethod(Enum):
    TAG = "TAG"
    PATH = "PATH"
    STATE = "STATE"
    NODE_ID = "NODE_ID"


class InvocationStatus(Enum):
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    ERROR = "ERROR"
    CANCELLED = "CANCELLED"


@dataclass
class DbtNode:
    node_id: str
    node_name: str
    node_type: NodeType
    tags: List[str] = field(default_factory=list)
    _status: RunStatus = field(default=RunStatus.PENDING, repr=False)
    _error_msg: Optional[str] = field(default=None, repr=False)

    @property
    def is_model(self) -> bool:
        return self.node_type == NodeType.MODEL

    @property
    def is_test(self) -> bool:
        return self.node_type == NodeType.TEST

    @property
    def is_seed(self) -> bool:
        return self.node_type == NodeType.SEED

    @property
    def is_snapshot(self) -> bool:
        return self.node_type == NodeType.SNAPSHOT

    def has_tag(self, tag: str) -> bool:
        return tag in self.tags

    def mark_pass(self) -> None:
        self._status = RunStatus.PASS

    def mark_fail(self, error_msg: str = "") -> None:
        self._status = RunStatus.FAIL
        self._error_msg = error_msg

    def mark_warn(self) -> None:
        self._status = RunStatus.WARN

    def mark_skip(self) -> None:
        self._status = RunStatus.SKIPPED

    @property
    def is_complete(self) -> bool:
        return self._status in (RunStatus.PASS, RunStatus.FAIL, RunStatus.WARN, RunStatus.SKIPPED)

    @property
    def is_success(self) -> bool:
        return self._status == RunStatus.PASS

    @property
    def is_failed(self) -> bool:
        return self._status == RunStatus.FAIL


@dataclass
class DbtInvocation:
    invocation_id: str
    command: str
    selection_method: SelectionMethod
    _nodes: Dict[str, DbtNode] = field(default_factory=dict)
    _status: InvocationStatus = field(default=InvocationStatus.RUNNING, repr=False)
    _start_time: Optional[float] = field(default=None, repr=False)
    _end_time: Optional[float] = field(default=None, repr=False)
    _error_msg: Optional[str] = field(default=None, repr=False)

    def add_node(self, node: DbtNode) -> None:
        if node.node_id in self._nodes:
            raise ValueError(f"Node {node.node_id} already exists")
        self._nodes[node.node_id] = node

    def get_node(self, node_id: str) -> Optional[DbtNode]:
        return self._nodes.get(node_id)

    def start(self) -> None:
        self._status = InvocationStatus.RUNNING
        self._start_time = time.time()

    def complete(self) -> None:
        self._status = InvocationStatus.SUCCESS
        self._end_time = time.time()

    def fail(self, error_msg: str = "") -> None:
        self._status = InvocationStatus.ERROR
        self._error_msg = error_msg
        self._end_time = time.time()

    @property
    def is_running(self) -> bool:
        return self._status == InvocationStatus.RUNNING

    @property
    def is_success(self) -> bool:
        return self._status == InvocationStatus.SUCCESS

    @property
    def is_failed(self) -> bool:
        return self._status == InvocationStatus.ERROR

    @property
    def pass_rate(self) -> float:
        total = len(self._nodes)
        if total == 0:
            return 0.0
        return len([n for n in self._nodes.values() if n.is_success]) / total

    @property
    def failed_nodes(self) -> List[DbtNode]:
        return [n for n in self._nodes.values() if n.is_failed]

    @property
    def warned_nodes(self) -> List[DbtNode]:
        return [n for n in self._nodes.values() if n._status == RunStatus.WARN]

    @property
    def duration_seconds(self) -> Optional[float]:
        if self._start_time and self._end_time:
            return self._end_time - self._start_time
        return None


@dataclass
class DbtOrchestrator:
    orchestrator_id: str
    _invocations: Dict[str, DbtInvocation] = field(default_factory=dict)

    def add_invocation(self, inv: DbtInvocation) -> None:
        if inv.invocation_id in self._invocations:
            raise ValueError(f"Invocation {inv.invocation_id} already exists")
        self._invocations[inv.invocation_id] = inv

    def get_invocation(self, invocation_id: str) -> Optional[DbtInvocation]:
        return self._invocations.get(invocation_id)

    @property
    def successful_invocations(self) -> List[DbtInvocation]:
        return [i for i in self._invocations.values() if i.is_success]

    @property
    def failed_invocations(self) -> List[DbtInvocation]:
        return [i for i in self._invocations.values() if i.is_failed]

    @property
    def average_pass_rate(self) -> float:
        rates = [i.pass_rate for i in self._invocations.values()]
        if not rates:
            return 0.0
        return sum(rates) / len(rates)

    @property
    def summary(self) -> dict:
        return {
            "orchestrator_id": self.orchestrator_id,
            "total_invocations": len(self._invocations),
            "successful": len(self.successful_invocations),
            "failed": len(self.failed_invocations),
            "average_pass_rate": self.average_pass_rate,
        }
