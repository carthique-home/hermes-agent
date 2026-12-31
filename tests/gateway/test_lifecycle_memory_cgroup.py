"""Memory pressure inside a container is the container's, not the node's.

Found live in a Kubernetes sandbox: /proc/meminfo is the node's, so a busy node read as "critical"
for a gateway using a third of its own 4 GiB limit, and kanban dispatch stopped starting workers for
days. The cgroup's limit and working set now bound the figures; with no limit nothing changes.
"""
from pathlib import Path

from gateway.lifecycle_ledger import bound_by_cgroup, cgroup_memory
from gateway.memory_status import classify_pressure

GIB = 1024 ** 3


def _v2(root: Path, *, limit="4294967296", current=1 * GIB, inactive=200 * 1024 ** 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "memory.max").write_text(f"{limit}\n")
    (root / "memory.current").write_text(f"{current}\n")
    (root / "memory.stat").write_text(f"anon 123\ninactive_file {inactive}\nactive_file 9\n")
    return root


def _v1(root: Path, *, limit, usage, inactive) -> Path:
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "memory" / "memory.limit_in_bytes").write_text(f"{limit}\n")
    (root / "memory" / "memory.usage_in_bytes").write_text(f"{usage}\n")
    (root / "memory" / "memory.stat").write_text(f"cache 1\ntotal_inactive_file {inactive}\n")
    return root


def test_v2_limit_and_working_set(tmp_path):
    cg = cgroup_memory(_v2(tmp_path))
    assert cg == {"cgroup_limit_kib": 4 * 1024 ** 2,
                  "cgroup_available_kib": (4 * GIB - (GIB - 200 * 1024 ** 2)) // 1024}


def test_no_limit_or_no_cgroup_changes_nothing(tmp_path):
    assert cgroup_memory(_v2(tmp_path / "a", limit="max")) == {}
    assert cgroup_memory(tmp_path / "nothing-here") == {}
    assert cgroup_memory(_v1(tmp_path / "b", limit=(1 << 63) - 4096, usage=GIB, inactive=0)) == {}
    assert cgroup_memory(_v2(tmp_path / "c", limit="garbage")) == {}
    node = {"mem_total_kib": 10_000_000, "mem_available_kib": 2_600_000}
    assert bound_by_cgroup(node, {}) == node


def test_v1_is_read_when_there_is_no_v2(tmp_path):
    cg = cgroup_memory(_v1(tmp_path, limit=2 * GIB, usage=GIB, inactive=GIB // 2))
    assert cg == {"cgroup_limit_kib": 2 * 1024 ** 2, "cgroup_available_kib": (2 * GIB - GIB // 2) // 1024}


def test_the_tighter_of_node_and_container_decides(tmp_path):
    """The live case: a 10 GB node with 2.6 GB free, a 4 GiB container using ~1 GiB. Node figures alone
    classify by the node; bounded, the container has room. A container near its own limit on an idle
    node is the opposite — and that is what an OOM kill follows."""
    node = {"mem_total_kib": 10_183_132, "mem_available_kib": 2_609_880}
    roomy = bound_by_cgroup(node, cgroup_memory(_v2(tmp_path / "roomy")))
    assert roomy["mem_total_kib"] == 4 * 1024 ** 2 and roomy["mem_available_kib"] == 2_609_880
    assert classify_pressure(roomy["mem_available_kib"], roomy["mem_total_kib"]) == "ok"

    full = bound_by_cgroup({"mem_total_kib": 64 * 1024 ** 2, "mem_available_kib": 60 * 1024 ** 2},
                           cgroup_memory(_v2(tmp_path / "full", current=4 * GIB - 50 * 1024 ** 2, inactive=0)))
    assert full["mem_available_kib"] == 50 * 1024
    assert classify_pressure(full["mem_available_kib"], full["mem_total_kib"]) == "critical"


def test_usage_above_the_limit_is_no_room_not_negative(tmp_path):
    cg = cgroup_memory(_v2(tmp_path, current=5 * GIB, inactive=0))
    assert cg["cgroup_available_kib"] == 0
