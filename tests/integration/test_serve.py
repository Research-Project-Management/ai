"""Tests for hardware-adaptive uvicorn server sizing (`ai.serve`)."""

from __future__ import annotations

from pathlib import Path

from ai.serve import compute_worker_count, detect_cpu_count, detect_ram_gb


def test_compute_worker_count_scales_and_caps_safely() -> None:
    assert compute_worker_count(cpu_count=1, ram_gb=1.0) == 1
    assert compute_worker_count(cpu_count=2, ram_gb=4.0) == 2
    assert compute_worker_count(cpu_count=4, ram_gb=8.0) == 4
    assert compute_worker_count(cpu_count=16, ram_gb=4.0) == 5
    assert compute_worker_count(cpu_count=16, ram_gb=32.0) == 16
    assert compute_worker_count(cpu_count=128, ram_gb=128.0) == 64
    assert compute_worker_count(cpu_count=2, ram_gb=1.0, env_override=3) == 3
    assert compute_worker_count(cpu_count=4, ram_gb=None) == 4


def test_detect_cpu_and_ram_honor_cgroup_v2_and_meminfo(tmp_path: Path) -> None:
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text("200000 100000\n", encoding="utf-8")
    assert detect_cpu_count(cpu_max) >= 1

    cpu_unbounded = tmp_path / "cpu_unbounded.max"
    cpu_unbounded.write_text("max 100000\n", encoding="utf-8")
    assert detect_cpu_count(cpu_unbounded) >= 1

    mem_max = tmp_path / "memory.max"
    mem_max.write_text(str(int(1.5 * 1024**3)), encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        4194304 kB\nMemFree: 1000 kB\n", encoding="utf-8")

    detected_ram = detect_ram_gb(mem_max, meminfo)
    assert detected_ram is not None
    assert abs(detected_ram - 1.5) < 0.01

    mem_unbounded = tmp_path / "memory_unbounded.max"
    mem_unbounded.write_text("max\n", encoding="utf-8")
    host_only = detect_ram_gb(mem_unbounded, meminfo)
    assert host_only is not None
    assert abs(host_only - 4.0) < 0.01

    assert detect_ram_gb(tmp_path / "missing_mem", tmp_path / "missing_proc") is None


def test_cgroup_v1_limit_reader_handles_docker_style_files(tmp_path: Path) -> None:
    from ai.shared.resilience import concurrency, resource_profile

    memory_limit = tmp_path / "memory.limit_in_bytes"
    memory_limit.write_text(str(int(2.0 * 1024**3)), encoding="utf-8")
    detected_memory = concurrency._read_cgroup_memory_gb(memory_limit)
    assert detected_memory is not None
    assert abs(detected_memory - 2.0) < 0.01

    quota = tmp_path / "cpu.cfs_quota_us"
    period = tmp_path / "cpu.cfs_period_us"
    quota.write_text("200000", encoding="utf-8")
    period.write_text("100000", encoding="utf-8")
    assert resource_profile._read_cgroup_v1_cpu_quota(quota, period) == 2
