import json
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import benchmark

    return benchmark


def run_cli(benchmark, monkeypatch, tmp_path, kernel):
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "-k", kernel, "-n", "3", "-m", "4", "--warmups", "2"]
    )
    benchmark.main()
    (output,) = tmp_path.glob("run_*.json")
    header, *rows = map(json.loads, output.read_text().splitlines())
    return header["metadata"], rows


def test_native_kernel_statistics_exclude_warmups_and_prepare(
    benchmark, monkeypatch, tmp_path
):
    durations = iter([100, 200, 4, 1, 9])
    calls = []

    def measure(a, b, kernel):
        calls.append((a, b))
        result = np.asarray(a) @ np.asarray(b)
        return result, {"prepare": 10, "kernel": next(durations)}

    monkeypatch.setattr(benchmark.cotorch, "benchmark_matmul", measure)
    metadata, rows = run_cli(benchmark, monkeypatch, tmp_path, "blocked")
    assert len(calls) == 5
    for a, b in calls:
        assert isinstance(a, benchmark.cotorch.Tensor)
        assert a is calls[0][0] and b is calls[0][1]
    assert metadata["schema_version"] == 2
    assert metadata["warmups"] == 2
    assert (
        metadata["kernel_options"]["block_size"] == benchmark.cotorch.DEFAULT_BLOCK_SIZE
    )
    assert metadata["median_kernel_ms"] == 4
    assert metadata["gflops"] == pytest.approx(2 * 4**3 / 4e6)
    assert [row["kernel"] for row in rows] == [4, 1, 9]
    assert all(row["prepare"] == 10 for row in rows)


def test_numpy_without_cpu_affinity(benchmark, monkeypatch, tmp_path):
    monkeypatch.delattr(benchmark.os, "sched_getaffinity", raising=False)
    metadata, rows = run_cli(benchmark, monkeypatch, tmp_path, "numpy")
    assert metadata["cpu"]["core"] is None
    assert len(rows) == 3
    for row in rows:
        assert row["prepare"] is None
        assert row["kernel"] >= 0
        assert row["freq_before_mhz"] is row["freq_after_mhz"] is None


def test_negative_warmups_are_invalid(benchmark):
    with pytest.raises(SystemExit):
        benchmark.parse_args(["-k", "numpy", "-n", "1", "-m", "1", "--warmups", "-1"])
