import requests
import numpy as np

from time import perf_counter


BASE_URL = "http://127.0.0.1:8000"

TOTAL_REQUESTS = 100


def benchmark(session, expected_hit):

    latencies = []
    processing_times = []

    start = perf_counter()

    for window_id in range(TOTAL_REQUESTS):

        request_start = perf_counter()

        response = session.get(
            f"{BASE_URL}/demo/predict/{window_id}",
            params={"sensor_id": 0},
            timeout=60
        )

        latency = (
            perf_counter() - request_start
        ) * 1000

        response.raise_for_status()

        result = response.json()

        assert result["cache_hit"] == expected_hit

        latencies.append(latency)

        processing_times.append(
            result["inference_latency_ms"]
        )

    elapsed = perf_counter() - start

    return {
        "mean": np.mean(latencies),
        "p50": np.percentile(latencies, 50),
        "p95": np.percentile(latencies, 95),
        "p99": np.percentile(latencies, 99),
        "processing_mean": np.mean(processing_times),
        "throughput": TOTAL_REQUESTS / elapsed
    }


def print_results(title, results):

    print(f"\n========== {title} ==========")

    print(f"Mean latency: {results['mean']:.2f} ms")
    print(f"P50: {results['p50']:.2f} ms")
    print(f"P95: {results['p95']:.2f} ms")
    print(f"P99: {results['p99']:.2f} ms")

    print(
        f"Mean prediction processing: "
        f"{results['processing_mean']:.4f} ms"
    )

    print(
        f"Throughput: "
        f"{results['throughput']:.2f} req/sec"
    )


if __name__ == "__main__":

    with requests.Session() as session:

        stats = session.get(
            f"{BASE_URL}/cache/stats"
        ).json()

        if stats["cached_windows"] != 0:

            raise RuntimeError(
                "Restart server before benchmarking."
            )

        # Warmup using the uncached custom endpoint
        from pathlib import Path

        base_dir = Path(__file__).resolve().parents[1]

        with np.load(
            base_dir / "data" / "demo_windows.npz"
        ) as data:

            payload = {
                "observations": data["X"][0].tolist()
            }

        for _ in range(10):

            session.post(
                f"{BASE_URL}/predict",
                json=payload,
                timeout=60
            ).raise_for_status()

        # First pass: cache misses
        cold = benchmark(
            session,
            expected_hit=False
        )

        # Second pass: cache hits
        warm = benchmark(
            session,
            expected_hit=True
        )

        print_results("WITHOUT CACHE HIT", cold)
        print_results("WITH CACHE HIT", warm)

        improvement = (
            (cold["mean"] - warm["mean"])
            / cold["mean"]
        ) * 100

        speedup = cold["mean"] / warm["mean"]

        print("\n========== IMPROVEMENT ==========")

        print(
            f"Latency reduction: {improvement:.2f}%"
        )

        print(f"Speedup: {speedup:.2f}x")

        print("\nCache statistics:")

        print(
            session.get(
                f"{BASE_URL}/cache/stats"
            ).json()
        )