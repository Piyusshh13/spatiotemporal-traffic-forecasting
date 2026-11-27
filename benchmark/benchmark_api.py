import requests
import numpy as np

from pathlib import Path
from time import perf_counter


# ==================== CONFIGURATION ====================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "demo_windows.npz"

API_URL = "http://127.0.0.1:8000/predict"

WARMUP_REQUESTS = 10
TOTAL_REQUESTS = 100


# ==================== LOAD DATA ====================

with np.load(DATA_PATH, allow_pickle=False) as data:
    X = data["X"]

payloads = [
    {"observations": window.tolist()}
    for window in X
]


# ==================== BENCHMARK FUNCTION ====================

def benchmark_api():

    inference_latencies = []
    request_latencies = []

    successful_requests = 0
    failed_requests = 0

    with requests.Session() as session:

        # ==================== WARMUP ====================

        print("Warming up the model...")

        for i in range(WARMUP_REQUESTS):

            response = session.post(
                API_URL,
                json=payloads[i % len(payloads)],
                timeout=60
            )

            response.raise_for_status()

        print("Warmup completed")


        # ==================== BENCHMARK ====================

        print("\nStarting API benchmark...")

        benchmark_start = perf_counter()

        for i in range(TOTAL_REQUESTS):

            payload = payloads[i % len(payloads)]

            try:

                request_start = perf_counter()

                response = session.post(
                    API_URL,
                    json=payload,
                    timeout=60
                )

                request_latency = (
                    perf_counter() - request_start
                ) * 1000

                response.raise_for_status()

                result = response.json()

                inference_latencies.append(
                    result["inference_latency_ms"]
                )

                request_latencies.append(
                    request_latency
                )

                successful_requests += 1

            except requests.RequestException as exc:

                failed_requests += 1

                print(f"Request {i + 1} failed: {exc}")

            if (i + 1) % 10 == 0:

                print(
                    f"Completed {i + 1}/{TOTAL_REQUESTS}"
                )

        total_time = perf_counter() - benchmark_start


    # ==================== VALIDATE RESULTS ====================

    if successful_requests == 0:

        print("Benchmark failed: No successful requests")
        return

    inference_latencies = np.asarray(
        inference_latencies
    )

    request_latencies = np.asarray(
        request_latencies
    )


    # ==================== INFERENCE METRICS ====================

    print("\n========== INFERENCE LATENCY ==========")

    print(f"Mean: {np.mean(inference_latencies):.2f} ms")

    print(f"P50: {np.percentile(inference_latencies, 50):.2f} ms")

    print(f"P95: {np.percentile(inference_latencies, 95):.2f} ms")

    print(f"P99: {np.percentile(inference_latencies, 99):.2f} ms")

    print(f"Min: {np.min(inference_latencies):.2f} ms")

    print(f"Max: {np.max(inference_latencies):.2f} ms")


    # ==================== REQUEST METRICS ====================

    print("\n========== END-TO-END LATENCY ==========")

    print(f"Mean: {np.mean(request_latencies):.2f} ms")

    print(f"P50: {np.percentile(request_latencies, 50):.2f} ms")

    print(f"P95: {np.percentile(request_latencies, 95):.2f} ms")

    print(f"P99: {np.percentile(request_latencies, 99):.2f} ms")

    print(f"Min: {np.min(request_latencies):.2f} ms")

    print(f"Max: {np.max(request_latencies):.2f} ms")


    # ==================== THROUGHPUT ====================

    throughput = successful_requests / total_time

    success_rate = (
        successful_requests / TOTAL_REQUESTS
    ) * 100

    print("\n========== THROUGHPUT ==========")

    print(f"Total requests: {TOTAL_REQUESTS}")

    print(f"Successful requests: {successful_requests}")

    print(f"Failed requests: {failed_requests}")

    print(f"Success rate: {success_rate:.2f}%")

    print(f"Total time: {total_time:.2f} seconds")

    print(f"Throughput: {throughput:.2f} requests/sec")


if __name__ == "__main__":

    benchmark_api()