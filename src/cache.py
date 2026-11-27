from threading import Lock
from time import perf_counter

from src.inference import predict_traffic


class PredictionCache:

    def __init__(self):

        self.cache = {}

        self.hits = 0
        self.misses = 0

        self.lock = Lock()

    def get_prediction(self, model, X, window_id):

        with self.lock:

            start_time = perf_counter()

            # Cache hit
            if window_id in self.cache:

                self.hits += 1

                prediction = self.cache[window_id]

                latency_ms = (
                    perf_counter() - start_time
                ) * 1000

                return prediction, True, latency_ms

            # Cache miss
            self.misses += 1

            X_input = X[window_id:window_id + 1]

            prediction = predict_traffic(
                model,
                X_input
            )

            self.cache[window_id] = prediction

            latency_ms = (
                perf_counter() - start_time
            ) * 1000

            return prediction, False, latency_ms

    def get_stats(self):

        with self.lock:

            total = self.hits + self.misses

            hit_rate = (
                self.hits / total * 100
                if total > 0 else 0.0
            )

            return {
                "cached_windows": len(self.cache),
                "cache_hits": self.hits,
                "cache_misses": self.misses,
                "total_requests": total,
                "hit_rate": round(hit_rate, 2)
            }

    def clear(self):

        with self.lock:

            self.cache.clear()

            self.hits = 0
            self.misses = 0