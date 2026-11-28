# Spatiotemporal Traffic Forecasting & Inference System

An end-to-end ML engineering project that forecasts highway traffic speeds across **207 road sensors** using a Diffusion Convolutional Recurrent Neural Network (DCRNN), with a FastAPI inference service, prediction caching, an interactive Streamlit dashboard and Docker Compose deployment.

The system uses historical METR-LA observations to predict traffic speeds 5–60 minutes ahead. It is a historical replay prototype, not a live traffic monitoring service.


## Live Demonstration

- [Live Traffic Forecasting Dashboard](https://traffic-forecasting-frontend-v1-0-0.onrender.com)
- [FastAPI Swagger Documentation](https://traffic-forecasting-backend-v1-0-0.onrender.com/docs)
- [Backend Health Check](https://traffic-forecasting-backend-v1-0-0.onrender.com/health)

> Hosted on Render's free tier. Initial requests may experience
> cold-start delays of 50 seconds or more.
> This system uses historical traffic data, not live traffic feeds.


## Highlights

| Metric | Result |
|---|---:|
| Road sensors | 207 |
| Forecast horizon | 12 steps (60 minutes) |
| Mean CPU inference latency | 56.14 ms |
| Repeated-request latency reduction | 89.96% |
| Cached response speedup | 9.96× |
| Automated tests | 30/30 passed |
| API benchmark success rate | 100/100 requests |
| Model checkpoint size | 3.11 MiB |

## Problem statement

Traffic conditions evolve over time and across connected roads. Forecasting each sensor independently can miss spatial dependencies, such as congestion propagating between nearby road segments. This project investigates whether graph-based recurrent learning can capture these dependencies, and how to serve the resulting forecasts through a tested, containerized application.

## Dataset and forecasting formulation

- Dataset: [METR-LA](https://huggingface.co/datasets/witgaw/METR-LA), historical Los Angeles highway sensor observations.
- 207 sensors, sampled at five-minute intervals.
- Input features: observed traffic speed and time of day.
- Historical context: 12 observations per sensor.
- Output: 12 future speed predictions per sensor.
- Demo: 100 historical test windows for interactive replay.

| Tensor | Shape | Meaning |
|---|---|---|
| Input | `(B, 207, 12, 2)` | Batch, sensor, historical step, feature |
| Target / prediction | `(B, 207, 12)` | Batch, sensor, future step |

Sensor ordering is aligned with the adjacency matrix and geographic metadata. The model expects the same ordering and feature definitions during inference as during training.

## Model development

The experiments progress from simple baselines to graph-based temporal modeling:

| Model | Purpose |
|---|---|
| Persistence | Repeat the last observed speed across all future steps |
| Linear regression | Establish a learned linear baseline |
| MLP | Learn nonlinear relationships from historical observations |
| LSTM / residual LSTM | Capture temporal dependencies |
| Graph-temporal model | Explore spatial and temporal interactions |
| DCRNN | Combine directed graph diffusion with recurrent sequence modeling |

The DCRNN implementation uses forward and backward random-walk transition matrices derived from the sensor adjacency matrix, diffusion convolution within GRU-style recurrent cells, and an autoregressive decoder. Normalization statistics are retained with the model for consistent inference; predictions are transformed back to the original speed scale.

| Configuration | Value |
|---|---:|
| Hidden dimension | 64 |
| Diffusion steps | 2 |
| Input features | 2 |
| Forecast steps | 12 |

Reference: [Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting](https://arxiv.org/abs/1707.01926).

## Model evaluation (provisional)

The current training notebook records the following test results using unmasked errors on the original speed scale:

| Metric | Persistence | DCRNN | Relative change |
|---|---:|---:|---|
| MAE | 5.4310 | 5.5647 | 2.46% higher error |
| RMSE | 12.9467 | 12.2230 | 5.59% lower error |

Lower is better for both metrics. The current experiment shows a mixed outcome: DCRNN reduces RMSE but does not outperform persistence on MAE. The exported `artifacts/horizon_metrics.csv` also shows higher DCRNN MAE across all 12 horizons.

| Horizon | Persistence MAE | DCRNN MAE |
|---|---:|---:|
| 5 min | 2.9166 | 2.9324 |
| 15 min | 4.0543 | 4.1410 |
| 30 min | 5.3752 | 5.4805 |
| 45 min | 6.5093 | 6.6682 |
| 60 min | 7.4174 | 7.7053 |

**Evaluation status:** The notebook contains duplicate checkpoint exports and stale hardcoded evaluation metadata. The table above reports computed notebook outputs, not the hardcoded metadata. Correspondence between the deployed checkpoint and the full test evaluation has not yet been independently reverified. Missing-value masking and checkpoint export consistency are planned corrections. The test set has also been inspected during model development, so these results are exploratory rather than a pristine final benchmark.

## System architecture

```mermaid
flowchart TD
    U["Browser"] --> F["Streamlit Dashboard - Port 8501"]
    F -->|"HTTP via Docker Network"| A["FastAPI Backend - Port 8000"]
    A --> V["Input Validation"]

    V -->|"Historical Replay"| C{"Prediction Cache"}
    C -->|"Cache Hit"| R["Return Forecast"]
    C -->|"Cache Miss"| M["DCRNN CPU Inference"]

    V -->|"Custom Prediction"| M
    M -->|"Replay Prediction"| S["Store Forecast in Cache"]
    S --> R
    M -->|"Custom Prediction"| R

    W["Model Checkpoint"] --> M
    D["Historical Demo Windows"] --> A
    G["Sensor Metadata"] --> A

    R --> F
```
The backend loads the model and demo data at startup. Historical replay requests reuse cached network-wide predictions, allowing sensor and horizon selections without repeating inference for the same window. Custom prediction requests accept historical observations through the API.

## Interactive dashboard

The Streamlit dashboard provides historical window selection, individual sensor forecasts, forecast horizon controls, geographical visualization of the sensor network, predicted-versus-observed speed charts, and cache statistics. Actual future observations are available only because the demo replays historical data. Traffic status colors use illustrative speed thresholds rather than validated congestion labels.

### Traffic Sensor Network

Geographical visualization of the road sensor network, with traffic speed categories and interactive forecast controls.

![Traffic Sensor Network](Screenshot/Screenshot%20%283269%29.png)

### Sensor-Level Traffic Forecasting

Historical traffic speeds, DCRNN forecasts, and actual observations for the selected sensor.

![Sensor-Level Traffic Forecasting](Screenshot/Screenshot%20%283270%29.png)

### System Performance and Prediction Cache

Dashboard metrics for prediction processing, cache status, cached windows, and cache hit rate.

![System Performance and Prediction Cache](Screenshot/Screenshot%20%283271%29.png)

## Performance engineering

### Prediction cache benchmark

100 unique historical windows followed by 100 repeated requests, using a local sequential HTTP benchmark.

| Metric | Cache miss | Cache hit |
|---|---:|---:|
| Mean response latency | 48.84 ms | 4.91 ms |
| P50 | 35.28 ms | 3.96 ms |
| P95 | 115.95 ms | 8.07 ms |
| P99 | 234.89 ms | 8.32 ms |
| Mean prediction processing | 43.1612 ms | 0.0019 ms |
| Throughput | 20.45 req/s | 201.35 req/s |

Reported latency reduction: **89.96%**; speedup: **9.96×**. The workload produced 100 hits and 100 misses (50% hit rate). Cached processing time measures retrieval, not neural network inference.

### API benchmark

100 sequential requests after model warmup, using the local Dockerized CPU backend.

| Metric | Inference | End-to-end |
|---|---:|---:|
| Mean | 56.14 ms | 109.86 ms |
| P50 | 41.80 ms | 58.98 ms |
| P95 | 129.83 ms | 238.57 ms |
| P99 | 185.81 ms | 319.30 ms |
| Maximum | 218.44 ms | 2257.72 ms |

- Successful requests: 100/100; total time: 11.17 seconds.
- Sequential throughput: 8.96 requests/sec.
- Backend resource snapshot: 221.4 MiB RAM, 3.40% CPU.
- Reported Docker image sizes: backend 1.64 GB; frontend 884 MB.

These measurements are from one local environment (Windows/Docker Desktop, CPU inference). They are not concurrent load-test results, production capacity estimates, or guaranteed latency targets.

## Quick start with Docker

Prerequisites: Git, Docker Desktop or Docker Engine with Docker Compose, and the required model and demo artifacts listed below.

```bash
git clone <your-repository-url>
cd spatiotemporal-traffic-forecasting
docker compose up -d --build --wait
```

Open:

- Dashboard: http://localhost:8501
- Interactive API documentation: http://localhost:8000/docs
- Backend health: http://localhost:8000/health

```bash
docker compose ps
docker compose logs backend
docker compose down
```

The initial build downloads dependencies and can take several minutes. No GPU is required for the Docker inference service. The Compose health check ensures the backend is ready before the frontend starts. For local-only use, bind published ports to `127.0.0.1` in Compose.

Required files: `artifacts/dcrnn_metr_la_final.pt`, `data/demo_windows.npz`, and `data/sensors.csv`. If these are not distributed with the repository, obtain or regenerate them before building. The checkpoint is a trusted project-generated artifact; do not load untrusted pickle-based checkpoints.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model health |
| GET | `/model-info` | Forecast configuration |
| GET | `/demo/windows` | Available historical windows |
| GET | `/sensors` | Sensor metadata |
| GET | `/demo/predict/0?sensor_id=0` | Individual sensor replay forecast |
| GET | `/demo/network/0?horizon=12` | Network forecast at the 60-minute horizon |
| GET | `/cache/stats` | Cache statistics |
| POST | `/predict` | Custom network-wide prediction |

For custom prediction, send a JSON object with an `observations` array of shape `(207, 12, 2)`. The predicted speeds have shape `(207, 12)`. See `/docs` for the request and response schemas.

```bash
python src/client_demo.py
```

## Testing and benchmarks

For local development, use Python 3.12 and install the project dependencies, CPU PyTorch and test/client dependencies:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install pytest httpx requests
python -m pytest tests/ -v
```

| Test category | Passed |
|---|---:|
| API integration | 11 |
| Prediction cache | 6 |
| Model inference | 13 |
| Total | 30 |

Recorded local test execution time: 19.77 seconds. Tests cover input validation, batch inference, numerical consistency, invalid requests and cache behavior.

With the backend running, execute:

```bash
python benchmark/benchmark_api.py
```

For a cold-cache benchmark, restart the backend, wait until it is healthy, and avoid dashboard requests during measurement:

```bash
docker compose restart backend
docker compose up -d --wait
python benchmark/benchmark_cache.py
```

## Repository structure

```text
.
├── artifacts/
│   ├── dcrnn_metr_la_final.pt
│   └── horizon_metrics.csv
├── data/
│   ├── demo_windows.npz
│   └── sensors.csv
├── notebooks/
│   └── METR_LA.ipynb
├── src/
│   ├── api.py
│   ├── cache.py
│   ├── client_demo.py
│   ├── inference.py
│   ├── model.py
│   └── schemas.py
├── Frontend/
│   ├── dashboard.py
│   ├── Dockerfile
│   └── requirements.txt
├── tests/
│   ├── test_api.py
│   ├── test_cache.py
│   └── test_inference.py
├── benchmark/
│   ├── benchmark_api.py
│   └── benchmark_cache.py
├── Screenshot/
│   ├── Screenshot (3269).png
│   ├── Screenshot (3270).png
│   └── Screenshot (3271).png
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Technology stack

Python · PyTorch · NumPy · Pandas · FastAPI · Pydantic · Streamlit · Plotly · PyDeck · Pytest · Docker · Docker Compose

## Limitations and next steps

- Historical replay only; no live sensor ingestion or real-time traffic feed.
- Reverify model/checkpoint correspondence, remove duplicate exports and generate metadata directly from evaluation results.
- Investigate missing-value masking and compare models on a consistently defined evaluation protocol.
- Cache is designed for repeated historical windows; live data would require freshness and invalidation policies.
- Sequential benchmarks do not establish concurrent serving capacity; investigate tail latency under controlled load.
- Pin dependency versions and improve reproducibility of the training environment.
- Production deployment would require security, observability, resource limits and operational monitoring.

## Data attribution

METR-LA data and sensor graph metadata are obtained from the linked dataset repository. Dataset redistribution rights must be verified before publishing derived demo windows or sensor metadata. This project does not grant rights to third-party data.