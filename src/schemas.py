from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):

    observations: list[list[list[float]]] = Field(
        description=(
            "Historical traffic observations "
            "with shape (207, 12, 2)"
        )
    )


class PredictionResponse(BaseModel):

    num_sensors: int
    forecast_steps: int
    interval_minutes: int

    forecast_minutes: list[int]

    predicted_speeds: list[list[float]]

    inference_latency_ms: float