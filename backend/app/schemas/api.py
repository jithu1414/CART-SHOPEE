from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelName = Literal["adaboost", "xgboost", "catboost"]


class SessionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: str = Field(min_length=1, max_length=80)
    city: str = Field(min_length=1, max_length=100)
    product_category: str = Field(min_length=1, max_length=100)
    device_type: str = Field(min_length=1, max_length=50)
    traffic_source: str = Field(min_length=1, max_length=80)
    visitor_type: str = Field(min_length=1, max_length=50)
    items_in_cart: int = Field(ge=0, le=1000)
    cart_value_inr: float = Field(ge=0, le=100_000_000)
    discount_percent: float = Field(ge=0, le=100)
    coupon_used: str | bool
    pages_viewed: int = Field(ge=0, le=100_000)
    product_views: int = Field(ge=0, le=100_000)
    session_duration_sec: float = Field(ge=0, le=10_000_000)
    time_to_checkout_sec: float = Field(ge=0, le=10_000_000)
    previous_purchases: int = Field(ge=0, le=100_000)
    days_since_last_visit: float = Field(ge=0, le=100_000)
    payment_method_selected: str = Field(min_length=1, max_length=80)
    delivery_fee_inr: float = Field(ge=0, le=10_000_000)
    stock_available: str | bool
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: str = Field(min_length=1, max_length=20)
    month: str = Field(min_length=1, max_length=20)
    is_weekend: bool


class PredictionRequest(BaseModel):
    model: ModelName | None = None
    features: SessionFeatures


class TrainingRequest(BaseModel):
    tuning_trials: int = Field(default=3, ge=1, le=20)


class NudgeOptimizationRequest(BaseModel):
    model: ModelName | None = None
    threshold: float | None = Field(default=None, ge=0, le=1)
    recovery_rate: float = Field(default=0.1, ge=0, le=1)
    nudge_cost: float = Field(default=30, ge=0)
    recovered_order_margin: float = Field(default=80, ge=0)


class ExplainRequest(BaseModel):
    model: ModelName | None = None
    features: SessionFeatures


class ABTestRequest(BaseModel):
    randomized_assignment: Literal[True]
    control_sessions: int = Field(gt=0)
    control_purchases: int = Field(ge=0)
    treatment_sessions: int = Field(gt=0)
    treatment_purchases: int = Field(ge=0)
    nudge_cost: float = Field(default=30, ge=0)
    recovered_order_margin: float = Field(default=80, ge=0)

    @model_validator(mode="after")
    def validate_counts(self):
        if self.control_purchases > self.control_sessions:
            raise ValueError("control_purchases cannot exceed control_sessions")
        if self.treatment_purchases > self.treatment_sessions:
            raise ValueError("treatment_purchases cannot exceed treatment_sessions")
        return self


class PredictionResponse(BaseModel):
    prediction_id: int
    model: str
    abandonment_probability: float
    risk_category: Literal["low", "medium", "high"]
    predicted_cart_abandoned: bool
    decision_threshold: float
    recommended_next_action: str
    inference_latency_ms: float
    synthetic_data_warning: str


class HealthResponse(BaseModel):
    status: str
    dataset_available: bool
    dataset_type: Literal["synthetic"]
    target: str
    models_trained: bool
    dataset_path: str


class NudgeThresholdRow(BaseModel):
    threshold: float
    true_positives: int
    false_positives: int
    estimated_profit: float
    validation_sessions: int


class NudgeOptimizationResponse(BaseModel):
    threshold: float
    true_positives: int
    false_positives: int
    estimated_profit: float
    validation_sessions: int
    model: str
    recovery_rate: float
    nudge_cost_inr: float
    recovered_order_margin_inr: float
    recommended_threshold: float
    scenario_estimate: bool
    evaluation_split: str
    formula: str
    actual_recovered_purchases: int | None
    realized_profit: float | None
    warning: str
    rows: list[NudgeThresholdRow]


class ModelResult(BaseModel):
    name: str
    metrics: dict[str, Any]
    validation_pr_auc: float | None = None


class ModelsResponse(BaseModel):
    trained: bool
    dataset_available: bool
    dataset_is_synthetic: bool | None = None
    selected_model: str | None
    models: list[ModelResult]
    split: dict[str, Any] | None = None
    trained_at: str | None = None
    best_parameters: dict[str, dict[str, Any]] | None = None
    optimization_history: dict[str, list[dict[str, Any]]] | None = None
    message: str | None = None
