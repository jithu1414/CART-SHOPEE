# Nudge Optimization & Experiment Evaluation

## 1. Scenario Profit Sweep (`POST /api/nudge/optimize`)

The nudge optimizer evaluates candidate probability thresholds `0.00, 0.01, ..., 1.00` (101 steps) against saved calibrated predictions on the independent 5,000-session `threshold_validation` split (`backend/artifacts/{model}_validation.joblib`).

### Formula (`training._business_profit`)

$$\text{Estimated Profit} = \text{TP} \times (\text{OrderMargin} \times \text{RecoveryRate} - \text{NudgeCost}) - \text{FP} \times \text{NudgeCost}$$

Where:
- **$\text{TP}$ (True Positives):** Validation sessions with `calibrated_probability >= threshold` and `cart_abandoned == 1`.
- **$\text{FP}$ (False Positives):** Validation sessions with `calibrated_probability >= threshold` and `cart_abandoned == 0` (wasted nudge cost on customers who would have purchased anyway).
- **Defaults:** `nudge_cost = ₹30`, `recovered_order_margin = ₹80`, `recovery_rate = 0.10` (`10%`).

### Break-Even Behavior Note
With the default assumptions (`nudge_cost = ₹30`, `recovered_order_margin = ₹80`, `recovery_rate = 0.10`), the expected net value per true positive is:

$$₹80 \times 0.10 - ₹30 = ₹8 - ₹30 = -₹22$$

Because targeting even a true abandoner has negative expected margin at a 10% recovery rate with a ₹30 nudge on an ₹80 margin, the mathematically profit-maximizing threshold is `1.00` (`TP = 0, FP = 0, Estimated Profit = ₹0`). Raising the assumed recovery rate above the break-even ratio (`30 / 80 = 37.5%`) or lowering nudge cost / raising order margin makes selective targeting (`threshold < 1.00`) profitable in the scenario curve.

## 2. Explicit Causal Guardrails

- `NudgeOptimizationResponse` sets `"scenario_estimate": true`, `"actual_recovered_purchases": null`, and `"realized_profit": null`.
- `synthetic_nudge_response` in the CSV is **never** used to estimate recovery rates or profit.
- Every call persists a `NudgeScenario` row and a `ThresholdExperiment` row for auditability.

## 3. Randomized A/B Experiment Evaluator (`POST /experiments/nudges/evaluate`)

To measure true causal nudge uplift, `Nudges.tsx` and `POST /experiments/nudges/evaluate` provide a dedicated experiment calculator that enforces `"randomized_assignment": true` (`Literal[True]` in `ABTestRequest`):

1. Computes control conversion rate $p_c = \text{control\_purchases} / \text{control\_sessions}$ and treatment conversion rate $p_t = \text{treatment\_purchases} / \text{treatment\_sessions}$.
2. Computes absolute uplift $\Delta = p_t - p_c$, pooled-unpooled standard error:
   $$SE = \sqrt{\frac{p_c(1 - p_c)}{n_c} + \frac{p_t(1 - p_t)}{n_t}}$$
   z-score $z = \Delta / SE$, and approximate two-sided p-value using `math.erfc(|z| / sqrt(2))`.
3. Computes incremental profit:
   $$\text{Incremental Profit} = \Delta \times n_t \times \text{recovered\_order\_margin} - n_t \times \text{nudge\_cost}$$
4. Persists the experiment in `nudge_experiments` and logs `"randomized_nudge_experiment"` in `audit_logs`.
