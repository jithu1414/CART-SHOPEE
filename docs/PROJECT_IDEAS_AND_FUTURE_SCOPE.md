# Project Ideas and Future Scope

> **Scope Clarification:** Every item listed below is a **proposed future enhancement** and is **not currently implemented**, unless explicitly noted where a minimal foundational hook already exists in the codebase.

## 1. Real-Time Cart Abandonment Monitoring *(Proposed)*

- **Proposed Capability:** Stream live clickstream events (cart additions, checkout dwell time, payment retries, exit intent) via Kafka/Redis Streams or WebSockets to score sessions in real time before the shopper leaves the checkout page.
- **Current Baseline:** Inference currently operates synchronously on single-session HTTP POST requests (`POST /api/predict`) submitted from the simulator UI.

## 2. Customer Segmentation *(Proposed)*

- **Proposed Capability:** Unsupervised clustering (e.g., RFM scoring, k-means, or HDBSCAN on behavioral and basket embeddings) to group sessions into actionable personas (high-value hesitant buyers, coupon hunters, mobile window-shoppers) and track cohort migration over time.
- **Current Baseline:** Descriptive breakdown tables by `visitor_type`, `product_category`, `device_type`, `traffic_source`, and `state` exist in `Analytics.tsx` and `CustomerInsights.tsx`.

## 3. Advanced Recommendation Systems *(Proposed)*

- **Proposed Capability:** Cross-sell and basket-completion recommenders (collaborative filtering, session-based sequential models, or vector similarity) suggesting complementary items or bundle alternatives when stock is unavailable (`stock_available = 0`).
- **Current Baseline:** None implemented.

## 4. AI-Powered Recovery Recommendations *(Proposed)*

- **Proposed Capability:** Causal uplift modeling (T-Learner, X-Learner, or Causal Forests) predicting Conditional Average Treatment Effect (CATE) to match *Persuadables* with the optimal nudge type (free shipping vs. flat discount vs. stock alert) rather than targeting high abandonment risk indiscriminately.
- **Current Baseline:** Current classifiers predict raw abandonment risk only (`P(cart_abandoned = 1 | x)`), and the UI explicitly warns that abandonment risk does not equal nudge responsiveness.

## 5. A/B Testing for Nudge Effectiveness *(Proposed Automated Orchestration)*

- **Proposed Capability:** End-to-end experiment management with deterministic user-level hash bucketing, sequential/Bayesian stopping rules, multi-armed bandit allocation, guardrails for margin erosion, and automated ingestion of treatment vs. control outcomes.
- **Current Baseline:** A manual aggregate two-proportion z-test calculator (`POST /experiments/nudges/evaluate`) exists in `Nudges.tsx` requiring user-supplied summary counts and explicit confirmation of `randomized_assignment: true`.

## 6. Real Campaign Response Measurement *(Proposed)*

- **Proposed Capability:** Closed-loop attribution pipelines linking dispatched nudges (email, WhatsApp, push, in-app banners) to downstream checkout completions, incremental revenue, return rates, and net margin.
- **Current Baseline:** Not implemented (`actual_recovered_purchases` and `realized_profit` always return `null`; `synthetic_nudge_response` is a static generated placeholder).

## 7. Advanced Model Monitoring *(Proposed)*

- **Proposed Capability:** Automated scheduled drift detection (PSI, KS test, Wasserstein distance, prediction-score shift), ground-truth delayed label matching for live precision/PR-AUC degradation alerts, Slack/email alerting, and automated retraining triggers with shadow/canary deployment.
- **Current Baseline:** `GET /api/monitoring/status` computes exploratory PSI over the latest `<= 1,000` persisted simulator inputs (`>= 30` required) against the training baseline.

## 8. Additional Predictive Analytics *(Proposed)*

- **Proposed Capability:** Multi-task or downstream models predicting expected order value (LTV), coupon elasticity, payment-gateway failure probability, and delivery-fee sensitivity.
- **Current Baseline:** Single binary target (`cart_abandoned`) only.

## 9. AI Agent Integration *(Proposed)*

- **Proposed Capability:** Conversational analytics assistant (LLM + tool-calling over FastAPI endpoints/SQL views) allowing merchandisers to ask natural-language questions (*"Why did Mobile abandonment spike last month?"*), run what-if simulations, and draft experiment briefs.
- **Current Baseline:** Not implemented.

## 10. Business Intelligence Reports *(Proposed)*

- **Proposed Capability:** Scheduled PDF/Excel executive briefings, cohort retention heatmaps, margin-at-risk waterfalls, and BI warehouse connectors (BigQuery/Snowflake/Looker/Power BI).
- **Current Baseline:** On-demand JSON EDA export (`GET /api/eda/report`) is available.
