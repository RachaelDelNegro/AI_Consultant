# InsightFlow

Responsible AI Consultant for Customer Churn Strategy.

Churn prediction
1. Reasoning layer
2. Strategy tradeoff analysis
3. What-if simulator
4. AI ethics + bias audit

Core user flow
- User uploads a customer dataset.
- App predicts churn risk.
- App explains key churn drivers.
- App audits fairness across sensitive or business-relevant groups.
- App recommends strategies.
- User tests “what-if” scenarios.
- App generates a consultant-style report.

## Current milestones: complete workflow through Executive Consulting Report

Milestone 1 provides CSV upload, explicit schema mapping, deterministic cleaning,
data-quality validation, train/test drift diagnostics, a Streamlit dataset-health
dashboard, and a reusable sklearn preprocessing pipeline.

Milestone 2 adds a regularized logistic regression baseline, histogram gradient
boosting challenger, three-fold out-of-fold validation, external benchmark
evaluation, calibration diagnostics, threshold tradeoffs, reliability warnings,
and lightweight model cards. Model training starts explicitly from the Model
Performance page after data validation.

Milestone 3 adds source-level global SHAP importance, signed customer-level
drivers, business-language interpretations, cross-model stability notes, and a
Customer Insights page. Explanations are explicitly associative rather than
causal, and external probabilities retain the calibration warning from
Milestone 2.

Milestone 4 adds protected-attribute screening for Age and Gender, separate
commercial-segment analysis for Subscription Type and Contract Length,
group-level error and calibration metrics, configurable disparity flags, age
banding, small-group warnings, and a cautious Responsible AI Review summary.

Milestone 5 adds a transparent AI Strategy Advisor that separates model
observations, intervention hypotheses, and ranked business recommendations.
Recommendations include benefits, drawbacks, difficulty, rule-match confidence,
non-causal safeguards, and structured scenario assumptions reserved for the
future What-If simulator.

Milestone 6 adds a validated What-If Simulator linked to Advisor presets. It
restricts edits to approved actionable model inputs, preserves an immutable
current state, recalculates probability and SHAP drivers, refreshes strategy
rankings, and labels every comparison as model sensitivity rather than causal
intervention impact.

Milestone 7 adds a thirteen-section Executive Consulting Report that integrates
the current validation, modeling, explainability, fairness, strategy, and
scenario evidence. It applies an explicit deployment-readiness gate, includes a
plain-language model card, preserves non-causal and non-discrimination caveats,
and generates a standalone downloadable HTML report.

### Run the app

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

The app accepts a required training CSV and an optional test CSV. The bundled
project datasets can also be selected from the sidebar.

### Run tests

The suite uses the standard library runner and is also pytest-compatible:

```bash
python3 -m unittest discover -s tests -v
```

Or, after installing `requirements-dev.txt`:

```bash
python3 -m pytest
```
