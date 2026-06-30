"""Validated what-if scenarios connecting model explanations and strategy advice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .explainability import CustomerExplanation, ExplanationEngine, explain_customer
from .schema import SchemaMapping
from .strategy import StrategyAdvice, StrategyRecommendation, generate_strategy_advice


ACTIONABLE_FEATURES = (
    "payment_delay",
    "support_calls",
    "usage_frequency",
    "total_spend",
    "last_interaction",
    "subscription_type",
    "contract_length",
)
HISTORICAL_OR_EXPERIENCE_FEATURES = {
    "payment_delay",
    "support_calls",
    "usage_frequency",
    "total_spend",
    "last_interaction",
}
EXPLICITLY_PROHIBITED = {
    "age",
    "gender",
    "sex",
    "race",
    "ethnicity",
    "customer_id",
    "customerid",
    "churn",
    "target",
}


@dataclass(frozen=True)
class NumericConstraint:
    minimum: float
    maximum: float
    step: float
    integer_like: bool


@dataclass(frozen=True)
class ScenarioConstraints:
    actionable_features: tuple[str, ...]
    numeric: dict[str, NumericConstraint]
    categorical: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class CustomerDecisionState:
    customer: pd.DataFrame
    explanation: CustomerExplanation
    advice: StrategyAdvice


@dataclass(frozen=True)
class AppliedScenarioChange:
    feature: str
    current_value: Any
    scenario_value: Any
    interpretation: str


@dataclass(frozen=True)
class DriverShift:
    feature: str
    display_name: str
    current_contribution: float
    scenario_contribution: float
    contribution_change: float


@dataclass(frozen=True)
class StrategyShift:
    added_strategy_ids: tuple[str, ...]
    removed_strategy_ids: tuple[str, ...]
    rank_changes: tuple[str, ...]


@dataclass(frozen=True)
class WhatIfResult:
    current: CustomerDecisionState
    scenario: CustomerDecisionState
    changes: tuple[AppliedScenarioChange, ...]
    probability_change: float
    driver_shifts: tuple[DriverShift, ...]
    strategy_shift: StrategyShift
    warnings: tuple[str, ...]


def build_scenario_constraints(
    reference_data: pd.DataFrame,
    schema: SchemaMapping,
) -> ScenarioConstraints:
    """Limit editable fields to approved model inputs and observed training support."""

    prohibited = EXPLICITLY_PROHIBITED | {schema.target} | set(schema.protected_attributes)
    if schema.id_column:
        prohibited.add(schema.id_column)
    actionable = tuple(
        feature
        for feature in ACTIONABLE_FEATURES
        if feature in schema.features and feature in reference_data and feature not in prohibited
    )
    numeric: dict[str, NumericConstraint] = {}
    categorical: dict[str, tuple[str, ...]] = {}
    for feature in actionable:
        if feature in schema.numeric_features:
            values = pd.to_numeric(reference_data[feature], errors="coerce").dropna()
            if values.empty:
                continue
            minimum = float(values.min())
            maximum = float(values.max())
            integer_like = bool(np.allclose(values.to_numpy(), np.round(values.to_numpy())))
            step = 1.0 if integer_like else max(round((maximum - minimum) / 100, 2), 0.01)
            numeric[feature] = NumericConstraint(minimum, maximum, step, integer_like)
        elif feature in schema.categorical_features:
            options = tuple(sorted(reference_data[feature].dropna().astype(str).unique()))
            if options:
                categorical[feature] = options
    supported = tuple(feature for feature in actionable if feature in numeric or feature in categorical)
    return ScenarioConstraints(supported, numeric, categorical)


def validate_scenario_changes(
    changes: Mapping[str, Any],
    constraints: ScenarioConstraints,
    schema: SchemaMapping,
) -> dict[str, Any]:
    """Validate field permissions, numeric bounds, and categorical support."""

    validated: dict[str, Any] = {}
    prohibited = EXPLICITLY_PROHIBITED | {schema.target} | set(schema.protected_attributes)
    if schema.id_column:
        prohibited.add(schema.id_column)
    for feature, value in changes.items():
        if feature in prohibited:
            raise ValueError(f"'{feature}' is prohibited from what-if editing.")
        if feature not in constraints.actionable_features:
            raise ValueError(f"'{feature}' is not an approved actionable scenario feature.")
        if feature in constraints.numeric:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"'{feature}' requires a numeric scenario value.") from exc
            if not np.isfinite(numeric_value):
                raise ValueError(f"'{feature}' requires a finite scenario value.")
            constraint = constraints.numeric[feature]
            if numeric_value < constraint.minimum or numeric_value > constraint.maximum:
                raise ValueError(
                    f"'{feature}' must remain within observed training support "
                    f"[{constraint.minimum:g}, {constraint.maximum:g}]."
                )
            validated[feature] = int(round(numeric_value)) if constraint.integer_like else numeric_value
        else:
            text_value = str(value)
            options = constraints.categorical[feature]
            if text_value not in options:
                raise ValueError(
                    f"'{feature}' must use an observed category: {', '.join(options)}."
                )
            validated[feature] = text_value
    return validated


def apply_scenario(
    customer: pd.DataFrame,
    changes: Mapping[str, Any],
    constraints: ScenarioConstraints,
    schema: SchemaMapping,
) -> pd.DataFrame:
    """Return a changed copy; never mutate the current customer row."""

    if len(customer) != 1:
        raise ValueError("What-if simulation requires exactly one customer row.")
    validated = validate_scenario_changes(changes, constraints, schema)
    scenario = customer.copy(deep=True)
    for feature, value in validated.items():
        scenario.loc[scenario.index[0], feature] = value
    return scenario


def scenario_changes_from_recommendation(
    recommendation: StrategyRecommendation,
) -> dict[str, Any]:
    """Extract the structured future-state assumptions prepared in Milestone 5."""

    changes: dict[str, Any] = {}
    for assumption in recommendation.scenario_assumptions:
        if assumption.feature in changes:
            raise ValueError(f"Duplicate scenario assumption for '{assumption.feature}'.")
        changes[assumption.feature] = assumption.proposed_value
    return changes


def evaluate_customer_state(
    customer: pd.DataFrame,
    engine: ExplanationEngine,
    schema: SchemaMapping,
    *,
    customer_id: str,
    reliability_concerns: bool,
) -> CustomerDecisionState:
    explanation = explain_customer(engine, customer, schema, top_n=len(schema.features))
    advice = generate_strategy_advice(
        customer.iloc[0],
        explanation,
        customer_id=customer_id,
        reliability_concerns=reliability_concerns,
    )
    return CustomerDecisionState(customer.copy(deep=True), explanation, advice)


def _driver_shifts(
    current: CustomerExplanation,
    scenario: CustomerExplanation,
) -> tuple[DriverShift, ...]:
    current_map = {item.feature: item for item in current.contributions}
    scenario_map = {item.feature: item for item in scenario.contributions}
    shifts = []
    for feature in sorted(current_map.keys() | scenario_map.keys()):
        current_item = current_map.get(feature)
        scenario_item = scenario_map.get(feature)
        current_value = current_item.contribution if current_item else 0.0
        scenario_value = scenario_item.contribution if scenario_item else 0.0
        shifts.append(
            DriverShift(
                feature=feature,
                display_name=(current_item or scenario_item).display_name,
                current_contribution=float(current_value),
                scenario_contribution=float(scenario_value),
                contribution_change=float(scenario_value - current_value),
            )
        )
    shifts.sort(
        key=lambda item: max(abs(item.current_contribution), abs(item.scenario_contribution)),
        reverse=True,
    )
    return tuple(shifts)


def _strategy_shift(current: StrategyAdvice, scenario: StrategyAdvice) -> StrategyShift:
    current_ranks = {item.strategy_id: item.rank for item in current.recommendations}
    scenario_ranks = {item.strategy_id: item.rank for item in scenario.recommendations}
    added = tuple(item.strategy_id for item in scenario.recommendations if item.strategy_id not in current_ranks)
    removed = tuple(item.strategy_id for item in current.recommendations if item.strategy_id not in scenario_ranks)
    rank_changes = tuple(
        f"{strategy_id}: #{current_ranks[strategy_id]} → #{scenario_ranks[strategy_id]}"
        for strategy_id in current_ranks.keys() & scenario_ranks.keys()
        if current_ranks[strategy_id] != scenario_ranks[strategy_id]
    )
    return StrategyShift(added, removed, rank_changes)


def run_what_if(
    customer: pd.DataFrame,
    changes: Mapping[str, Any],
    engine: ExplanationEngine,
    schema: SchemaMapping,
    constraints: ScenarioConstraints,
    *,
    customer_id: str,
    reliability_concerns: bool,
    current_state: CustomerDecisionState | None = None,
) -> WhatIfResult:
    """Re-evaluate probability, explanations, and strategies for a validated scenario."""

    validated = validate_scenario_changes(changes, constraints, schema)
    current = current_state or evaluate_customer_state(
        customer,
        engine,
        schema,
        customer_id=customer_id,
        reliability_concerns=reliability_concerns,
    )
    scenario_customer = apply_scenario(customer, validated, constraints, schema)
    scenario = evaluate_customer_state(
        scenario_customer,
        engine,
        schema,
        customer_id=customer_id,
        reliability_concerns=reliability_concerns,
    )

    applied_changes = []
    for feature, value in validated.items():
        if feature in HISTORICAL_OR_EXPERIENCE_FEATURES:
            interpretation = (
                "Projected future customer-experience state; this does not rewrite historical records "
                "or assert that an intervention can directly set the value."
            )
        else:
            interpretation = (
                "Hypothetical future commercial state, subject to customer choice and operational eligibility."
            )
        applied_changes.append(
            AppliedScenarioChange(feature, customer.iloc[0][feature], value, interpretation)
        )

    warnings = [
        "Scenario results show model sensitivity to assumed inputs, not the causal effect of an intervention."
    ]
    if reliability_concerns:
        warnings.append(
            "Model reliability warnings are active; probability levels and scenario differences are not validated real-world risk estimates."
        )
    changed_historical = sorted(set(validated) & HISTORICAL_OR_EXPERIENCE_FEATURES)
    if changed_historical:
        warnings.append(
            "Historical or experience measures are interpreted as projected future states: "
            + ", ".join(changed_historical)
            + "."
        )
    if not validated:
        warnings.append("No actionable values differ from the current state.")

    return WhatIfResult(
        current=current,
        scenario=scenario,
        changes=tuple(applied_changes),
        probability_change=float(
            scenario.explanation.probability - current.explanation.probability
        ),
        driver_shifts=_driver_shifts(current.explanation, scenario.explanation),
        strategy_shift=_strategy_shift(current.advice, scenario.advice),
        warnings=tuple(warnings),
    )
