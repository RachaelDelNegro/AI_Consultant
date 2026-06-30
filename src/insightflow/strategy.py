"""Transparent, non-causal retention strategy decision support."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from .explainability import CustomerExplanation, FeatureContribution


NON_GUARANTEE = (
    "This recommendation is a hypothesis for testing and is not guaranteed to reduce churn."
)
PROTECTED_OR_NON_ACTIONABLE = {"age", "gender", "sex", "race", "ethnicity", "customer_id"}


@dataclass(frozen=True)
class ScenarioAssumption:
    """A structured scenario input reserved for the Milestone 6 simulator."""

    feature: str
    current_value: Any
    proposed_value: Any
    operational_action: str
    assumption: str


@dataclass(frozen=True)
class StrategyRecommendation:
    strategy_id: str
    rank: int
    title: str
    category: str
    rationale: str
    intervention_hypothesis: str
    expected_business_benefit: str
    drawbacks: tuple[str, ...]
    implementation_difficulty: str
    confidence_level: str
    confidence_score: float
    confidence_basis: str
    related_features: tuple[str, ...]
    scenario_assumptions: tuple[ScenarioAssumption, ...]
    ranking_score: float
    non_guarantee: str = NON_GUARANTEE


@dataclass(frozen=True)
class StrategyAdvice:
    customer_id: str
    model_name: str
    model_score: float
    score_band: str
    observations: tuple[str, ...]
    intervention_hypotheses: tuple[str, ...]
    recommendations: tuple[StrategyRecommendation, ...]
    responsible_ai_notes: tuple[str, ...]


def _number(value: Any) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _score_band(probability: float) -> str:
    if probability >= 0.70:
        return "High model-score band"
    if probability >= 0.40:
        return "Elevated model-score band"
    return "Lower model-score band"


def _confidence(
    *,
    condition_strength: float,
    driver: FeatureContribution | None,
    reliability_concerns: bool,
) -> tuple[float, str, str]:
    score = 0.35 + 0.25 * condition_strength
    evidence: list[str] = []
    if driver is not None and driver.contribution > 0:
        score += min(abs(driver.contribution), 3.0) / 3.0 * 0.25
        evidence.append("an upward model contribution")
    else:
        evidence.append("business context only")
    if reliability_concerns:
        score = min(score, 0.65)
        evidence.append("capped because model reliability concerns are active")
    score = max(0.0, min(score, 1.0))
    level = "High" if score >= 0.75 else "Moderate" if score >= 0.50 else "Low"
    basis = (
        f"{level} rule-match confidence based on " + " and ".join(evidence) + ". "
        "This is not confidence in the intervention's causal effect."
    )
    return score, level, basis


def _candidate(
    *,
    strategy_id: str,
    title: str,
    category: str,
    rationale: str,
    hypothesis: str,
    benefit: str,
    drawbacks: tuple[str, ...],
    difficulty: str,
    related_features: tuple[str, ...],
    scenario_assumptions: tuple[ScenarioAssumption, ...],
    base_priority: float,
    model_score: float,
    condition_strength: float,
    driver: FeatureContribution | None,
    reliability_concerns: bool,
) -> StrategyRecommendation:
    confidence_score, confidence_level, confidence_basis = _confidence(
        condition_strength=condition_strength,
        driver=driver,
        reliability_concerns=reliability_concerns,
    )
    driver_bonus = min(abs(driver.contribution), 5.0) * 2 if driver else 0.0
    ranking_score = base_priority + 10 * model_score + driver_bonus + 5 * condition_strength
    return StrategyRecommendation(
        strategy_id=strategy_id,
        rank=0,
        title=title,
        category=category,
        rationale=rationale,
        intervention_hypothesis=hypothesis,
        expected_business_benefit=benefit,
        drawbacks=drawbacks,
        implementation_difficulty=difficulty,
        confidence_level=confidence_level,
        confidence_score=confidence_score,
        confidence_basis=confidence_basis,
        related_features=related_features,
        scenario_assumptions=scenario_assumptions,
        ranking_score=ranking_score,
    )


def _feature_observation(driver: FeatureContribution) -> str:
    direction = "upward" if driver.contribution >= 0 else "downward"
    return (
        f"{driver.display_name} ({driver.customer_value}) is a {direction} model signal for this "
        "customer; this describes the prediction, not a cause of churn."
    )


def generate_strategy_advice(
    customer: pd.Series,
    explanation: CustomerExplanation,
    *,
    customer_id: str,
    reliability_concerns: bool,
    max_recommendations: int = 4,
) -> StrategyAdvice:
    """Generate deterministic, ranked strategies from model signals and business context."""

    if max_recommendations < 3:
        raise ValueError("The advisor must present at least three ranked strategies.")
    contribution_map = {item.feature: item for item in explanation.contributions}
    probability = explanation.probability
    candidates: list[StrategyRecommendation] = []

    payment_delay = _number(customer.get("payment_delay"))
    payment_driver = contribution_map.get("payment_delay")
    if payment_delay is not None and (payment_delay >= 14 or (payment_driver and payment_driver.contribution > 0)):
        proposed = max(0, int(round(payment_delay - 7)))
        strength = min(payment_delay / 30, 1.0)
        candidates.append(
            _candidate(
                strategy_id="payment_friction",
                title="Test payment-friction reduction",
                category="Billing experience",
                rationale=(
                    f"Payment Delay is {payment_delay:g} and appears as "
                    f"{'an upward model signal' if payment_driver and payment_driver.contribution > 0 else 'relevant business context'}."
                ),
                hypothesis=(
                    "If future payment friction can be reduced through timely reminders or flexible "
                    "resolution, the customer may be easier to retain; this effect is unproven here."
                ),
                benefit="May reduce avoidable billing friction and preserve recurring revenue if the hypothesis is valid.",
                drawbacks=(
                    "Payment flexibility can create administrative cost or inconsistent treatment.",
                    "Frequent reminders may feel intrusive without communication preferences.",
                ),
                difficulty="Medium",
                related_features=("payment_delay",),
                scenario_assumptions=(
                    ScenarioAssumption(
                        "payment_delay",
                        customer.get("payment_delay"),
                        proposed,
                        "Offer consent-aware reminders or an approved payment-resolution pathway.",
                        "The simulator will model a future state with fewer delay days; the operational action does not directly set this historical field.",
                    ),
                ),
                base_priority=86,
                model_score=probability,
                condition_strength=strength,
                driver=payment_driver,
                reliability_concerns=reliability_concerns,
            )
        )

    support_calls = _number(customer.get("support_calls"))
    support_driver = contribution_map.get("support_calls")
    if support_calls is not None and (support_calls >= 4 or (support_driver and support_driver.contribution > 0)):
        proposed = max(0, int(round(support_calls - 2)))
        candidates.append(
            _candidate(
                strategy_id="service_recovery",
                title="Conduct proactive service recovery",
                category="Customer support",
                rationale=(
                    f"The customer has {support_calls:g} support calls, which may indicate unresolved "
                    "service friction; the model signal is associative."
                ),
                hypothesis=(
                    "If recurring support needs are resolved at their root, future service burden and "
                    "customer frustration may decline; this requires operational validation."
                ),
                benefit="May improve experience consistency and reduce repeat support demand.",
                drawbacks=(
                    "High-touch outreach consumes specialist capacity.",
                    "Unsolicited contact can frustrate customers if prior issues are already resolved.",
                ),
                difficulty="Medium",
                related_features=("support_calls",),
                scenario_assumptions=(
                    ScenarioAssumption(
                        "support_calls",
                        customer.get("support_calls"),
                        proposed,
                        "Assign a human review of recent cases and close unresolved root causes.",
                        "The simulator will treat fewer future calls as a service-outcome scenario, not as an action that rewrites call history.",
                    ),
                ),
                base_priority=82,
                model_score=probability,
                condition_strength=min(support_calls / 10, 1.0),
                driver=support_driver,
                reliability_concerns=reliability_concerns,
            )
        )

    contract = str(customer.get("contract_length", "")).strip()
    contract_driver = contribution_map.get("contract_length")
    if contract.lower() == "monthly":
        candidates.append(
            _candidate(
                strategy_id="contract_value_review",
                title="Test an optional longer-term value proposition",
                category="Contract experience",
                rationale=(
                    "Monthly Contract Length is a strong model signal in this dataset, but it is also "
                    "a known synthetic-rule risk and should not be treated as causal."
                ),
                hypothesis=(
                    "A clearly optional longer-term plan with genuine customer value may improve "
                    "continuity for some customers; forced lock-in could have the opposite effect."
                ),
                benefit="May improve revenue visibility and continuity when the offer matches customer preferences.",
                drawbacks=(
                    "Discounting can reduce margin.",
                    "Pressure to extend a contract can undermine trust or create unfair lock-in.",
                ),
                difficulty="Medium",
                related_features=("contract_length",),
                scenario_assumptions=(
                    ScenarioAssumption(
                        "contract_length",
                        customer.get("contract_length"),
                        "Quarterly",
                        "Present a voluntary quarterly option with transparent terms and easy refusal.",
                        "The simulator will compare a quarterly contract state; acceptance and retention effects are unknown.",
                    ),
                ),
                base_priority=78,
                model_score=probability,
                condition_strength=1.0,
                driver=contract_driver,
                reliability_concerns=reliability_concerns,
            )
        )

    usage = _number(customer.get("usage_frequency"))
    usage_driver = contribution_map.get("usage_frequency")
    if usage is not None and (usage <= 10 or (usage_driver and usage_driver.contribution > 0)):
        proposed = min(30, int(round(usage + 5)))
        candidates.append(
            _candidate(
                strategy_id="engagement_support",
                title="Test a value-led re-engagement journey",
                category="Product engagement",
                rationale=f"Usage Frequency is {usage:g}, suggesting an opportunity to review product value realization.",
                hypothesis=(
                    "Relevant education or onboarding may help some customers obtain more value, but "
                    "higher usage itself has not been shown to cause retention."
                ),
                benefit="May improve product adoption and reveal unmet needs or usability barriers.",
                drawbacks=(
                    "Messages may create fatigue if they are generic or too frequent.",
                    "Engagement programs require content and channel coordination.",
                ),
                difficulty="Low",
                related_features=("usage_frequency",),
                scenario_assumptions=(
                    ScenarioAssumption(
                        "usage_frequency",
                        customer.get("usage_frequency"),
                        proposed,
                        "Offer preference-aware education tied to demonstrated customer needs.",
                        "The simulator will model a higher future usage state, not assume outreach can directly create usage.",
                    ),
                ),
                base_priority=70,
                model_score=probability,
                condition_strength=min(max((15 - usage) / 15, 0), 1.0),
                driver=usage_driver,
                reliability_concerns=reliability_concerns,
            )
        )

    last_interaction = _number(customer.get("last_interaction"))
    interaction_driver = contribution_map.get("last_interaction")
    if last_interaction is not None and last_interaction >= 15:
        candidates.append(
            _candidate(
                strategy_id="consent_aware_outreach",
                title="Schedule consent-aware customer outreach",
                category="Relationship management",
                rationale=(
                    f"Last Interaction is {last_interaction:g}; the field's time semantics remain "
                    "unverified, so this is a low-confidence operational hypothesis."
                ),
                hypothesis=(
                    "A timely, relevant check-in may uncover unresolved needs, but outreach frequency "
                    "has not been established as a retention cause."
                ),
                benefit="May surface service needs before they become more costly or visible in complaints.",
                drawbacks=(
                    "Outreach can be intrusive without consent and channel preferences.",
                    "Manual follow-up requires customer-success capacity.",
                ),
                difficulty="Low",
                related_features=("last_interaction",),
                scenario_assumptions=(
                    ScenarioAssumption(
                        "last_interaction",
                        customer.get("last_interaction"),
                        max(1, int(round(last_interaction - 7))),
                        "Offer a relevant check-in using the customer's permitted channel.",
                        "The simulator assumes Last Interaction measures elapsed time; this definition must be confirmed first.",
                    ),
                ),
                base_priority=62,
                model_score=probability,
                condition_strength=min(last_interaction / 30, 1.0),
                driver=interaction_driver,
                reliability_concerns=reliability_concerns,
            )
        )

    if probability >= 0.40:
        candidates.append(
            _candidate(
                strategy_id="human_retention_review",
                title="Use a human-led retention review",
                category="Decision governance",
                rationale=(
                    f"The customer is in the {_score_band(probability).lower()}, while model drift, "
                    "calibration, and synthetic-rule risks limit automated decisions."
                ),
                hypothesis=(
                    "A trained reviewer may identify context the model cannot observe and decide that "
                    "no intervention is appropriate."
                ),
                benefit="May reduce inappropriate automated outreach and improve contextual decision quality.",
                drawbacks=(
                    "Human review increases cost and turnaround time.",
                    "Reviewer decisions require consistency checks and documentation.",
                ),
                difficulty="Medium",
                related_features=(),
                scenario_assumptions=(),
                base_priority=66,
                model_score=probability,
                condition_strength=0.6,
                driver=None,
                reliability_concerns=reliability_concerns,
            )
        )

    fallback_definitions = [
        (
            "experience_checkin",
            "Offer a low-pressure experience check-in",
            "Customer research",
            "The available model signals may miss qualitative experience or preference context.",
            "A voluntary feedback request may reveal unmet needs without presuming the customer will churn.",
            "May improve customer understanding and identify service themes.",
            ("Response rates may be low.", "Poorly timed surveys can create fatigue."),
            "Low",
            45,
        ),
        (
            "monitor_signals",
            "Monitor future service signals with guardrails",
            "Risk monitoring",
            "A single unreliable score should not trigger an aggressive intervention.",
            "Reviewing new behavioral evidence over time may support a better-informed decision.",
            "May avoid unnecessary incentives while preserving an escalation path.",
            ("Waiting may delay support for a customer with a genuine need.", "Monitoring requires clear retention and privacy controls."),
            "Low",
            42,
        ),
        (
            "controlled_pilot",
            "Validate the intervention in a controlled pilot",
            "Measurement",
            "The current model and SHAP evidence are associative and cannot estimate intervention effects.",
            "A randomized or carefully designed pilot may estimate whether the proposed action changes outcomes.",
            "May generate credible evidence before a costly portfolio-wide rollout.",
            ("Experiments require governance, sample size, and time.", "Unequal treatment during testing requires ethical review."),
            "High",
            40,
        ),
    ]
    existing = {item.strategy_id for item in candidates}
    for strategy_id, title, category, rationale, hypothesis, benefit, drawbacks, difficulty, priority in fallback_definitions:
        if len(candidates) >= max_recommendations or strategy_id in existing:
            continue
        candidates.append(
            _candidate(
                strategy_id=strategy_id,
                title=title,
                category=category,
                rationale=rationale,
                hypothesis=hypothesis,
                benefit=benefit,
                drawbacks=drawbacks,
                difficulty=difficulty,
                related_features=(),
                scenario_assumptions=(),
                base_priority=priority,
                model_score=probability,
                condition_strength=0.3,
                driver=None,
                reliability_concerns=reliability_concerns,
            )
        )

    ranked = sorted(candidates, key=lambda item: (-item.ranking_score, item.strategy_id))[
        :max_recommendations
    ]
    ranked = [replace(item, rank=index) for index, item in enumerate(ranked, start=1)]
    for recommendation in ranked:
        prohibited = {
            scenario.feature
            for scenario in recommendation.scenario_assumptions
            if scenario.feature in PROTECTED_OR_NON_ACTIONABLE
        }
        if prohibited:
            raise ValueError("Recommendations cannot modify protected or identifying fields.")

    observations = [
        f"The {explanation.model_name} produced a {probability:.1%} churn score, placing this customer "
        f"in the {_score_band(probability).lower()}."
    ]
    observations.extend(_feature_observation(item) for item in explanation.contributions[:3])
    for feature, label in (
        ("subscription_type", "Subscription Type"),
        ("contract_length", "Contract Length"),
    ):
        if feature in customer and not pd.isna(customer[feature]):
            observations.append(f"Business context: {label} is {customer[feature]}.")

    hypotheses = tuple(dict.fromkeys(item.intervention_hypothesis for item in ranked))
    responsible_ai_notes = (
        "Recommendations combine model associations with transparent business rules; they do not estimate treatment effects.",
        "Age, Gender, and Customer ID are excluded from recommendation rules and simulator-ready assumptions.",
        "External drift, poor calibration, and synthetic training patterns require human review before outreach.",
        "Intervention outcomes should be measured through governed pilots, with opt-out and communication-preference controls.",
        "Do not withhold service, impose contract lock-in, or vary treatment solely because of a model score.",
    )
    return StrategyAdvice(
        customer_id=str(customer_id),
        model_name=explanation.model_name,
        model_score=probability,
        score_band=_score_band(probability),
        observations=tuple(observations),
        intervention_hypotheses=hypotheses,
        recommendations=tuple(ranked),
        responsible_ai_notes=responsible_ai_notes,
    )
