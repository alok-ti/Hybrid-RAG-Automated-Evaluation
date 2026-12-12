"""Mode-aware confidence decisions loaded from dev-calibrated thresholds."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.core.enums import RetrievalMode
from app.core.errors import CalibrationError
from app.core.logging import get_logger
from app.retrieval.pipeline import RetrievalResult

LOGGER = get_logger(__name__)
DEFAULT_THRESHOLDS: dict[RetrievalMode, float] = {
    RetrievalMode.DENSE: 0.75,
    RetrievalMode.HYBRID: 0.75,
    RetrievalMode.HYBRID_RERANK: 0.5,
}
_SCORE_KINDS = {
    RetrievalMode.DENSE: "dense_cosine_similarity",
    RetrievalMode.HYBRID: "top_dense_cosine_similarity",
    RetrievalMode.HYBRID_RERANK: "reranker_probability",
}
GuardrailAction = Literal["allow", "refuse"]


@dataclass(frozen=True, slots=True)
class GuardrailDecision:
    """One confidence decision and the exact retrieval score it used."""

    mode: RetrievalMode
    action: GuardrailAction
    score: float | None
    threshold: float
    reason: str

    @property
    def allowed(self) -> bool:
        """Return whether the request may proceed to answer generation."""
        return self.action == "allow"


class GuardrailPolicy:
    """Choose allow/refuse thresholds by retrieval mode, never by RRF rank score."""

    def __init__(self, thresholds: dict[RetrievalMode, float]) -> None:
        if set(thresholds) != set(RetrievalMode):
            raise ValueError("guardrail thresholds must define every retrieval mode")
        validated: dict[RetrievalMode, float] = {}
        for mode, threshold in thresholds.items():
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, int | float)
                or not math.isfinite(float(threshold))
            ):
                raise ValueError(f"threshold for {mode.value} must be finite")
            converted = float(threshold)
            minimum, maximum = _score_bounds(mode)
            if not minimum <= converted <= maximum:
                raise ValueError(
                    f"threshold for {mode.value} must be between {minimum:g} and {maximum:g}"
                )
            validated[mode] = converted
        self.thresholds = validated

    @classmethod
    def defaults(cls) -> GuardrailPolicy:
        """Return conservative startup defaults without claiming calibration."""
        return cls(dict(DEFAULT_THRESHOLDS))

    @classmethod
    def from_file(cls, path: Path) -> GuardrailPolicy:
        """Load the per-mode thresholds produced by the dev-only calibrator.

        Only an absent file uses conservative defaults. A present but malformed
        artifact is a configuration error and fails closed rather than silently
        changing thresholds.
        """
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            LOGGER.warning(
                "guardrail_calibration_missing",
                stage="guardrail_startup",
                calibration_file=str(path),
                fallback="conservative_defaults",
            )
            return cls.defaults()
        except OSError as exc:
            LOGGER.exception(
                "guardrail_calibration_read_failed",
                stage="guardrail_startup",
                calibration_file=str(path),
                error_type=type(exc).__name__,
            )
            raise CalibrationError("Guardrail calibration file could not be read") from exc

        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
                raise ValueError("schema_version must be an integer")
            if payload["schema_version"] != 1:
                raise ValueError("unsupported calibration schema version")
            mode_payload = payload["modes"]
            if not isinstance(mode_payload, dict):
                raise ValueError("modes must be a JSON object")
            thresholds: dict[RetrievalMode, float] = {}
            for mode in RetrievalMode:
                entry = mode_payload[mode.value]
                if not isinstance(entry, dict):
                    raise ValueError(f"calibration entry for {mode.value} must be an object")
                score_kind = entry.get("score_kind")
                if score_kind != _SCORE_KINDS[mode]:
                    raise ValueError(f"calibration score kind for {mode.value} is invalid")
                thresholds[mode] = _finite_number(entry.get("threshold"), mode.value)
            policy = cls(thresholds)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.exception(
                "guardrail_calibration_invalid",
                stage="guardrail_startup",
                calibration_file=str(path),
                error_type=type(exc).__name__,
            )
            raise CalibrationError("Guardrail calibration file is invalid") from exc

        LOGGER.info(
            "guardrail_calibration_loaded",
            stage="guardrail_startup",
            calibration_file=str(path),
            modes=len(policy.thresholds),
        )
        return policy

    def decide(
        self,
        mode: RetrievalMode | str,
        retrieval_result: RetrievalResult,
    ) -> GuardrailDecision:
        """Apply the score appropriate to this mode and report it with the decision.

        Dense and hybrid decisions use cosine similarity. Hybrid uses a
        separate dense-only search result; the fused RRF score is never used as
        confidence. Hybrid-rerank uses the top reranker probability only.
        """
        try:
            selected_mode = RetrievalMode(mode)
        except (TypeError, ValueError) as exc:
            raise ValueError("unsupported guardrail retrieval mode") from exc
        if retrieval_result.mode is not selected_mode:
            raise ValueError("guardrail mode does not match the retrieval result")

        threshold = self.thresholds[selected_mode]
        score = _score_for_mode(selected_mode, retrieval_result)
        if score is None:
            return GuardrailDecision(
                mode=selected_mode,
                action="refuse",
                score=None,
                threshold=threshold,
                reason="confidence_score_missing",
            )
        if score >= threshold:
            return GuardrailDecision(
                mode=selected_mode,
                action="allow",
                score=score,
                threshold=threshold,
                reason="confidence_threshold_met",
            )
        return GuardrailDecision(
            mode=selected_mode,
            action="refuse",
            score=score,
            threshold=threshold,
            reason="confidence_below_threshold",
        )


def _score_for_mode(mode: RetrievalMode, result: RetrievalResult) -> float | None:
    """Extract one validated confidence score without confusing it with rank."""
    if mode is RetrievalMode.HYBRID_RERANK:
        if not result.chunks:
            return None
        return _validated_score(
            result.chunks[0].probability_score,
            mode,
            minimum=0.0,
            maximum=1.0,
        )
    if mode is RetrievalMode.DENSE:
        score = result.top_dense_score
        if score is None and result.chunks:
            score = result.chunks[0].hit.score
        return _validated_score(score, mode, minimum=-1.0, maximum=1.0)
    return _validated_score(result.top_dense_score, mode, minimum=-1.0, maximum=1.0)


def _validated_score(
    score: object,
    mode: RetrievalMode,
    *,
    minimum: float,
    maximum: float,
) -> float | None:
    """Reject missing, non-finite, or out-of-range confidence values."""
    if score is None:
        return None
    if (
        isinstance(score, bool)
        or not isinstance(score, int | float)
        or not math.isfinite(float(score))
        or not minimum <= float(score) <= maximum
    ):
        LOGGER.error(
            "guardrail_confidence_score_invalid",
            stage="guardrail_decision",
            mode=mode.value,
        )
        return None
    return float(score)


def _finite_number(value: object, mode: str) -> float:
    """Parse one finite threshold from calibration JSON."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"threshold for {mode} must be a number")
    threshold = float(value)
    if not math.isfinite(threshold):
        raise ValueError(f"threshold for {mode} must be finite")
    return threshold


def _score_bounds(mode: RetrievalMode) -> tuple[float, float]:
    """Return the supported confidence domain for one retrieval mode."""
    return (0.0, 1.0) if mode is RetrievalMode.HYBRID_RERANK else (-1.0, 1.0)
