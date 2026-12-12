"""Mode-specific confidence scoring and calibration-loading tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.enums import RetrievalMode
from app.core.errors import CalibrationError
from app.evaluation.metrics import SourceSpan
from app.generation.guardrails import GuardrailDecision, GuardrailPolicy
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.pipeline import PipelineChunk, RetrievalResult

SCORE_KINDS = {
    RetrievalMode.DENSE: "dense_cosine_similarity",
    RetrievalMode.HYBRID: "top_dense_cosine_similarity",
    RetrievalMode.HYBRID_RERANK: "reranker_probability",
}


def _result(
    mode: RetrievalMode,
    *,
    rank_score: float,
    dense_score: float | None,
    probability: float | None = None,
) -> RetrievalResult:
    hit = DenseSearchHit(
        point_id="point-1",
        score=rank_score,
        repo_id="repo-id",
        commit_sha="a" * 40,
        span=SourceSpan("src/auth.py", 1, 3),
        text="def authenticate(): return True",
    )
    chunk = PipelineChunk(
        hit=hit,
        score=probability if probability is not None else rank_score,
        raw_score=rank_score,
        probability_score=probability,
        source_mode=RetrievalMode.DENSE if mode is RetrievalMode.DENSE else RetrievalMode.HYBRID,
    )
    return RetrievalResult(
        mode=mode,
        source_mode=chunk.source_mode,
        query="How does authentication work?",
        clean_query="How does authentication work?",
        chunks=(chunk,),
        stage_timings_ms={},
        raw_candidate_count=1,
        top_dense_score=dense_score,
    )


def _policy() -> GuardrailPolicy:
    return GuardrailPolicy(
        {
            RetrievalMode.DENSE: 0.7,
            RetrievalMode.HYBRID: 0.7,
            RetrievalMode.HYBRID_RERANK: 0.8,
        }
    )


def test_dense_guardrail_uses_top_cosine_similarity() -> None:
    decision = _policy().decide(
        RetrievalMode.DENSE,
        _result(RetrievalMode.DENSE, rank_score=0.99, dense_score=0.4),
    )

    assert decision == GuardrailDecision(
        mode=RetrievalMode.DENSE,
        action="refuse",
        score=0.4,
        threshold=0.7,
        reason="confidence_below_threshold",
    )


def test_hybrid_guardrail_uses_dense_cosine_not_rrf_score() -> None:
    policy = _policy()
    low_dense = policy.decide(
        RetrievalMode.HYBRID,
        _result(RetrievalMode.HYBRID, rank_score=0.99, dense_score=0.2),
    )
    high_dense = policy.decide(
        RetrievalMode.HYBRID,
        _result(RetrievalMode.HYBRID, rank_score=0.02, dense_score=0.84),
    )

    assert low_dense.action == "refuse"
    assert low_dense.score == 0.2
    assert high_dense.action == "allow"
    assert high_dense.score == 0.84


def test_hybrid_refuses_missing_dense_confidence_even_if_rrf_is_high() -> None:
    decision = _policy().decide(
        RetrievalMode.HYBRID,
        _result(RetrievalMode.HYBRID, rank_score=1.0, dense_score=None),
    )

    assert decision.action == "refuse"
    assert decision.score is None
    assert decision.reason == "confidence_score_missing"


def test_hybrid_rerank_uses_top_reranker_probability_only() -> None:
    decision = _policy().decide(
        RetrievalMode.HYBRID_RERANK,
        _result(
            RetrievalMode.HYBRID_RERANK,
            rank_score=0.01,
            dense_score=0.02,
            probability=0.91,
        ),
    )

    assert decision.action == "allow"
    assert decision.score == 0.91


def test_missing_calibration_uses_logged_conservative_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.generation import guardrails

    class FakeLogger:
        def __init__(self) -> None:
            self.warnings: list[dict[str, object]] = []

        def warning(self, event: str, **fields: object) -> None:
            self.warnings.append({"event": event, **fields})

    fake_logger = FakeLogger()
    monkeypatch.setattr(guardrails, "LOGGER", fake_logger)

    policy = GuardrailPolicy.from_file(tmp_path / "absent-calibration.json")

    assert policy.thresholds == {
        RetrievalMode.DENSE: 0.75,
        RetrievalMode.HYBRID: 0.75,
        RetrievalMode.HYBRID_RERANK: 0.5,
    }
    assert fake_logger.warnings[0]["event"] == "guardrail_calibration_missing"
    assert fake_logger.warnings[0]["fallback"] == "conservative_defaults"


def test_calibration_file_requires_every_mode_and_correct_score_kind(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "modes": {
                    mode.value: {
                        "threshold": 0.7,
                        "score_kind": SCORE_KINDS[mode],
                    }
                    for mode in RetrievalMode
                },
            }
        ),
        encoding="utf-8",
    )

    policy = GuardrailPolicy.from_file(path)

    assert policy.thresholds[RetrievalMode.DENSE] == 0.7
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["modes"]["hybrid"]["score_kind"] = "rrf_score"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CalibrationError, match="invalid"):
        GuardrailPolicy.from_file(path)


def test_guardrail_policy_rejects_out_of_domain_thresholds() -> None:
    with pytest.raises(ValueError, match="between -1 and 1"):
        GuardrailPolicy(
            {
                RetrievalMode.DENSE: 1.1,
                RetrievalMode.HYBRID: 0.7,
                RetrievalMode.HYBRID_RERANK: 0.5,
            }
        )
