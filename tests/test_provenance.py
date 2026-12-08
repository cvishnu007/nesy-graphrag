import pytest

from src.pipeline import review
from src.pipeline.metrics import compute_provenance_ts
from src.pipeline.provenance import (
    build_passages,
    format_passage_context,
    parse_review_claims,
    passage_id,
    render_grounded_review,
    split_abstract_sentences,
    validate_claim_provenance,
)


class FakeLLMClient:
    provider = "test"
    model = "fixture"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, prompt, **options):
        self.calls.append({"prompt": prompt, **options})
        return next(self.responses)


@pytest.fixture
def verified_papers():
    papers = [
        {
            "id": "paper:1",
            "title": "Verified Paper",
            "abstract": "First finding is supported. Second finding extends it.",
            "year": 2024,
            "category": "Computer Science",
            "source": "neural",
            "score": 0.9,
        },
        {
            "id": "paper:2",
            "title": "Unverified Paper",
            "abstract": "This content must not reach the prompt.",
            "year": 2023,
            "category": "Computer Science",
            "source": "symbolic",
            "score": 0.8,
        },
    ]
    return papers, {"paper:1": "Verified Paper"}


def test_passage_ids_are_stable_and_verified_papers_only(verified_papers):
    papers, verified = verified_papers

    first = build_passages(papers, verified)
    second = build_passages(papers, verified)

    assert first == second
    assert [item["id"] for item in first] == [
        passage_id("paper:1", 1),
        passage_id("paper:1", 2),
    ]
    assert {item["paper_id"] for item in first} == {"paper:1"}
    assert "Unverified Paper" not in format_passage_context(first)


def test_sentence_splitter_handles_lowercase_and_scientific_abbreviations():
    sentences = split_abstract_sentences(
        "first result holds. second uses prior work, e.g. graph methods. third follows."
    )

    assert sentences == [
        "first result holds.",
        "second uses prior work, e.g. graph methods.",
        "third follows.",
    ]


def test_fabricated_passage_id_rejects_the_complete_claim(verified_papers):
    papers, verified = verified_papers
    passages = build_passages(papers, verified)
    real_id = passages[0]["id"]
    response = (
        f"CLAIM: A grounded claim.\nEVIDENCE: [{real_id}]\n"
        f"CLAIM: A mixed claim.\nEVIDENCE: [{real_id}], [PFAKE-S001]"
    )

    parsed, errors = parse_review_claims(response)
    provenance = validate_claim_provenance(parsed, passages, parse_errors=errors)

    assert errors == []
    assert [claim["text"] for claim in provenance["claims"]] == [
        "A grounded claim."
    ]
    assert provenance["unsupported_claims"][0]["rejection_reasons"] == [
        "invalid_passage_ids"
    ]
    assert provenance["stats"]["invalid_citations"] == 1
    assert "A mixed claim" not in render_grounded_review(provenance["claims"])


@pytest.mark.parametrize(
    "response",
    [
        "",
        "An answer without structured evidence.",
        "EVIDENCE: [PFAKE-S001]",
    ],
)
def test_malformed_responses_produce_no_grounded_claims(response):
    claims, errors = parse_review_claims(response)
    provenance = validate_claim_provenance(claims, [], parse_errors=errors)

    assert provenance["claims"] == []
    assert provenance["stats"]["valid_output"] is False
    assert errors


def test_provenance_ts_combines_citation_integrity_and_claim_coverage():
    provenance = {
        "stats": {
            "total_claims": 2,
            "grounded_claims": 1,
            "total_citations": 3,
            "valid_citations": 2,
        }
    }

    result = compute_provenance_ts(provenance)

    assert result["citation_integrity"] == pytest.approx(0.6667)
    assert result["claim_coverage"] == 0.5
    assert result["ts"] == pytest.approx(0.5833)


def test_review_returns_only_claims_with_valid_passage_ids(
    monkeypatch,
    verified_papers,
):
    papers, verified = verified_papers
    real_id = passage_id("paper:1", 1)
    raw_answer = (
        f"CLAIM: Supported by the abstract.\nEVIDENCE: [{real_id}]\n"
        "CLAIM: Fabricated support.\nEVIDENCE: [PFAKE-S001]"
    )
    monkeypatch.setattr(review, "nesy_retrieve", lambda *args, **kwargs: papers)
    monkeypatch.setattr(review, "validate_citations", lambda *args, **kwargs: verified)
    client = FakeLLMClient([raw_answer])

    result = review.llm_review(client, object(), "test query", top_k=2)

    assert real_id in client.calls[0]["prompt"]
    assert "Unverified Paper" not in client.calls[0]["prompt"]
    assert client.calls[0]["max_tokens"] == 1400
    assert client.calls[0]["temperature"] == 0.0
    assert [claim["text"] for claim in result["claims"]] == [
        "Supported by the abstract."
    ]
    assert len(result["unsupported_claims"]) == 1
    assert "Fabricated support" not in result["answer"]
    assert result["provenance"]["stats"]["generation_attempts"] == 1


def test_review_repairs_once_when_first_response_has_no_valid_claims(
    monkeypatch,
    verified_papers,
):
    papers, verified = verified_papers
    real_id = passage_id("paper:1", 1)
    responses = [
        [
            "An unstructured response.",
            f"CLAIM: Repaired claim.\nEVIDENCE: [{real_id}]",
        ]
    ][0]

    monkeypatch.setattr(review, "nesy_retrieve", lambda *args, **kwargs: papers)
    monkeypatch.setattr(review, "validate_citations", lambda *args, **kwargs: verified)
    client = FakeLLMClient(responses)

    result = review.llm_review(client, object(), "test query", top_k=2)

    assert [claim["text"] for claim in result["claims"]] == ["Repaired claim."]
    assert len(result["raw_answers"]) == 2
    assert result["provenance"]["stats"]["generation_attempts"] == 2
    assert [call["max_tokens"] for call in client.calls] == [1400, 1400]


def test_review_optionally_filters_claims_using_semantic_support(
    monkeypatch,
    verified_papers,
):
    papers, verified = verified_papers
    first_id = passage_id("paper:1", 1)
    second_id = passage_id("paper:1", 2)
    raw_answer = (
        f"CLAIM: Directly supported.\nEVIDENCE: [{first_id}]\n"
        f"CLAIM: Contradicted claim.\nEVIDENCE: [{second_id}]"
    )

    monkeypatch.setattr(review, "nesy_retrieve", lambda *args, **kwargs: papers)
    monkeypatch.setattr(review, "validate_citations", lambda *args, **kwargs: verified)
    client = FakeLLMClient([raw_answer])

    def support_provider(claim, passage):
        label = "SUPPORTED" if claim == "Directly supported." else "CONTRADICTED"
        return {"label": label, "confidence": 0.95, "reason": "test decision"}

    result = review.llm_review(
        client, object(), "test query", top_k=2,
        support_provider=support_provider,
        support_model="test-support-model",
    )

    assert [claim["text"] for claim in result["claims"]] == ["Directly supported."]
    assert "Contradicted claim" not in result["answer"]
    assert result["semantic_support"]["enabled"] is True
    assert result["semantic_support"]["stats"] == {
        "evaluated_claims": 2,
        "accepted_claims": 1,
        "rejected_claims": 1,
    }
    rejected = result["semantic_unsupported_claims"][0]
    assert rejected["text"] == "Contradicted claim."
    assert rejected["semantic_support"]["support_label"] == "CONTRADICTED"


def test_review_default_does_not_invoke_semantic_support(
    monkeypatch,
    verified_papers,
):
    papers, verified = verified_papers
    first_id = passage_id("paper:1", 1)
    monkeypatch.setattr(review, "nesy_retrieve", lambda *args, **kwargs: papers)
    monkeypatch.setattr(review, "validate_citations", lambda *args, **kwargs: verified)
    client = FakeLLMClient(
        [f"CLAIM: Structural only.\nEVIDENCE: [{first_id}]"]
    )

    result = review.llm_review(client, object(), "test query")

    assert [claim["text"] for claim in result["claims"]] == ["Structural only."]
    assert result["semantic_support"] == {"enabled": False}
    assert result["semantic_unsupported_claims"] == []


def test_review_activates_configured_local_semantic_provider(
    monkeypatch,
    verified_papers,
):
    papers, verified = verified_papers
    first_id = passage_id("paper:1", 1)
    monkeypatch.setattr(review, "nesy_retrieve", lambda *args, **kwargs: papers)
    monkeypatch.setattr(review, "validate_citations", lambda *args, **kwargs: verified)
    client = FakeLLMClient([f"CLAIM: Auto checked.\nEVIDENCE: [{first_id}]"])
    monkeypatch.setattr(
        review,
        "build_local_nli_provider",
        lambda model: lambda claim, passage: {
            "label": "SUPPORTED", "confidence": 0.95, "model": model,
        },
    )

    result = review.llm_review(
        client, object(), "test query", support_model="local-test-model"
    )

    assert result["semantic_support"]["enabled"] is True
    assert result["semantic_support"]["model"] == "local-test-model"
    assert [claim["text"] for claim in result["claims"]] == ["Auto checked."]


def _passage(paper, n, text="x" * 50):
    return {"id": f"{paper}-S{n:03d}", "paper_id": paper, "paper_title": paper, "sentence_index": n, "text": text}


def test_fit_passages_drops_lowest_ranked_papers_first():
    from src.pipeline.provenance import fit_passages_to_budget

    passages = [_passage(p, n) for p in ("A", "B", "C") for n in (1, 2)]
    build = lambda items: "".join(item["text"] for item in items)  # 50 chars per passage
    kept, prompt, dropped = fit_passages_to_budget(passages, build, max_tokens=70, chars_per_token=3.0)
    assert [item["paper_id"] for item in kept] == ["A", "A", "B", "B"]
    assert dropped == ["C"]
    assert len(prompt) == 200


def test_fit_passages_keeps_everything_when_it_fits():
    from src.pipeline.provenance import fit_passages_to_budget

    passages = [_passage(p, 1) for p in ("A", "B")]
    kept, _, dropped = fit_passages_to_budget(passages, lambda items: "y" * 10, max_tokens=100)
    assert kept == passages and dropped == []


def test_fit_passages_trims_a_single_long_paper():
    from src.pipeline.provenance import fit_passages_to_budget

    passages = [_passage("A", n) for n in range(1, 11)]
    build = lambda items: "".join(item["text"] for item in items)
    kept, prompt, dropped = fit_passages_to_budget(passages, build, max_tokens=50, chars_per_token=3.0)
    assert len(kept) == 3 and len(prompt) <= 150 and dropped == []
