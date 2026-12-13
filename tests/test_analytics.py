"""Sampling bias and title ranking in the market computation."""

from datetime import datetime, timedelta, timezone

from talent_scout.analytics import compute_market
from talent_scout.normalize import normalise_title, top_normalised_titles
from talent_scout.schemas import HiringRequest, Posting

NOW = datetime(2026, 12, 13, tzinfo=timezone.utc)


def _postings(n, *, days_old=1, company=lambda i: f"Co {i}", title="Software Engineer"):
    return [Posting(id=str(i), title=title, company=company(i), location="Austin",
                    created=(NOW - timedelta(days=days_old)).isoformat()) for i in range(n)]


def _run(postings, **kw):
    return compute_market(request=HiringRequest(role="Software Engineer", location="Austin"), postings=postings,
                          batch_results=[], currency="USD", max_days_old=30, broadened=False, now=NOW, **kw)


def test_truncated_newest_first_sample_does_not_claim_a_hot_market():
    full = _run(_postings(60))
    assert any("posted in the last week" in s for s in full.outlook_signals)

    cut = _run(_postings(60), market_available=900, sample_truncated=True)
    assert not any("posted in the last week" in s for s in cut.outlook_signals)
    recency = next(f for f in cut.facts if f.fact_id == "demand.recency")
    assert recency.confidence == "Low" and "overstates recency" in recency.text
    volume = next(f for f in cut.facts if f.fact_id == "demand.volume")
    assert "900 matching postings" in volume.text
    assert any("900 postings listed" in s for s in cut.outlook_signals)  # market size drives volume


def test_titles_are_normalised_and_ranked_by_distinct_employers():
    assert normalise_title("Software Engineer Full Stack / Backend I (Full Time) - United States") == \
        "Software Engineer Full Stack / Backend I"
    assert normalise_title("DATA ANALYST - URGENT HIRING") == "Data Analyst"
    reposts = _postings(11, company=lambda i: "MegaCorp", title="Engineer II (Full Time) - United States")
    spread = _postings(5, company=lambda i: f"Co {i}", title="Software Engineer")
    ranked = top_normalised_titles(reposts + spread)
    assert ranked[0] == ("Software Engineer", 5)  # 5 employers beat 11 ads from one employer
    assert ("Engineer II", 1) in ranked
