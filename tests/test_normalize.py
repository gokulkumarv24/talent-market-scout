import pytest

from talent_scout.analytics import confidence_for
from talent_scout.normalize import (
    aggregate_skills,
    dedupe_postings,
    infer_period,
    is_title_relevant,
    normalise_pay,
    percentile,
    top_employers,
)
from talent_scout.schemas import PayMention, Posting, PostingExtraction


def _p(**kw):
    base = dict(id="1", title="Data Analyst", company="Acme Inc", location="Bangalore")
    base.update(kw)
    return Posting(**base)


def _ex(pay=None, pid="1"):
    return PostingExtraction(posting_id=pid, is_relevant=True, pay_in_text=pay)


@pytest.mark.parametrize("value,currency,period", [
    (85_000, "USD", "year"), (45, "USD", "hour"), (6_000, "USD", "month"), (400, "USD", "day"),
    (900_000, "INR", "year"), (60_000, "INR", "month"), (35_000, "GBP", "year"), (3, "USD", None),
])
def test_infer_period(value, currency, period):
    assert infer_period(value, currency) == period


def test_hourly_and_annual_pay_end_up_annual():
    hourly = normalise_pay(_p(salary_min=40, salary_max=50), None, "USD")
    assert hourly.period == "hour" and hourly.annual == 45 * 2080
    annual = normalise_pay(_p(salary_min=80_000, salary_max=100_000), None, "USD")
    assert annual.annual == 90_000


def test_pay_from_text_with_stated_period():
    res = normalise_pay(_p(), _ex(PayMention(min=50_000, max=70_000, period="month")), "INR")
    assert res.status == "text" and res.annual == 60_000 * 12


def test_predicted_salaries_are_not_disclosures():
    res = normalise_pay(_p(salary_min=70_000, salary_max=70_000, salary_is_predicted=True), None, "USD")
    assert res.status == "predicted_excluded" and res.annual is None


def test_missing_foreign_and_junk_salaries():
    assert normalise_pay(_p(), None, "USD").status == "none"
    assert normalise_pay(_p(), _ex(PayMention(min=50_000, currency="EUR", period="year")), "USD").status == "foreign_currency"
    assert normalise_pay(_p(salary_min=99_999_999), None, "USD").status == "outlier"


def test_percentile_matches_linear_interpolation():
    data = [10, 20, 30, 40]
    assert percentile(data, 0.5) == 25
    assert percentile(data, 0.25) == 17.5
    assert percentile([7], 0.75) == 7


def test_skills_merged_and_counted_once_per_posting():
    aggs = aggregate_skills({
        "a": ["Postgres", "PostgreSQL", "python"],
        "b": ["postgresql", "Python 3", "Power BI"],
        "c": ["PowerBI", "Node.js", "nodejs"],
    })
    by = {a.canonical: a for a in aggs}
    assert len(by["PostgreSQL"].postings) == 2  # a counted once despite two spellings
    assert len(by["Power BI"].postings) == 2
    assert len(by["Node.js"].postings) == 1
    assert "Postgres" in by["PostgreSQL"].variants


def test_reposts_are_deduplicated_keeping_latest():
    posts = [
        _p(id="1", created="2026-12-01T00:00:00Z"),
        _p(id="2", company="ACME Ltd.", created="2026-12-05T00:00:00Z"),  # same employer, new id
        _p(id="3", title="Senior Data Analyst"),
    ]
    unique, removed = dedupe_postings(posts)
    assert removed == 1 and {p.id for p in unique} == {"2", "3"}


def test_top_employers_merge_name_variants():
    posts = [_p(id=str(i), company=c) for i, c in enumerate(["Acme Inc", "ACME", "Acme Ltd", "Beta", "Unknown"])]
    ranked, distinct = top_employers(posts)
    assert ranked[0][1] == 3 and distinct == 2


def test_title_relevance():
    variants = ["Software Engineer", "Backend Developer"]
    assert is_title_relevant("Senior Software Engineering Manager", variants)
    assert is_title_relevant("Backend Developer (Python)", variants)
    assert not is_title_relevant("Civil Engineer", variants)
    assert not is_title_relevant("Software Engineer", variants, exclude_keywords=["software"])


@pytest.mark.parametrize("base,hits,mixed,broadened,expected", [
    (50, None, False, False, "High"),
    (50, 12, False, False, "High"),
    (50, 7, False, False, "Medium"),
    (50, 3, False, False, "Low"),
    (20, None, False, False, "Medium"),
    (5, None, False, False, "Low"),
    (50, None, True, False, "Medium"),
    (50, None, False, True, "Medium"),
])
def test_confidence_thresholds(base, hits, mixed, broadened, expected):
    assert confidence_for(base, hits=hits, mixed=mixed, broadened=broadened)[0] == expected


def test_currency_only_counts_when_the_user_asked():
    from talent_scout.normalize import currency_mentioned

    assert not currency_mentioned("Data Analyst, Bangalore", "INR")  # model-invented: rejected
    assert currency_mentioned("Data Analyst, Bangalore in USD", "USD")
    assert currency_mentioned("show pay in rupees", "INR")
    assert currency_mentioned("salary in £ please", "GBP")


def test_dictionary_skills_complement_the_llm():
    from talent_scout.normalize import dictionary_skills

    found = dictionary_skills("Data Analyst (SQL, Power BI) - Python/Excel; postgres; react quickly to issues")
    assert {"SQL", "Power BI", "Python", "Excel", "Postgres"} <= set(found)
    assert "React" not in found  # ambiguous words are deliberately not scanned


def test_tracking_params_and_app_id_are_stripped_from_links():
    from talent_scout.normalize import clean_url

    url = "https://www.adzuna.in/details/6002220974?utm_medium=api&utm_source=14769563"
    assert clean_url(url) == "https://www.adzuna.in/details/6002220974"
    assert clean_url("https://x.test/a?id=5&utm_source=1") == "https://x.test/a?id=5"


@pytest.mark.parametrize("skill,role,generic", [
    ("software development", "Software Engineer", True),
    ("Cloud infrastructure", "Software Engineer", True),
    ("data analysis", "Data Analyst", True),
    ("data analysis", "Software Engineer", False),
    ("Python", "Data Analyst", False),
    ("Stakeholder management", "Data Analyst", False),
    ("CI/CD", "Software Engineer", False),
])
def test_generic_skills_are_filtered(skill, role, generic):
    from talent_scout.normalize import is_generic_skill

    assert is_generic_skill(skill, role) is generic
