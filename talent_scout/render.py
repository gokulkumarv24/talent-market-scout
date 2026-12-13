"""Render a `MarketBrief` as readable Markdown (deterministic, no LLM)."""

from __future__ import annotations

from .analytics import money
from .schemas import MarketBrief


def _esc(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def render_markdown(brief: MarketBrief) -> str:
    r, d, c, rec, o, notes = (brief.request, brief.demand, brief.compensation,
                              brief.recommendations, brief.hiring_outlook, brief.run_notes)
    cur = c.currency
    out: list[str] = []
    add = out.append

    add(f"# Talent Market Brief: {r.role} · {r.location}")
    add("")
    add(f"*Generated {notes.generated_at} · Source: {notes.data_source} · "
        f"{d.relevant_postings} relevant postings (of {notes.postings_analysed} screened by the LLM) · "
        f"seniority: {r.seniority} · work mode: {r.work_mode}*")
    add("")
    if not notes.sufficient_data:
        add(f"> **Limited data:** only {d.relevant_postings} relevant postings were found even after "
            f"{notes.broaden_retries_used} broadened search(es). Treat figures as directional.")
        add("")

    add("## Summary")
    add("")
    add(brief.summary)
    add("")

    add(f"## Hiring outlook: **{o.rating}**")
    add("")
    add(o.reason)
    if o.signals:
        add("")
        add("Signals: " + "; ".join(o.signals) + ".")
    add("")

    add("## Key insights")
    add("")
    if brief.insights:
        add("| # | Insight | Confidence | Postings behind it |")
        add("|---|---|---|---|")
        for i, ins in enumerate(brief.insights, 1):
            add(f"| {i} | {_esc(ins.statement)} | {ins.confidence} | {ins.supporting_postings} |")
    else:
        add("_No insights could be drawn from the available postings._")
    add("")

    add("## Recommendations")
    add("")
    add(f"- **Job title to advertise:** {rec.job_title}. {rec.title_rationale}")
    if rec.salary_band:
        b = rec.salary_band
        conv = (f" (about {money(b.converted_low, b.converted_currency)} to "
                f"{money(b.converted_high, b.converted_currency)})") if b.converted_currency else ""
        add(f"- **Salary band:** {money(b.low, b.currency)} to {money(b.high, b.currency)} per year{conv}. {b.basis}")
    else:
        add("- **Salary band:** not recommended, too few postings disclose pay.")
    add(f"- **Lead the job description with:** {', '.join(rec.lead_skills) if rec.lead_skills else 'n/a'}")
    for note in rec.notes:
        add(f"- {note}")
    add("")

    add("## Market data")
    add("")
    add("### Demand and volume")
    add("")
    add(f"- Relevant postings: **{d.relevant_postings}** from {d.distinct_employers} distinct employers")
    add(f"- Posted in the last 7 days: {d.postings_last_7_days}; last 30 days: {d.postings_last_30_days}")
    if d.median_age_days is not None:
        add(f"- Median posting age: {d.median_age_days} days (oldest {d.oldest_posting_days} days)")
    if d.work_mode_counts:
        add("- Work arrangement (where stated): " + ", ".join(f"{k} {v}" for k, v in d.work_mode_counts.items()))
    if d.seniority_counts:
        add("- Seniority (where indicated): " + ", ".join(f"{k} {v}" for k, v in d.seniority_counts.items()))
    if d.top_employers:
        add("")
        add("| Top employers | Postings |")
        add("|---|---|")
        for e in d.top_employers:
            add(f"| {_esc(e.name)} | {e.postings} |")
    add("")

    add(f"### Compensation (annual, {cur})")
    add("")
    add(f"- Postings disclosing pay: **{c.postings_with_pay}** of {d.relevant_postings} "
        f"({round(c.disclosure_share * 100)}%)")
    if c.median is not None:
        add(f"- Median: **{money(c.median, cur)}**")
    if c.p25 is not None and c.p75 is not None:
        add(f"- Middle 50% (P25 to P75): {money(c.p25, cur)} to {money(c.p75, cur)}")
    if c.min is not None and c.max is not None:
        add(f"- Range observed: {money(c.min, cur)} to {money(c.max, cur)}")
    if c.converted:
        cv = c.converted
        add(f"- In {cv.currency}: median {money(cv.median, cv.currency)}"
            + (f"; middle 50% {money(cv.p25, cv.currency)} to {money(cv.p75, cv.currency)}" if cv.p25 is not None else "")
            + f" ({cv.note})")
    for note in c.normalisation_notes:
        add(f"- _{note}_")
    add("")

    add("### Skills (counted once per posting, spelling variants merged)")
    add("")
    if brief.skills:
        add("| Skill | Postings | Share | Spellings merged |")
        add("|---|---|---|---|")
        for s in brief.skills:
            add(f"| {_esc(s.skill)} | {s.postings} | {round(s.share * 100)}% | {_esc(', '.join(s.variants))} |")
    else:
        add("_No skills extracted._")
    add("")

    add("## Run notes")
    add("")
    if notes.questions_asked:
        add("**Clarifying questions asked**")
        add("")
        per_round: dict[int, int] = {}
        for qa in notes.questions_asked:
            per_round[qa.round] = per_round.get(qa.round, 0) + 1
            add(f"- Round {qa.round}, Q{per_round[qa.round]}: {qa.question}  \n  A: {qa.answer or '(no answer)'}")
        add("")
    else:
        add("- No clarifying questions were needed; the request was clear.")
    if notes.plan_review:
        add(f"- Search plan review: {notes.plan_review}")
    if notes.search_plan:
        p = notes.search_plan
        add(f"- Search plan: titles {p.title_variants}; location '{p.where or 'country-wide'}' ({p.country}); "
            f"last {p.max_days_old} days; target {p.target_postings} postings")
    add(f"- Postings fetched: {notes.postings_fetched} unique; screened by the LLM: {notes.postings_analysed} "
        f"in {notes.batches} batch(es); judged relevant: {notes.postings_relevant}"
        + (f" ({notes.failed_batches} failed, title-matched data used)" if notes.failed_batches else ""))
    add(f"- Broadened searches used: {notes.broaden_retries_used} of 2")
    if notes.search_attempts:
        add("")
        add("| Attempt | Query | Location | Page | Days | Available | Returned | New | Called by | Error |")
        add("|---|---|---|---|---|---|---|---|---|---|")
        for f in notes.search_attempts:
            add(f"| {f.attempt} | {_esc(f.what)} | {_esc(f.where or 'all ' + f.country.upper())} | {f.page} | "
                f"{f.max_days_old} | {f.total_available if f.total_available is not None else '-'} | {f.returned} | "
                f"{f.new_unique} | {f.caller} | {_esc(f.error or '')} |")
    add("")
    if notes.assumptions:
        add("**Assumptions**")
        add("")
        for a in notes.assumptions:
            add(f"- {a}")
        add("")
    if notes.warnings:
        add("**Warnings**")
        add("")
        for w in notes.warnings:
            add(f"- {w}")
        add("")
    add(f"- Models: {', '.join(notes.models) or 'n/a'}")
    add("")
    add("_Confidence: **High** = at least 30 postings behind the figure and consistent; **Medium** = 10-29 "
        "postings, or mixed/broadened evidence; **Low** = fewer than 10 postings (directional only)._")
    add("")

    if brief.evidence:
        add("## Evidence (sample of analysed postings)")
        add("")
        for e in brief.evidence:
            label = f"{e.title} · {e.company} · {e.location}"
            add(f"- [{_esc(label)}]({e.url})" if e.url else f"- {_esc(label)}")
        add("")
    return "\n".join(out)
