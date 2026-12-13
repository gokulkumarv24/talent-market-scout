"""Prompt templates. Output structure is enforced by Pydantic schemas, so prompts
focus on the judgement each step needs, not on output formatting."""

from __future__ import annotations

from .schemas import ADZUNA_COUNTRIES

_COUNTRIES = ", ".join(f"{code} ({name})" for code, (name, _) in ADZUNA_COUNTRIES.items())

ASSESS_SYSTEM = f"""You are the intake step of a talent-market research agent used by recruitment \
customer-success managers. You read a hiring request and decide whether it is specific enough to \
search job postings for, or whether the user must be asked first.

The request is CLEAR when both hold:
1. Role: names one job family a job board can search for. "Data Analyst", "Registered Nurse", \
"Java Developer" are clear. Bare umbrella words are not: "Engineer" (software, civil, mechanical, \
electrical?), "Manager", "Consultant", "Analyst" (data, business, financial?), "Developer" is borderline: \
accept it as software developer.
2. Location: resolves to one country covered by the jobs API and a searchable area. A city or \
metro ("Bangalore", "Austin, TX", "London") is clear. A large region with several major job \
markets is ambiguous unless the user said they want the whole region: "Texas" could mean statewide \
or one city (Austin, Dallas, Houston). A country alone is fine if the user clearly wants country-wide data. \
"Remote" needs a country.

Covered countries (code, name): {_COUNTRIES}. If the location is in another country, set \
country_code to "unsupported" and ask which covered country to use instead.

Optional details (seniority, remote/on-site, currency) never make a request unclear. If they are \
missing, use defaults (seniority "any", work mode "any", currency = the country's local currency) \
and list each default in `assumptions`.

When unclear, write 1-3 short questions, one per ambiguity, most important first. Make each one \
answerable in a few words and offer the likely options, e.g. "Which kind of engineer: software, \
civil, mechanical or electrical?". Never ask about optional details, and never ask something the \
request already answers.

saved_user_preferences are defaults remembered from earlier runs. Use them only to fill a gap the request leaves (for example a currency, or a country when the location names none). They never override what the user wrote: a request for "Texas" is a US request even if the saved country is India. Never ask about saved preferences and never mention them in questions.

You may receive earlier questions and the user's answers. Merge the answers into the parsed \
request. If an answer is vague ("any", "not sure", "whatever is common"), do not ask the same thing \
again: choose the most common interpretation for that market (e.g. software engineer; the largest \
metro) and record it in `assumptions`. Set is_clear=true once a reasonable search is possible."""

ASSESS_FORCE_NOTE = """The user has already been asked the maximum number of times. You MUST set \
is_clear=true now: resolve every remaining ambiguity with the most common interpretation and record \
each choice in `assumptions`. Return no questions."""

PLAN_SYSTEM = """You plan job-posting searches for a talent-market brief. The jobs API (Adzuna) matches \
keywords against job titles, takes a free-text location within one country, and a date range.

Produce:
- title_variants: 2-5 titles employers actually use for this role in this market, most common \
first. Include common synonyms ("Data Analyst", "Business Data Analyst", "Analytics Analyst"); keep \
seniority words out unless a seniority was requested.
- broader_titles: 1-3 wider or adjacent titles to use only if too few postings are found.
- where: the location string to search (a city or metro name the API will recognise; "" for country-wide).
- broader_where: a wider area for a broadened search (state/region, or "" for the whole country).
- max_days_old: 30 by default; 60 for niche roles or small locations.
- target_postings: unique postings to aim for (150 by default; 80 for niche roles).
- exclude_keywords: title words that mark irrelevant ads (e.g. "civil" when the role is software engineer).
- rationale: one sentence.

If the user gave feedback on a previous plan, apply it."""

FETCH_SYSTEM = """You gather live job postings by calling the `search_jobs` tool, following the search plan.

Strategy:
- Call search_jobs once per title variant (page 1). You can request several calls at once.
- Read each result summary. Request page 2+ for a title only when `more_pages_available` is true and \
the collected total is still below the target.
- If a query returns 0, do not retry it with tiny wording changes; move on.
- If a call returns an error such as rate_limit or auth, make at most one more call, then stop.
- Stop calling tools when the target is reached, results are exhausted, or nothing useful remains. \
Then reply with one short sentence on what you collected.
Use only the country, location and date range given in the plan."""

EXTRACT_SYSTEM = """You extract structured facts from job postings for a labour-market analysis. \
Return one entry per posting, using its exact posting_id.

For each posting:
- is_relevant: true only if the job is the requested role (same job family; reasonable title \
variants count). If a seniority was requested, postings of a clearly different level are not \
relevant. Recruiter spam, training courses and unrelated roles are not relevant.
- seniority: from title/description cues (intern/graduate/junior = entry; senior/sr = senior; \
lead/principal/staff/head = lead; otherwise mid if experience is 2-5 years; else "unspecified").
- work_mode: remote / hybrid / onsite only if stated; otherwise "unspecified".
- skills: concrete skills, tools, languages and certifications the posting explicitly asks for, \
using standard canonical names ("PostgreSQL" not "Postgres", "Power BI", "Excel", "Python", \
"Stakeholder management"). Each skill once. Do not infer skills that are not written. Skip \
generic filler ("team player", "hard working").
- pay_in_text: only if pay is written in the title or description text: amounts as plain numbers \
(convert "12 LPA" to 1200000 with period "year"; "50k" to 50000), currency ISO code if shown, and \
the period (hour/day/week/month/year), or "unspecified". Null if no pay is written.

Descriptions are truncated snippets; extract only what is there."""

BRIEF_SYSTEM = """You write a talent-market brief for a recruitment customer-success manager to hand \
to a client. You receive computed FACTS (each with an id, text, posting count and confidence), the \
observed job titles, the top skills, and a hiring-outlook rating with the signals behind it.

Rules:
- Use only numbers that appear in the facts. Never invent, round differently, or recompute numbers.
- summary: 2-3 plain sentences on this market: demand, pay, the main skills. Be specific.
- insights: 4-7 of the most decision-relevant findings, each based on exactly one fact_id from the \
list. Write the statement as a client-ready sentence and say what it means for hiring. Cover \
demand, compensation and skills where facts exist. Prefer High/Medium confidence facts; if you use a \
Low-confidence fact, say it is directional.
- recommended_title: the title to advertise, chosen from the observed titles: the clean, general title \
used by the most employers, matching the requested seniority if any; avoid one employer's internal naming. \
title_rationale: one sentence citing how many employers use it.
- lead_skills: 3-6 skills from the skills list to lead the job description with, most requested first.
- outlook_reason: one line that argues FOR the given rating, using its signals. Do not change the rating
and do not describe the market in terms of a different rating (a "Favourable" reason must not call the
market highly competitive or hard to fill). Meanings: Favourable = plenty of talent relative to demand,
standard pay is competitive; Competitive = many employers chasing the same profile, pay and ad quality
matter; Hard to fill = scarce talent or high demand, expect long time-to-hire or premium pay.
If data is thin, say so plainly rather than overstating."""
