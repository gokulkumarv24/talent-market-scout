# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed **talent market brief**: how many jobs are open,
what they pay, which skills employers want, and how hard the role will be to hire.

It asks the user when the request is ambiguous, searches live postings on the **Adzuna** jobs API
through a tool the model calls, analyses them in parallel batches with an LLM, and writes the
brief as **JSON and Markdown**. Every number in the brief is computed by code from the postings and
carries a confidence tag and the count of postings behind it.

- **CLI**: `python -m talent_scout "Engineer, Texas"`
- **Web UI**: `streamlit run app.py` (handles both pauses)
- **Samples**: [`samples/`](samples/), one clear and one ambiguous run
- **Write-up**: [`WRITEUP.md`](WRITEUP.md)
- **Runs on free APIs only**: Adzuna for jobs, plus a fallback chain of free LLM providers
- **Demo video (2:43, narrated)**: [watch on Google Drive](https://drive.google.com/file/d/1lAs5bwFqoZWUkThDWIJqlqFr6pWrykbx/view)

---

## Demo video

**Watch the full walkthrough with narration (2:43):** the graph, the key code, and a live run through both
human-in-the-loop pauses to the finished brief.

[![Watch the 2:43 demo walkthrough](docs/demo_thumbnail.png)](https://drive.google.com/file/d/1lAs5bwFqoZWUkThDWIJqlqFr6pWrykbx/view)

**Quick preview** (the live run at 2.5× speed, no sound): request, clarifying questions, plan review, brief.

![Animated preview of a live run](docs/demo_preview.gif)

---

## Walkthrough (screenshots of a live run)

Every screenshot below is from one real run of the web UI for the ambiguous request **"Engineer, Texas"**,
with live Adzuna postings and free LLMs. They were captured automatically by
[`scripts/capture_screenshots.py`](scripts/capture_screenshots.py), which drives the app with Playwright.

### 1. Enter a hiring request

The request is free text. In the sidebar: the user id whose preferences are remembered (long-term memory), the
toggle for the optional second pause (plan review), and the **LLM fallback chain**, with the routes that are
live right now listed in the order they are tried.

![Start page with the request "Engineer, Texas"](docs/screenshots/01_start.png)

### 2. Pause 1: the agent asks clarifying questions

`assess_request` finds "Engineer" (which discipline?) and "Texas" (statewide or one metro?) ambiguous. The graph
routes to `clarify`, which calls `interrupt()`: the run is checkpointed and the UI shows targeted questions.
"Agent steps" shows the nodes executed so far.

![Clarifying questions shown by the interrupt](docs/screenshots/02_clarifying_questions.png)

### 3. The user answers, and the run resumes on the same thread

The answers are sent back with `Command(resume=answers)` on the same `thread_id`. The `clarify` node resumes,
records the Q&A in state, and routes back to `assess_request`, which now finds the request clear.

![Answers entered: Software engineer, Austin](docs/screenshots/03_answers_entered.png)

### 4. Pause 2: approve, edit or re-plan the search

With plan review on, `review_plan` calls `interrupt()` again with the LLM's search plan: title variants, location,
date range and target number of postings. The user can approve it, edit any field (code validates and clamps
the values), or describe changes and have the agent re-plan.

![Search plan review form](docs/screenshots/04_plan_review.png)

### 5. The market brief

After approval the model calls the `search_jobs` tool. The postings are deduplicated, analysed in parallel
batches (`Send`), and turned into statistics by code. The headline figures are relevant postings, median pay,
pay disclosure and the hiring outlook. The brief downloads as **JSON** or **Markdown**.

![Brief overview with metrics and outlook](docs/screenshots/05_brief_overview.png)

### 6. Insights with confidence tags and evidence counts

Each insight cites a computed fact. Its **confidence** and **"postings behind it"** are copied from that fact by
code, never written by the LLM, so every number traces back to real postings.

![Key insights table](docs/screenshots/06_insights.png)

### 7. Recommendations

A suggested job title (from titles actually observed), a salary band (the observed middle 50%, only when at least
5 postings disclose pay), and the skills to lead the job description with.

![Recommendations](docs/screenshots/07_recommendations.png)

### 8. Market data: demand

Relevant postings, recency, work arrangement, seniority mix and the top hiring employers (name variants merged).

![Demand and volume](docs/screenshots/08_market_data.png)

### 9. Market data: compensation and skills

Pay in one currency and one period (annual), with every exclusion stated, including Adzuna's *estimated*
salaries, which are not disclosures. Skills are counted once per posting, with spelling variants merged and
generic filler removed.

![Compensation and skills](docs/screenshots/09_compensation_skills.png)

### 10. Run notes

The questions asked and the answers given, the plan review decision, every `search_jobs` call (query, page,
results, which caller made it), broadened retries, assumptions, warnings and the models used.

![Run notes](docs/screenshots/10_run_notes.png)

### 11. Agent steps

The full path through the graph: intake, clarify, plan review, tool calls, the parallel batches, aggregation,
brief writing and saving preferences.

![Agent steps log](docs/screenshots/11_agent_steps.png)

---

## Quick start

Requires Python 3.11+ (developed on 3.12).

```bash
git clone <this repo> && cd <repo>
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in your free keys
```

Everything runs on **free** services:

| Key | Where to get it | Needed? |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | [developer.adzuna.com](https://developer.adzuna.com/signup) | yes (jobs data) |
| `NVIDIA_API_KEY` | [build.nvidia.com](https://build.nvidia.com): open a model, click **Get API Key** | recommended |
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | [console.groq.com](https://console.groq.com/keys), [aistudio.google.com](https://aistudio.google.com/apikey), [openrouter.ai](https://openrouter.ai/keys) | optional extra fallbacks |
| `FREELLMAPI_KEY` | a local [FreeLLMAPI](https://github.com/mnfst/awesome-free-llm-apis)-style router on `127.0.0.1:31415` | optional |

With no LLM key at all the agent still runs, slowly, on the keyless Kilo gateway.

### Choice of LLM: a fallback chain of free providers

Free model catalogs retire models without notice (both of my first defaults, Llama 3.3 70B and Qwen3-Next 80B,
returned HTTP 410 "end of life" during development) and free tiers are rate-limited. So instead of one model,
the agent uses an **ordered fallback chain** (`SCOUT_LLM_CHAIN`). Routes without a key are skipped:

| # | Route (`provider:model`) | Why |
|---|---|---|
| 1 | `local:auto` | your own free-LLM router, which itself fails over across your free accounts (only on your machine) |
| 2 | `nvidia:nvidia/nemotron-3-ultra-550b-a55b` | fastest model in my benchmark that both asked the right clarifying questions and searched every title |
| 3 | `nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b` | also passed both checks |
| 4 | `groq:openai/gpt-oss-120b` | fast free tier (30 req/min) |
| 5 | `gemini:gemini-2.5-flash-lite` | Google free tier; Gemini is named in the brief |
| 6 | `openrouter:openai/gpt-oss-120b:free` | free model pool |
| 7 | `kilo:nvidia/nemotron-3-ultra-550b-a55b:free` | keyless gateway, the last resort (~200 req/hour) |

Providers come from [awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis). Routes 1, 2, 3 and 7
were tested live (structured output and tool calling); routes 4-6 use model IDs from that list and are
unverified until you add a key. All non-NVIDIA routes go through LangChain's `ChatOpenAI` (OpenAI-compatible APIs),
NVIDIA through `ChatNVIDIA`.

How a call moves along the chain ([`llm.py`](talent_scout/llm.py)): native structured output, then a retry with
the validation error fed back, then a backoff on rate limits, then plain-JSON mode if the schema is rejected,
then the next route. A route that is permanently unusable (retired model, rejected key, local router not running)
is disabled for the rest of the run, so later calls skip it at once. Each provider has a client-side rate limiter.
The tool-calling step binds the tool to every live route via `with_fallbacks`.
**Check the chain before a demo:** `python -m talent_scout --list-models` shows which routes are configured and live.
The paid Claude chain is still available (`SCOUT_PROVIDER=anthropic`) but not needed.

### Run it

```bash
# Clear request: goes straight through
python -m talent_scout "Data Analyst, Bangalore"

# Ambiguous request: pauses and asks 1-3 questions in the terminal
python -m talent_scout "Engineer, Texas"

# Second pause: approve / edit / re-plan the search before fetching
python -m talent_scout "Nurse, Manchester" --review-plan

# Scripted answers (no typing), custom output folder
python -m talent_scout "Engineer, Texas" --answer "Software engineer" --answer "Austin" --out samples/engineer_texas

# Long-term memory: preferences are saved per --user-id (default "default")
python -m talent_scout "Java Developer, London in USD" --user-id alex
python -m talent_scout "Java Developer, Manchester" --user-id alex   # remembers USD
```

Each run writes `brief.json`, `brief.md`, `questions.json` (questions asked and answers),
`postings.json` (every analysed posting with the LLM's extraction, which is the evidence trail)
and `run_log.txt` to `runs/<request>/`, or to `--out`.

```bash
streamlit run app.py     # web UI at http://localhost:8501
pytest -q                # 76 offline tests: fake LLM + fake jobs API, no keys, no cost
```

---

## Architecture

```mermaid
flowchart TD
    S([START]) --> intake[intake<br/>load saved preferences]
    intake --> assess{{assess_request<br/>LLM: parse + is it clear?}}
    assess -- unclear --> clarify[/clarify<br/>interrupt: 1-3 questions/]
    clarify -- answers --> assess
    assess -- clear --> plan[plan_search<br/>LLM: titles, location, dates, target]
    plan -- review on --> review[/review_plan<br/>interrupt: approve / edit / revise/]
    review -- revise --> plan
    review -- approved --> fetch
    plan -- review off --> fetch[fetch_postings<br/>model calls search_jobs tool]
    fetch --> enough{{enough relevant postings?}}
    enough -- "too few, retries left (max 2)" --> broaden[broaden_search]
    broaden --> fetch
    enough -- "yes, or retries used" --> prep[prepare_analysis<br/>relevance filter, repost dedupe, cap]
    prep -- "Send x N" --> batch[analyse_batch<br/>parallel LLM extraction]
    batch --> agg[aggregate<br/>deterministic stats, facts, confidence, outlook]
    prep -- no postings --> agg
    agg --> write[write_brief<br/>LLM prose + code-owned numbers]
    write --> remember[remember_preferences<br/>Store]
    remember --> E([END])
```

Code map:

| File | What it holds |
|---|---|
| [`talent_scout/graph.py`](talent_scout/graph.py) | the `StateGraph`: nodes, conditional edges, `Send` fan-out, checkpointer + store |
| [`talent_scout/state.py`](talent_scout/state.py) | the typed state (`ScoutState`) and its reducers |
| [`talent_scout/nodes.py`](talent_scout/nodes.py) | node functions, routing functions, brief assembly and validation |
| [`talent_scout/tools.py`](talent_scout/tools.py) | `search_jobs`, the `@tool` bound to the model |
| [`talent_scout/jobs_api.py`](talent_scout/jobs_api.py) | Adzuna client: retries, backoff, typed errors |
| [`talent_scout/llm.py`](talent_scout/llm.py) | LLM providers (NVIDIA, Claude): structured output, retries, rate-limit backoff, fallback model |
| [`talent_scout/prompts.py`](talent_scout/prompts.py) | the four prompts |
| [`talent_scout/schemas.py`](talent_scout/schemas.py) | every Pydantic model (LLM-facing and output) |
| [`talent_scout/normalize.py`](talent_scout/normalize.py) | salary, skill, employer, duplicate and relevance rules |
| [`talent_scout/analytics.py`](talent_scout/analytics.py) | statistics, citable facts, confidence tags, hiring outlook |
| [`talent_scout/memory.py`](talent_scout/memory.py) | long-term preferences in a LangGraph `Store` |
| [`talent_scout/render.py`](talent_scout/render.py) | Markdown rendering of the brief |
| [`talent_scout/runner.py`](talent_scout/runner.py), [`cli.py`](talent_scout/cli.py), [`app.py`](app.py) | run/resume driver, CLI, Streamlit UI |
| [`scripts/capture_screenshots.py`](scripts/capture_screenshots.py) | drives the UI through a live run with Playwright to regenerate `docs/screenshots/` |
| [`tests/`](tests/) | 76 offline tests with a scripted fake LLM and fake jobs API |

### The two required decisions are conditional edges

- **Request clear?** `route_after_assess` reads `state["assessment"].is_clear` and routes to `clarify`
  or `plan_search`. The LLM proposes the verdict, and code enforces it: a missing role, a missing
  location or an uncovered country always means "unclear" (`_validate_assessment`).
- **Enough postings?** `route_after_fetch` compares `relevant_count` with the threshold (30) and
  `fetch_attempt` with the retry cap (2). Broadening is skipped when every call failed with an auth or
  config error, because a wider search cannot fix a bad key.

### State, field by field ([`state.py`](talent_scout/state.py))

| Field | Purpose | Written by |
|---|---|---|
| `user_id` | namespace for long-term preferences | input |
| `request_text` | the raw request | input |
| `request` | normalised `HiringRequest` (role, location, country, scope, seniority, work mode, currency) | intake, assess_request |
| `preferences` | saved preferences loaded from the Store | intake |
| `assessment` | latest clarity verdict, ambiguities, questions | assess_request |
| `clarify_rounds` | number of pauses so far (capped at 2) | clarify |
| `qa_log` *(append)* | every question asked and answer given | clarify |
| `review_plan_enabled` | whether to pause for plan review | input |
| `plan` | `SearchPlan`: title variants, broader titles, where, broader_where, country, date range, target, exclusions | plan_search, review_plan |
| `plan_feedback` / `plan_review_note` | re-plan request / how the plan was approved | review_plan |
| `fetch_attempt` | 0 = first fetch, 1-2 = broadened retries | broaden_search |
| `postings` *(merge, dedupe by id)* | all unique postings fetched | fetch_postings |
| `fetch_log` *(append)* | every tool call: query, page, counts, errors, caller | fetch_postings |
| `relevant_count` | title-relevant unique postings (the gate metric) | fetch_postings |
| `analysis_postings` | deduped, relevant, capped set sent to the LLM | prepare_analysis |
| `reposts_removed`, `sufficient_data` | dedupe count; whether the minimum was reached | prepare_analysis |
| `batch_results` *(append, resettable)* | one `BatchResult` per parallel branch | analyse_batch |
| `relevant_ids`, `demand`, `compensation`, `skills`, `facts`, `top_titles`, `outlook`, `outlook_signals` | computed market data | aggregate |
| `brief`, `brief_markdown` | the final outputs | write_brief |
| `assumptions`, `warnings`, `models_used` *(append)* | run notes collected across the run | many |

Reducers matter in two places. `postings` merges and dedupes across fetch rounds, and
`batch_results` appends from parallel `Send` branches. A `None` marker written by
`prepare_analysis` resets `batch_results`, so stale results can never leak into a new pass.

### Human-in-the-loop

- **Pause 1, clarification** (`clarify`): `interrupt({...questions})` saves the run in the
  `MemorySaver` checkpointer under its `thread_id` and returns the questions to the caller. The CLI or
  UI resumes with `Command(resume=answers)` on the same thread. The node re-runs from its top,
  `interrupt()` now returns the answers, and they are appended to `qa_log`. Control returns to
  `assess_request`, which re-parses the request with the answers. A vague answer can trigger one more
  round. After 2 rounds the agent stops asking, picks the most common interpretation, and records it
  as an assumption in the brief.
- **Pause 2, plan review** (optional, `--review-plan` or the UI toggle): approve, edit fields (code
  validates and clamps them), or give feedback, which loops back to `plan_search`.

### Tool calling

`search_jobs` is a LangChain `@tool` with `response_format="content_and_artifact"`. **The model** decides
which title variants to search, whether to fetch page 2 or 3, and when to stop. It sees only a
compact summary (total available, returned, top titles, new unique postings, progress towards the
target), while the full `Posting` objects go to graph state as the tool artifact. Country and date
range are pinned by the plan, so the model cannot drift outside the agreed scope. If the model makes
no calls or fails, the node searches each planned title directly, and run notes record who made each call.

### Analysis: the LLM reads, code counts

- `prepare_analysis` keeps title-relevant postings, removes reposts (same title, employer and
  location under different ids; Adzuna aggregates many boards) and caps at 400.
- `Send` fans out one `analyse_batch` per batch (25 postings on NVIDIA, 50 on Claude), run in parallel
  (`max_concurrency` 2 or 4). Batches are much smaller than the brief's threshold of 200, because per-posting extraction output stays reliable at that size.
- Each batch returns a validated `BatchExtraction`: per posting, a relevance verdict, seniority,
  work mode, skills (canonical names) and pay written in the text.
- `aggregate` computes everything deterministically:
  - **Demand**: relevant count, posted in the last 7 and 30 days, median age, top employers (name variants merged).
  - **Compensation**: one currency (the postings' local currency) and one period (annual).
    Uses the midpoint of each range. Hourly x2080, daily x260, weekly x52, monthly x12; the period
    comes from the text or is inferred from magnitude. Adzuna's *estimated* salaries are excluded
    because they are not disclosures, and implausible values are dropped. Reports the median,
    P25-P75 (middle 50%), the share disclosing pay, and every exclusion.
  - **Skills**: the LLM's extraction merged with a deterministic scan for known skills written in the
    title and text; counted once per posting; spelling variants merged by an alias table plus key
    normalisation (`Postgres`/`PostgreSQL`, `PowerBI`/`Power BI`, `Node.js`/`nodejs`); generic filler that only
    restates the role ("software development" for a Software Engineer) is dropped.
- Facts: each computed number becomes a `Fact` with an id, text, posting count and confidence.

### Structured brief

`write_brief` asks the LLM for a `BriefDraft` (summary, insights *citing a fact id*, title, lead skills,
outlook reason) via `with_structured_output`, which is the provider's native constrained decoding (NVIDIA
`guided_json`; Anthropic `output_config.format`). If an endpoint rejects the schema, the same call is
retried in plain-JSON mode (schema in the prompt, reply validated by Pydantic). Code then assembles the final `MarketBrief`:

- an insight's confidence and posting count are copied from its fact, never taken from the LLM;
- any insight, summary or outlook reason containing a number that appears in no fact is replaced
  with the computed fact text, and a warning is logged;
- lead skills must exist among the observed skills; the salary band is the observed P25-P75, and only
  if at least 5 postings disclose pay.

### Confidence tags (thresholds and why)

| Tag | Rule | Why |
|---|---|---|
| **High** | at least 30 postings behind the figure, at least 10 showing the finding, consistent, from the requested search | around 30 is where a median or share stops swinging much when one posting is added or removed |
| **Medium** | 10-29 postings; or a High fact downgraded because the evidence is mixed (salary IQR > 60% of the median) or the search was broadened | enough for a direction, not a figure to quote |
| **Low** | fewer than 10 postings, or fewer than 5 showing the finding | a couple of ads can flip it: directional only |

### Hiring outlook (rule-based, explained)

Postings measure **demand**, not candidate supply, so the outlook is a demand-pressure score:
+2 for 150 or more relevant postings (+1 for 50-149), +1 for 30 or more distinct employers, +1 if 40% or more were
posted in the last week, +1 if 20% or more of ads were reposts, +1 if senior and lead roles are 50% or more of the postings.
A score of 4 or more is **Hard to fill**, 2-3 **Competitive**, 0-1 **Favourable**. With fewer than 10 postings, senior-heavy demand is
"Hard to fill" (niche profile) and anything else "Favourable", flagged as directional. The LLM writes the one-line
reason from these signals but cannot change the rating.

### Long-term memory (stretch goal)

A LangGraph `Store` (`InMemoryStore`) is passed to `compile(store=...)`. Nodes reach it through the
injected `Runtime`. `intake` loads `("users", user_id) / preferences`, and `remember_preferences` saves the
currency and country. When a request names a currency other than the postings', the brief adds a
clearly labelled converted view (static, configurable reference rates). The underlying figures stay in
local currency so they remain traceable. The store is persisted to `.scout_data/preferences.json`, so
it survives restarts.

### Robustness: edge cases

| Edge case | Handling |
|---|---|
| More than 200 postings | batches of 25 (NVIDIA) or 50 (Claude) via `Send`, merged deterministically; 400-posting cap (most recent) |
| LLM rate limits (free tier) | client-side throttle (30 requests/min); on a 429 the call backs off (5s, 10s, ...) and retries the same model |
| Model sends bad tool arguments | that call returns an error result to the model; the other calls and the run continue |
| Niche role / small location | up to 2 broadened searches: (1) adds broader titles and doubles the date range; (2) wider location (state or country) and 90 days. Then continues, and the brief shows a **Limited data** banner and lower confidence |
| Vague request or vague answer | code-enforced clarity rules; at most 2 question rounds; then best-guess interpretation recorded as assumptions |
| Missing or inconsistent salary | hourly/daily/monthly annualised; text salaries extracted; estimates, outliers and foreign currencies excluded and counted; no band with fewer than 5 salaries |
| Jobs API 429 / timeouts / 5xx | retried with exponential backoff (honours `Retry-After`); then a typed error goes back to the model as the tool result; recorded in warnings |
| Bad or missing jobs API key | not retried; no pointless broadening; the brief is still produced with a clear warning |
| Malformed LLM output | re-asked with the validation error (up to 3 times), then the fallback model (`nvidia/nemotron-3.5-super-vl-120b-a12b`; `claude-sonnet-5-5` on Claude); if all fail, deterministic fallbacks: rule-based parse, default plan, title-only data, fact-based brief |
| LLM marks every posting irrelevant | falls back to title matching, with a warning |
| Unsupported country | the model is asked to pick a covered one; the tool also rejects it |

All of these are covered by offline tests in [`tests/`](tests/).

---

## Samples

[`samples/`](samples/) holds two real runs (see [`samples/README.md`](samples/README.md)):

- `data_analyst_bangalore/`: a clear request that goes straight through.
- `engineer_texas/`: an ambiguous request that triggers the clarifying pause.

Each contains `brief.json`, `brief.md`, `questions.json`, `postings.json` and `run_log.txt`.

## Deploying the UI (Streamlit Community Cloud)

1. Push this repo to GitHub (public).
2. On [share.streamlit.io](https://share.streamlit.io): **New app**, pick the repo, main file `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   NVIDIA_API_KEY = "..."
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   ```
4. Deploy. `app.py` copies these secrets into environment variables at start-up.

Note: on the free tier, saved preferences in `.scout_data/` are lost when the app restarts.

---

## Known limitations

- **Free open models are less reliable than frontier models.** Nemotron is weaker than Claude at borderline
  clarity judgements, skill extraction and knowing when to stop searching. The design limits the damage:
  routing rules and every number are enforced in code, malformed output is retried and falls back, and the
  fetch step falls back to direct searches. But extraction quality, and so the skill counts, is lower than
  with Claude.
- **Free-tier limits.** Free APIs are rate-limited and their terms and model lists change; different
  routes can answer different calls in one run, so wording and extraction style vary. Run notes list every model used. A large run
  (400 postings, 16 batches) takes a few minutes at 30 requests per minute.

- **Adzuna descriptions are snippets** (500 characters exactly, measured), usually spent on the company
  introduction. For "Data Analyst, Bangalore", "SQL" appeared in only 6 of 50 raw snippets. Skill counts are
  therefore lower bounds, and pay written only in the full ad is missed. Full ads are not available through the API,
  and scraping Adzuna's pages would breach its terms.
- **Demand is not supply.** The outlook is a demand-pressure heuristic. Without candidate or
  applicant data it cannot see talent scarcity directly.
- **Coverage is Adzuna's**: 19 countries, and some markets (India in particular) have thin salary
  disclosure. The brief reports the disclosure share so this is visible.
- **Period inference is heuristic**: an unlabelled amount between plausible monthly and annual
  ranges can be misread. It is bounded by per-currency plausibility checks and reported in run notes.
- **Repost dedupe is conservative**: two genuine openings with the same title, employer and city are
  counted once.
- **FX conversion uses static reference rates** (configurable via `SCOUT_FX_RATES`), labelled as approximate.
- **The checkpointer is in-memory** (`MemorySaver`): a paused run survives a UI rerun but not a
  process restart. A persistent checkpointer (SQLite/Postgres) is the production swap.
- **Insight number check is lexical**: it catches invented numbers, but not a real number attached to the wrong claim.

## Dependency note

`langsmith >= 0.16.11`, `langgraph-sdk >= 0.4.16` and `langgraph-checkpoint-sqlite 3.2` replaced `orjson`
with a new package, `meteorjson`, whose metadata has no author or homepage. On the development machine,
Windows Application Control blocked its native extension. `requirements.txt` pins the last releases that
use `orjson`, and preferences persist through a small JSON-file-backed `InMemoryStore` instead of the SQLite store.

## Tech

Python 3.12 · LangGraph 1.3 (`StateGraph`, `interrupt`, `Command`, `Send`, `MemorySaver`, `InMemoryStore`) ·
LangChain (`@tool`, `ChatNVIDIA`, `ChatAnthropic`, `with_structured_output`, `InMemoryRateLimiter`) ·
a fallback chain of free LLM APIs (local router, NVIDIA Nemotron, Groq, Gemini, OpenRouter, Kilo; optional Claude) ·
Pydantic v2 · httpx · Streamlit · pytest.
