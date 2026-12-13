# Talent Market Scout Agent: write-up

## Architecture

The agent is a LangGraph `StateGraph` with 12 nodes over one typed state (`ScoutState`, a `TypedDict` of
Pydantic models). I split the work along one line: **the LLM reads, code counts.** The LLM (an ordered fallback chain of
free APIs, led by NVIDIA Nemotron 3 Ultra; Claude is a one-setting switch) parses the
request, plans the search, decides which searches to run, extracts per-posting attributes and writes
prose. Python does every count, median, percentile and share. Each computed number becomes a `Fact`
with an id, a posting count and a confidence tag. The brief-writer must cite a fact id for every
insight. Code copies the confidence and count from the fact, and replaces any statement containing a
number that appears in no fact. This makes "every number traces back to real postings" a property of
the code rather than a request in a prompt. `postings.json` in each run is the evidence trail.

Routing lives in the graph, not inside nodes: `route_after_assess` (clear → plan, else clarify) and
`route_after_fetch` (enough relevant postings → analyse, else broaden, at most twice) are conditional
edges. Broadening is a fixed ladder (broader titles and a longer date range, then a wider location),
so it is predictable and visible in the run notes. Analysis fans out with `Send`, one branch per 25
postings, run in parallel. Fields written by several branches have reducers (`postings` merges with
id-dedupe; `batch_results` appends and can be reset). The jobs API is a `@tool` bound to the model,
returning a summary to the model and the full postings as an artifact, so hundreds of ads never enter
the conversation. Structured output uses the provider's constrained decoding (NVIDIA `guided_json`),
with a plain-JSON fallback validated by Pydantic, then retries and a fallback model. I chose a free
provider so the project costs nothing to run; because open models are less reliable, the design keeps
every decision that matters (routing rules, numbers, confidence) in code.

## Human-in-the-loop

The pause is the `clarify` node. When `assess_request` finds the role or location ambiguous ("Engineer",
"Texas"), `interrupt()` stores the run in the `MemorySaver` checkpointer under the thread id and hands
1-3 questions to the CLI or UI. `Command(resume=answers)` on the same thread re-enters `clarify`.
`interrupt()` now returns the answers, which are appended to `qa_log`, and the graph returns to
`assess_request`, which re-parses the request with them. This loop is how vague answers are handled:
at most 2 rounds, after which the agent picks the most common interpretation and writes it into the
brief's assumptions instead of asking forever. The clarity verdict is the LLM's, but code overrides it
when the role, location or a covered country is missing. An optional second pause (`review_plan`)
lets the user approve, edit (validated and clamped) or re-plan the search before any API calls.
Preferences such as currency persist across runs in a LangGraph `Store`.

## Failure modes (honest)

- **A free open model is the weakest link.** Nemotron misjudges borderline requests and misses or
  over-extracts skills more often than a frontier model, and sometimes sends malformed tool arguments or
  stops searching early. Free catalog models are also retired without notice (both of my first
  choices were). The ordered fallback chain across free providers absorbs this: dead routes are skipped for
  the rest of the run. But results can then come from a weaker model, and different calls in one run may be
  answered by different models. Code-enforced rules, retries, the fallback model and direct-search fallbacks keep
  the run from failing, but they cannot make extraction as accurate as a stronger model.

- **Thin text.** Adzuna returns description snippets of about 500 characters, so skill counts are lower
  bounds and pay written only in the full ad is missed. Skills near the top of an ad are over-represented.
- **Outlook is demand-only.** Postings show employer demand, not candidate supply. "Hard to fill" is a
  demand-pressure heuristic (volume, competing employers, posting rate, reposts, seniority). It
  cannot detect a genuinely scarce skill in a quiet market.
- **Pay quality depends on the market.** Disclosure is low in some countries (India especially), so the
  median can rest on a small, skewed subset. The brief shows the disclosure share and lowers confidence,
  but a reader can still over-trust one number. Period inference for unlabelled amounts is heuristic.
- **Relevance is two-stage and imperfect.** The gate uses title matching, which can over-count adjacent
  roles; the LLM then judges relevance per posting, and its verdict varies at the margin.
- **Clarity judgements vary.** The LLM may treat a borderline request (for example a state name) as clear on one run
  and ambiguous on another. Code only enforces the hard cases.
- **The number guard is lexical.** It catches invented numbers, but not a real number attached to the wrong claim.
- **State is in memory.** A paused run does not survive a process restart.

**Observed in the live runs (13 Dec 2026)** (the first four are fixed, the last two are open):
- A weak upstream behind the free router returned an empty "unclear" verdict for "Data Analyst, Bangalore", so
  the agent asked a pointless question. *Fixed:* an "unclear" verdict that names nothing unclear is rejected as malformed.
- A model filled in "INR" unasked and it was saved as the user's currency preference. *Fixed:* a currency is kept
  only if the user wrote it.
- Free models listed "software development" and "cloud infrastructure" as skills, which then led the JD advice.
  *Fixed:* generic phrases that only restate the role are dropped; a deterministic skill scan adds what the model missed.
- **Sampling bias.** For "Software Engineer, Austin" the brief said 100% of postings were under a week old. The
  API returns newest-first and Austin has far more ads than we fetch, so the sample was all recent ads. *Fixed:* when
  a search is truncated, the brief reports the API's market total, recency is tagged Low with a warning, and
  recency no longer feeds the outlook.
- The recommended title was one employer's ad title, reposted 11 times. *Fixed:* titles are normalised and
  ranked by the number of distinct employers using them.
- The outlook reason contradicted its rating ("Favourable", yet "employers vying for talent"). *Fixed* in the prompt.
- **Open:** relevance is not stable. The same request on the same day gave 43, 42 and 68 relevant postings across
  three runs, because the LLM's per-posting relevance judgement varies, and so does which model answers. Counts
  are reproducible within a run (`postings.json`), not across runs.
- **Open:** pay data is thin in India. Only 4 of 68 Bangalore postings disclosed pay, so the brief correctly
  declines to recommend a band, and the median is tagged Low.

## What's next

1. Fetch full job descriptions (where publisher terms allow) to make skill and pay extraction complete.
2. Add supply-side signals (talent-pool or applicant data from Joveo campaigns) so the outlook measures
   scarcity instead of inferring it.
3. Persist checkpoints (SQLite/Postgres) and add LangSmith tracing; build an eval set of 30+ requests
   with hand-checked briefs to tune the confidence thresholds and outlook weights against real outcomes.
4. Add trend context (Adzuna salary and vacancy history) and comparison across nearby locations.
5. Cache searches per (title, location, day) to cut API calls and cost on repeated requests.
