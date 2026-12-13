# Talent Market Scout Agent: write-up

## Architecture

A LangGraph `StateGraph` with 12 nodes over one typed state (`ScoutState`: a `TypedDict` of Pydantic models,
with reducers where several nodes or parallel branches write). The design rule is **the LLM reads, code counts**.
The LLM parses the request, plans the search, chooses which searches to run, extracts per-posting attributes and
writes prose. Python computes every count, median, percentile and share, and turns each into a `Fact` with a
posting count and a confidence tag. Every insight must cite a fact id; code copies the fact's confidence and
count, and replaces any sentence containing a number that is in no fact. "Every number traces back to real
postings" is therefore enforced by the code, not just asked of the prompt. `postings.json` is the evidence trail.

The two decisions are conditional edges: `route_after_assess` (clear: plan, otherwise clarify) and
`route_after_fetch` (enough relevant postings: analyse, otherwise broaden at most twice, along a fixed ladder
of broader titles, longer dates, then a wider area). The jobs API is a `@tool` bound to the model; it returns a
summary to the model and the postings to state as an artifact. Analysis fans out with `Send`. The LLM is an
ordered **fallback chain of free providers** (local router, NVIDIA Nemotron, Groq, Gemini, OpenRouter, a
keyless gateway). Dead routes are skipped, and malformed output is retried, then re-asked as plain JSON, then
sent to the next route. I chose free providers so anyone can run it at no cost; because they are less
reliable, every decision that matters is enforced in code.

## Human-in-the-loop

`clarify` calls `interrupt()` with 1-3 questions when `assess_request` finds the role or location ambiguous
("Engineer", "Texas"). The checkpointer (`MemorySaver`) stores the run under its `thread_id`.
`Command(resume=answers)` on the same thread re-enters `clarify`, which appends the answers to `qa_log` and
loops back to `assess_request`. That loop handles vague answers: at most 2 rounds, then the most common
interpretation is used and written into the brief's assumptions. Code overrides an LLM "clear" verdict when
the role, location or a covered country is missing. An optional second pause, `review_plan`, lets the user
approve, edit (validated and clamped) or re-plan the search. Currency and country persist across runs in a
LangGraph `Store`.

## Failure modes (honest)

- **Free models are the weakest link.** They misjudge borderline requests, over- or under-extract skills and
  stop searching early. Two of my first default models were retired mid-project (HTTP 410). The fallback
  chain keeps runs alive, but answers may come from a weaker model, and from different models within a run.
- **Results vary between runs.** The same request on the same day gave 43, 42 and 68 relevant postings,
  because per-posting relevance judgements vary. A run is reproducible from its own `postings.json`; separate
  runs are not identical.
- **Thin source text.** Adzuna snippets are capped at 500 characters, mostly company introductions, so skill
  counts are lower bounds and pay written only in the full ad is missed.
- **The outlook is demand-only.** Postings show employer demand, not candidate supply, so a genuinely scarce
  skill in a quiet market is invisible.
- **Thin pay data in some markets.** Fewer than 10% of Bangalore Data Analyst postings disclose pay, so the brief
  declines to give a band and tags the median Low. Period inference for unlabelled amounts is heuristic.
- **The number guard is lexical.** It catches invented numbers, not a real number attached to the wrong claim.
- **State is in memory.** A paused run does not survive a process restart.

Running live exposed problems that the offline tests missed, all now fixed and covered by tests:
- **Sampling bias:** a newest-first sample made 100% of postings look under a week old. Truncation is now
  detected; recency is tagged Low and the API's market total is reported.
- **Inferred skills:** SQL was reported in 58% of postings when about 12% mention it. A skill now counts only if
  it is written in the ad; the final Bangalore run dropped 82 inferred skills.
- **Early stop:** the model fetched only page 1. Code now tops up pages while under target.
- **Smaller issues:** a model-invented currency saved as a preference, generic "skills" such as "software
  development", one employer's ad title chosen as the recommended title, and an empty verdict from a weak model.

## What's next

1. Full job descriptions (where publisher terms allow) for complete skill and pay extraction.
2. Supply-side signals (applicant or talent-pool data from Joveo campaigns) so the outlook measures scarcity.
3. An eval set of 30+ hand-checked briefs to tune thresholds and outlook weights, and to measure run-to-run
   variance; LangSmith tracing; a persistent checkpointer.
4. Trend context (Adzuna salary and vacancy history) and comparison across nearby locations.
