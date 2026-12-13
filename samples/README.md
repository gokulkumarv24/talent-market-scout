# Sample runs

Two real runs of the agent against the live Adzuna API and the free NVIDIA-hosted LLM (default settings).

| Folder | Request | Behaviour |
|---|---|---|
| [`data_analyst_bangalore/`](data_analyst_bangalore/) | `Data Analyst, Bangalore` | clear request, goes straight through (no questions) |
| [`engineer_texas/`](engineer_texas/) | `Engineer, Texas` | ambiguous request, triggers the clarifying pause |

Each folder contains:

- `brief.json`: the structured brief (Pydantic `MarketBrief`)
- `brief.md`: the same brief as readable Markdown
- `questions.json`: the clarifying questions the agent asked and the answers given (empty for the clear run)
- `postings.json`: every analysed posting with the LLM's extraction (the evidence behind every number)
- `run_log.txt`: the agent's steps (nodes visited, tool calls, batches)

## Regenerating

```bash
python -m talent_scout "Data Analyst, Bangalore" --out samples/data_analyst_bangalore
python -m talent_scout "Engineer, Texas" --out samples/engineer_texas
# at the pause, answer e.g. "Software engineer" and "Austin"
```

Results change daily because postings are live.
