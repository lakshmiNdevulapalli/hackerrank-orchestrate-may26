# Support Triage Agent

This agent triages support tickets across three domains: HackerRank, Claude, and Visa.

## Setup

1.  **Environment Variables**: Create a `.env` file in the root directory and add your OpenAI API key:
    ```
    OPENAI_API_KEY=your_key_here
    ```

2.  **Dependencies**: Install the pinned Python packages:
    ```bash
    pip install -r code/requirements.txt
    ```

## How to Run

Execute the main script from the root directory:
```bash
python3 code/main.py
```

The script will:
1.  Load and parse all Markdown support articles from the `data/` directory.
2.  Build a vector index using FAISS and OpenAI's `text-embedding-3-small` model.
3.  Process each ticket in `support_issues/support_issues.csv`.
4.  Classify the issue and retrieve relevant documentation.
5.  Generate a grounded response or decide to escalate.
6.  Save the results to `support_issues/output.csv`.

## Architecture

- **Ingestion** (`Document` / `load_all_docs`): Parses Markdown with YAML frontmatter. Each doc is tagged with a normalized `product_area` derived from its top-level folder (e.g. `data/hackerrank/screen/...` → `Screen`, `data/claude/claude-api-and-console/...` → `Claude API and Console`). Visa docs additionally carry an `audience` (`consumer`, `merchant`, `small_business`) so cardholder questions don't get answered with merchant-incident playbooks.
- **Indexing** (`Indexer`): Documents are chunked (4000 chars, 200 overlap), embedded with `text-embedding-3-small`, and stored in a FAISS inner-product index over L2-normalized vectors (cosine similarity). Chunks map back to source documents at query time so duplicates from the same article are collapsed.
- **Triage** (`TriageAgent`):
    1. **Classify** — one LLM call extracts `company`, `audience` (Visa), and `request_type`, plus a `needs_human_action` flag. Outputs are validated against allowed values; unknowns are coerced.
    2. **Retrieve** — top-k chunks filtered by company and (for Visa) audience.
    3. **Generate** — a second LLM call writes a grounded answer. The prompt enforces "use only the docs", forbids fabricated URLs/policies, and routes tickets requiring human intervention (indicated by the `needs_human_action` flag) to `escalated` even if docs partially match. Invalid tickets short-circuit to a templated reply.
- **Determinism**: `seed=42`, `temperature=0`, pinned model (`gpt-4o`).
- **Resilience**: `_retry` wraps embedding and chat calls with exponential backoff.

## Output

`support_issues/output.csv` preserves the input columns (`Issue`, `Subject`, `Company`) and appends `status`, `product_area`, `response`, `justification`, `request_type`.
