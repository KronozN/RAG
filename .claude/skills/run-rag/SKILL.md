---
name: run-rag
description: Run, start, stop, test, screenshot and drive the First Responder RAG Streamlit app (LM Studio / Ollama Qwen + ChromaDB). Use when asked to launch the app, submit a query through the UI, check a UI or retrieval change in the real app, take a screenshot, or run the test suite.
---

Streamlit app (`app.py`) over a ChromaDB index of `data/`, answered by a local
LLM (LM Studio by default). Drive it with
`.claude/skills/run-rag/driver.py`: it starts or stops the server and uses
headless Chromium (Playwright) to initialise the system, submit a query, print
the rendered answer and save a screenshot. All paths are relative to the repo
root. Verified on macOS (Apple Silicon) with Python 3.11 in `.venv`.

## Prerequisites

- `.venv` with the project requirements (Python 3.11). Use `uv` because the venv has no `pip`:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

- Driver-only tooling. It is **not** in requirements.txt, so install it once:

```bash
uv pip install --python .venv/bin/python playwright pytest
.venv/bin/python -m playwright install chromium
```

- For real answers: LM Studio running with its server started (Developer tab
  → Start Server) and the model from `.env` (`LMSTUDIO_MODEL`) downloaded.
  Check:

```bash
curl -s -m 3 http://localhost:1234/v1/models
```

## Run (agent path)

Use the fake LLM to check UI, retrieval or filter changes. It returns in
seconds, and everything except the model's text is real:

```bash
D=.claude/skills/run-rag/driver.py
.venv/bin/python $D start --fake-llm
.venv/bin/python $D query "List closed roads affecting responders." --shot closed-roads
.venv/bin/python $D query "What flood risks are there?" --mode risk_prediction --location Dubbo --shot dubbo-risk
.venv/bin/python $D shot home
.venv/bin/python $D stop
```

To use the real model (LM Studio), run `start` without `--fake-llm`. Expect
**minutes** per query (see Gotchas). Run the query in the background, since
it prints a progress line every 30 s:

```bash
.venv/bin/python $D start
.venv/bin/python -u $D query "What evacuation zones are currently active?" --shot real-evacuation
```

| command | what it does |
|---|---|
| `start [--fake-llm]` | launches Streamlit on :8501 in a new process group and waits for `/_stcore/health` |
| `query TEXT [--mode M] [--location L] [--severity S] [--timeout SEC] [--shot NAME]` | fresh browser session → INITIALISE SYSTEM → set filters/mode → submit → prints answer + citations → full-page screenshot |
| `shot [NAME]` | screenshot of the landing page |
| `stop` | kills the process group recorded in `/tmp/rag-streamlit.pid` |

Screenshots go to `/tmp/rag-shots/NAME.png` and the server log to
`/tmp/rag-streamlit.log`. **Open the screenshot and look at it**, because
contrast and theme bugs only show up there.

Modes are `situational_awareness` (default), `risk_prediction` and
`agency_deployment`. An off-topic query, or a filter that matches nothing,
prints a "No documents…" message instead of an answer. That's by design.

## Direct invocation (no UI)

For changes in `ingestion/`, `rag/` or `models/`, call the pipeline directly.
No LLM involved:

```bash
.venv/bin/python -c "
from ingestion.loader import load_all_documents
from ingestion.chunking import chunk_documents
from ingestion.embeddings import get_embedding_model, build_vector_store
from rag.retriever import retrieve
vs = build_vector_store(chunk_documents(load_all_documents()), get_embedding_model())
for d in retrieve('List closed roads affecting responders.', vs):
    print(d.metadata['source_type'], d.metadata['location'])
"
```

## Run (human path)

```bash
.venv/bin/python -m streamlit run app.py   # opens http://localhost:8501; Ctrl-C to stop
```

## Test

```bash
.venv/bin/python -m pytest -p no:cacheprovider
```

55 tests, about 15 s. They need no LLM server (a fake LLM and a temporary
Chroma index), and they include a headless `streamlit.testing` run of the UI flow.

## Gotchas

- **`.venv/bin/streamlit` fails with `bad interpreter: /Users/c2nkmi/Desktop/RAG/.venv/bin/python`.**
  The project folder was moved after the venv was created, so every console
  script's shebang is stale. Always use `.venv/bin/python -m <tool>`
  (streamlit, pytest, playwright). The driver already does this.
- **Thinking-model latency is real, not a hang.** With `qwen/qwen3-4b-thinking-2507`
  on this Mac, one RAG answer took 80 s, 9 min and 18 min for the three modes.
  LM Studio serves **one request at a time**, so a second query (or a test
  probe) queues behind the first and both look stuck. Don't hit LM Studio
  concurrently, and give `query` the default `--timeout 1800`.
- **LM Studio returns reasoning in `reasoning_content` and the answer in
  `content`** when streaming. `models/llm.py` (`LMStudioLLM.stream_events`)
  depends on this split for the live "reasoning… N tokens" progress. If the
  answer area stays empty for a long time, the model is still reasoning.
- **pytest becomes very slow while LM Studio is generating.** Both compete for the CPU
  (14 s idle vs. about 10 min under load). Run tests when the model is idle.
- **Streamlit text_area only commits on blur or Ctrl+Enter.** The driver presses
  Control+Enter after `fill` before clicking SUBMIT. Without that, the submit
  can race and run with an empty query.
- **The index rebuilds itself** when data, metadata or the embedding model
  change (fingerprint in `vector_store/chroma_db/index_fingerprint.txt`). The
  first init after such a change takes longer. Delete `vector_store/` only if
  the files are corrupted.
- **`start` refuses to switch modes while running.** Run `stop` before
  switching between `--fake-llm` and the real model.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'playwright'`** on `query` or `shot`
  (`start` still succeeds): the driver tooling isn't in the venv. Run the two
  driver-only install commands under Prerequisites, then re-run. The
  server from `start` keeps running, so there's no need to restart it.
- **`initialisation failed: … Could not connect to LM Studio`**: the LM Studio
  server isn't started. Start it (Developer tab), check it with the `curl` above,
  then re-run `query`. `/tmp/rag-shots/<shot>-init-failed.png` shows the error.
- **`Model '…' is not available in LM Studio`**: `LMSTUDIO_MODEL` in `.env`
  doesn't match an id from `/v1/models`. Copy the exact id.
- **Answer says "used its whole token budget reasoning"**: raise `LLM_MAX_TOKENS`
  in `.env` (4096 works for the 4B thinking model) and `stop`/`start`.
