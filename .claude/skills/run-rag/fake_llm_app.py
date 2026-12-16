"""
Streamlit entry point that runs app.py with a canned, instant LLM.

For checking the UI without LM Studio/Ollama (a real local thinking model
takes 1-20 minutes per answer). Everything else is real: data loading,
embeddings, Chroma index, retrieval, prompts, streaming UI.

    .venv/bin/python -m streamlit run .claude/skills/run-rag/fake_llm_app.py
"""

import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import models.llm  # noqa: E402


class CannedLLM:
    """Streams a short reasoning phase, then an answer citing Source 1."""

    def invoke(self, prompt: str) -> str:
        return "".join(t for k, t in self.stream_events(prompt) if k == "answer")

    def stream_events(self, prompt: str):
        for word in "Checking the retrieved sources for the query".split():
            time.sleep(0.05)
            yield "reasoning", word + " "
        reply = (
            "**OPERATIONAL SUMMARY:**\n"
            "[FAKE LLM] Canned answer; retrieval above is real [Source 1].\n\n"
            "**SOURCES REFERENCED:**\n[Source 1]"
        )
        for line in reply.splitlines(keepends=True):
            time.sleep(0.05)
            yield "answer", line


models.llm.load_model = lambda: CannedLLM()
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
