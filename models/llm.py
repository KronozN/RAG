"""
models/llm.py — LLM abstraction layer supporting Ollama, LM Studio and HuggingFace backends.

Research Note:
    Model abstraction is fundamental to sovereign AI deployment for emergency
    services. Australian emergency agencies operate under data sovereignty
    requirements (Privacy Act 1988; Australian Government Protective Security
    Policy Framework) that may preclude use of external cloud APIs during
    active incidents. This module supports fully on-premises deployment via
    Ollama or LM Studio, eliminating external data transmission.

    Qwen2.5-Instruct is selected as the primary model due to:
    - Strong instruction following with minimal hallucination on factual tasks
    - Competitive performance relative to model size (7B efficient on CPU)
    - Open-weight model enabling sovereign deployment without API dependency
    - Strong multilingual capability relevant to diverse Australian communities
    - Qwen3 (2025) further improves multi-step reasoning for complex queries

    4-bit quantisation (HuggingFace path) enables deployment on standard
    agency laptops (16GB RAM) without GPU requirement — important for
    regional and remote operations centres.

    Future Extension:
        - Streaming generation for real-time Streamlit token output
        - Multi-model routing (small model for speed, large for complexity)
        - vLLM backend for high-concurrency state EOC deployments
        - Fine-tuning pipeline on Australian emergency management corpora
        - Integration with Llama.cpp for ultra-low-resource edge deployment
"""

import re
from typing import Any, Iterator

from config import (
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    LMSTUDIO_BASE_URL,
    LMSTUDIO_MODEL,
    LMSTUDIO_API_KEY,
    HF_MODEL_ID,
    HF_DEVICE_MAP,
    HF_LOAD_IN_4BIT,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT_SECONDS,
    LOG_FILE,
    LOG_LEVEL,
)
from utils.logging import get_logger

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)


def load_model() -> Any:
    """
    Load and return the configured LLM based on LLM_PROVIDER setting.

    Supports:
        - 'ollama': Local Ollama server
        - 'lmstudio': Local LM Studio server (OpenAI-compatible API)
        - 'huggingface': HuggingFace Transformers (quantised, offline)

    Returns:
        LangChain-compatible LLM instance.

    Raises:
        ValueError: If LLM_PROVIDER is not recognised.
        RuntimeError: If model loading fails.
    """
    model_name = {
        "ollama": OLLAMA_MODEL,
        "lmstudio": LMSTUDIO_MODEL,
    }.get(LLM_PROVIDER, HF_MODEL_ID)
    logger.info(f"Loading LLM | provider={LLM_PROVIDER} | model={model_name}")

    if LLM_PROVIDER == "ollama":
        return _load_ollama()
    elif LLM_PROVIDER == "lmstudio":
        return _load_lmstudio()
    elif LLM_PROVIDER == "huggingface":
        return _load_huggingface()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{LLM_PROVIDER}'. "
            "Set LLM_PROVIDER to 'ollama', 'lmstudio' or 'huggingface' in .env"
        )


def strip_reasoning(text: str) -> str:
    """
    Remove the chain-of-thought block that thinking models (e.g. Qwen3
    *-thinking) emit before the answer, so only the final answer reaches
    the UI. Handles both '<think>...</think>answer' and the Qwen3-2507
    form where the chat template opens <think> and the output starts
    mid-reasoning with only a closing '</think>'.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if text.lstrip().startswith("<think>"):
        # Reasoning never closed: the token budget ran out mid-thought.
        return (
            "[Model ran out of tokens while reasoning — increase LLM_MAX_TOKENS in .env]"
        )
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class LMStudioLLM:
    """
    Minimal client for LM Studio's OpenAI-compatible server.

    Exposes the same `invoke(prompt) -> str` interface as the LangChain LLMs
    used for the other providers, plus `stream_events()`, which keeps the
    model's reasoning (LM Studio's `reasoning_content` field) apart from the
    answer so the UI can show progress while a thinking model reasons.
    """

    def __init__(self, base_url: str, model: str, api_key: str):
        import openai

        self.model = model
        # Fail fast if the server is down, but allow long generations: a local
        # thinking model can take over 15 minutes on one RAG answer.
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=openai.Timeout(LLM_TIMEOUT_SECONDS, connect=10.0),
        )

    def _messages(self, prompt: str) -> list[dict]:
        return [{"role": "user", "content": prompt}]

    def invoke(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(prompt),
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        return response.choices[0].message.content or ""

    def stream_events(self, prompt: str) -> Iterator[tuple[str, str]]:
        """Yield ("reasoning" | "answer", text) pieces as they are generated."""
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(prompt),
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None) or (
                (delta.model_extra or {}).get("reasoning_content")
            )
            if reasoning:
                yield "reasoning", reasoning
            if delta.content:
                yield "answer", delta.content


def stream_events(llm: Any, prompt: str) -> Iterator[tuple[str, str]]:
    """
    Stream a response from any configured provider as ("reasoning" | "answer",
    text) pieces. Providers that interleave reasoning inline as <think> tags
    are split here; callers should still apply strip_reasoning() to the joined
    answer, which also handles a missing opening tag.
    """
    if hasattr(llm, "stream_events"):
        yield from llm.stream_events(prompt)
        return

    in_think = False
    buffer = ""
    for chunk in llm.stream(prompt):
        buffer += chunk.content if hasattr(chunk, "content") else str(chunk)
        while buffer:
            tag = "</think>" if in_think else "<think>"
            idx = buffer.find(tag)
            if idx == -1:
                # Hold back a possible partial tag at the end of the buffer
                safe = len(buffer) - (len(tag) - 1)
                if safe <= 0:
                    break
                yield ("reasoning" if in_think else "answer"), buffer[:safe]
                buffer = buffer[safe:]
                break
            if idx:
                yield ("reasoning" if in_think else "answer"), buffer[:idx]
            buffer = buffer[idx + len(tag):]
            in_think = not in_think
    if buffer:
        yield ("reasoning" if in_think else "answer"), buffer


def _load_lmstudio() -> LMStudioLLM:
    """
    Load LLM via LM Studio's OpenAI-compatible local server.

    Requires LM Studio running with the server started (Developer tab →
    Start Server, default port 1234) and the target model downloaded.
    Inference stays fully on-device, same as the Ollama path.
    """
    try:
        import openai  # noqa: F401
    except ImportError as e:
        raise RuntimeError("openai package not installed. Run: pip install openai") from e

    logger.info(f"Connecting to LM Studio at {LMSTUDIO_BASE_URL} | model={LMSTUDIO_MODEL}")
    try:
        llm = LMStudioLLM(LMSTUDIO_BASE_URL, LMSTUDIO_MODEL, LMSTUDIO_API_KEY)
        # Lightweight check: list served models instead of a full generation,
        # since a thinking model can take a while to answer even "hello".
        served = [m.id for m in llm._client.with_options(timeout=10).models.list().data]
    except Exception as e:
        logger.error(f"LM Studio connection failed: {e}")
        raise RuntimeError(
            f"Could not connect to LM Studio at {LMSTUDIO_BASE_URL}. "
            "Open LM Studio, go to the Developer tab and start the server. "
            f"Error: {e}"
        ) from e

    if LMSTUDIO_MODEL not in served:
        raise RuntimeError(
            f"Model '{LMSTUDIO_MODEL}' is not available in LM Studio. "
            f"Available models: {', '.join(served) or 'none'}. "
            "Download it in LM Studio or set LMSTUDIO_MODEL in .env."
        )
    logger.info("LM Studio reachable and model available.")
    return llm


def _load_ollama() -> Any:
    """
    Load LLM via local Ollama inference server.

    Requires Ollama running locally with the target model pulled.
    Installation: https://ollama.ai
    Model pull: `ollama pull qwen2.5:7b-instruct`

    Returns:
        LangChain OllamaLLM instance.
    """
    try:
        from langchain_ollama import OllamaLLM

        llm = OllamaLLM(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_MAX_TOKENS,
        )

        # Warm-up check — simple ping to verify server responsiveness
        logger.info(f"Connecting to Ollama at {OLLAMA_BASE_URL} | model={OLLAMA_MODEL}")
        _ = llm.invoke("Hello, respond with OK.")
        logger.info("Ollama LLM loaded and responding.")
        return llm

    except ImportError as e:
        raise RuntimeError(
            "langchain-ollama not installed. Run: pip install langchain-ollama"
        ) from e
    except Exception as e:
        logger.error(f"Ollama connection failed: {e}")
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_BASE_URL}. "
            f"Ensure Ollama is running and '{OLLAMA_MODEL}' is pulled. "
            f"Error: {e}"
        ) from e


def _load_huggingface() -> Any:
    """
    Load Qwen model via HuggingFace Transformers with optional 4-bit quantisation.

    Suitable for offline deployment. Downloads model on first run.
    Subsequent runs load from local HuggingFace cache (~/.cache/huggingface).

    Returns:
        LangChain HuggingFacePipeline instance.
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
        from langchain_huggingface import HuggingFacePipeline

        logger.info(f"Loading HuggingFace model: {HF_MODEL_ID}")

        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, trust_remote_code=True)

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": HF_DEVICE_MAP,
        }

        if HF_LOAD_IN_4BIT:
            try:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                model_kwargs["quantization_config"] = bnb_config
                logger.info("4-bit quantisation (BitsAndBytes NF4) enabled.")
            except Exception as e:
                logger.warning(f"BitsAndBytes 4-bit not available: {e}. Loading in full precision.")

        model = AutoModelForCausalLM.from_pretrained(HF_MODEL_ID, **model_kwargs)

        hf_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            do_sample=LLM_TEMPERATURE > 0,
            return_full_text=False,
        )

        llm = HuggingFacePipeline(pipeline=hf_pipeline)
        logger.info(f"HuggingFace model loaded: {HF_MODEL_ID}")
        return llm

    except ImportError as e:
        raise RuntimeError(
            "HuggingFace dependencies missing. "
            "Run: pip install transformers accelerate bitsandbytes"
        ) from e
    except Exception as e:
        logger.error(f"HuggingFace model loading failed: {e}")
        raise RuntimeError(f"HuggingFace model load error: {e}") from e


def generate_response(llm: Any, prompt: str) -> str:
    """
    Generate a text response from the LLM given a formatted prompt string.

    Utility function for direct LLM calls outside the RAG chain
    (e.g., summary generation, classification tasks).

    Args:
        llm: Loaded LangChain LLM instance.
        prompt: Fully formatted prompt string.

    Returns:
        Generated response text.
    """
    try:
        response = llm.invoke(prompt)
        text = response.content if hasattr(response, "content") else str(response)
        return strip_reasoning(text)
    except Exception as e:
        logger.error(f"LLM generation error: {e}")
        return f"[Generation Error]: {str(e)}"
