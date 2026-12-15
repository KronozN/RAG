"""
models/llm.py — LLM abstraction layer supporting Ollama and HuggingFace backends.

Research Note:
    Model abstraction is fundamental to sovereign AI deployment for emergency
    services. Australian emergency agencies operate under data sovereignty
    requirements (Privacy Act 1988; Australian Government Protective Security
    Policy Framework) that may preclude use of external cloud APIs during
    active incidents. This module supports fully on-premises deployment via
    Ollama, eliminating external data transmission.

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

from typing import Any

from config import (
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    HF_MODEL_ID,
    HF_DEVICE_MAP,
    HF_LOAD_IN_4BIT,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LOG_FILE,
    LOG_LEVEL,
)
from utils.logging import get_logger

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)


def load_model() -> Any:
    """
    Load and return the configured LLM based on LLM_PROVIDER setting.

    Supports:
        - 'ollama': Local Ollama server (recommended for development)
        - 'huggingface': HuggingFace Transformers (quantised, offline)

    Returns:
        LangChain-compatible LLM instance.

    Raises:
        ValueError: If LLM_PROVIDER is not recognised.
        RuntimeError: If model loading fails.
    """
    logger.info(f"Loading LLM | provider={LLM_PROVIDER} | model={OLLAMA_MODEL if LLM_PROVIDER == 'ollama' else HF_MODEL_ID}")

    if LLM_PROVIDER == "ollama":
        return _load_ollama()
    elif LLM_PROVIDER == "huggingface":
        return _load_huggingface()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{LLM_PROVIDER}'. "
            "Set LLM_PROVIDER to 'ollama' or 'huggingface' in .env"
        )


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
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except Exception as e:
        logger.error(f"LLM generation error: {e}")
        return f"[Generation Error]: {str(e)}"
