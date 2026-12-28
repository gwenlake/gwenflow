from typing import NotRequired, Optional, TypedDict


class ModelPricing(TypedDict):
    """US dollars per MILLION tokens, the format of `Agent.pricing`."""

    input: float
    output: float
    cache_read: NotRequired[float]
    cache_write: NotRequired[float]


class ModelInfo(TypedDict):
    context_window: int
    reasoning: bool
    pricing: NotRequired[ModelPricing]
    """Filled from `PRICING`. Missing when the model has no public rate."""


def _usd(
    input: float, output: float, cache_read: Optional[float] = None, cache_write: Optional[float] = None
) -> ModelPricing:
    pricing: ModelPricing = {"input": input, "output": output}
    if cache_read is not None:
        pricing["cache_read"] = cache_read
    if cache_write is not None:
        pricing["cache_write"] = cache_write
    return pricing


# Last verified: 2026-12-27
# Keys are lowercase: `lookup_model_info` lowercases the requested name before
# matching, so `Qwen/Qwen3.6-35B-A3B` finds `qwen3.6-35b-a3b`.
MODELS: dict[str, ModelInfo] = {
    # --- OPENAI ---
    "gpt-6.3-astra": {"context_window": 1050000, "reasoning": True},  # 2026-12-11, flagship
    "gpt-6.2-astra": {"context_window": 1050000, "reasoning": True},  # 2026-11-17
    "gpt-6.2-sol": {"context_window": 1050000, "reasoning": True},  # 2026-11-17
    "gpt-6.1-terra": {"context_window": 1050000, "reasoning": True},  # 2026-10-26
    "gpt-6.1-sol": {"context_window": 1050000, "reasoning": True},  # 2026-09-29
    "gpt-6-astra": {"context_window": 1050000, "reasoning": True},  # 2026-09-04
    "gpt-6-sol": {"context_window": 1050000, "reasoning": True},  # 2026-09-22
    "gpt-6-luna": {"context_window": 1050000, "reasoning": True},  # 2026-09-22
    "gpt-6.2-cyber": {"context_window": 1050000, "reasoning": True},  # 2026-12-21, trusted access only
    "gpt-6-cyber": {"context_window": 1050000, "reasoning": True},  # trusted access only
    "gpt-5.6": {"context_window": 1050000, "reasoning": True},  # alias -> gpt-5.6-sol
    "gpt-5.6-cyber": {"context_window": 400000, "reasoning": True},  # trusted access only
    "gpt-5.6-sol": {"context_window": 1050000, "reasoning": True},
    "gpt-5.6-terra": {"context_window": 1050000, "reasoning": True},
    "gpt-5.6-luna": {"context_window": 1050000, "reasoning": True},
    "gpt-5.5-pro": {"context_window": 1050000, "reasoning": True},
    "gpt-5.5": {"context_window": 1050000, "reasoning": True},  # retired from ChatGPT, API unchanged
    "gpt-5.4-pro": {"context_window": 1050000, "reasoning": True},
    "gpt-5.4": {"context_window": 1050000, "reasoning": True},
    "gpt-5.4-mini": {"context_window": 400000, "reasoning": True},
    "gpt-5.4-nano": {"context_window": 400000, "reasoning": True},  # shuts down 2027-04-01
    "gpt-5.3-codex": {"context_window": 400000, "reasoning": True},  # shuts down 2027-04-01
    "gpt-5.2-pro": {"context_window": 400000, "reasoning": True},
    "gpt-5.2": {"context_window": 400000, "reasoning": True},
    "gpt-5.1": {"context_window": 400000, "reasoning": True},  # shuts down 2027-04-01
    "gpt-5": {"context_window": 400000, "reasoning": True},  # shut down 2026-12-11
    "gpt-5-mini": {"context_window": 400000, "reasoning": True},  # shut down 2026-12-11
    "gpt-5-nano": {"context_window": 400000, "reasoning": True},  # shut down 2026-12-11
    "gpt-4.5": {"context_window": 128000, "reasoning": False},  # retired from API 2025-07-14
    "gpt-4.1": {"context_window": 1047576, "reasoning": False},  # shuts down 2027-01-14
    "gpt-4.1-mini": {"context_window": 1047576, "reasoning": False},  # shuts down 2027-01-14
    "gpt-4.1-nano": {"context_window": 1047576, "reasoning": False},  # shut down 2026-10-23
    "gpt-4o": {"context_window": 128000, "reasoning": False},  # shuts down 2027-01-14
    "gpt-4o-mini": {"context_window": 128000, "reasoning": False},  # shuts down 2027-01-14
    "o1": {"context_window": 200000, "reasoning": True},  # shut down 2026-10-23
    "o1-preview": {"context_window": 128000, "reasoning": True},  # retired from API 2025-07-28
    "o1-mini": {"context_window": 128000, "reasoning": True},  # retired from API 2025-10
    "o3": {"context_window": 200000, "reasoning": True},  # shut down 2026-12-11
    "o3-pro": {"context_window": 200000, "reasoning": True},  # shut down 2026-12-11
    "o3-mini": {"context_window": 200000, "reasoning": True},  # shut down 2026-10-23
    # not an API model id: use o3-mini with reasoning_effort="high"
    "o3-mini-high": {"context_window": 200000, "reasoning": True},
    "o4-mini": {"context_window": 200000, "reasoning": True},  # shut down 2026-10-23
    # --- ANTHROPIC ---
    "claude-fable-5-2": {"context_window": 1000000, "reasoning": True},  # 2026-11-09, thinking always on
    "claude-fable-5-1": {"context_window": 1000000, "reasoning": True},  # 2026-09-01, thinking always on
    "claude-fable-5": {"context_window": 1000000, "reasoning": True},  # thinking always on
    "claude-mythos-5-2": {"context_window": 1000000, "reasoning": True},  # 2026-11-09, limited availability
    "claude-mythos-5-1": {"context_window": 1000000, "reasoning": True},  # 2026-10-06, trusted access only
    "claude-mythos-5": {"context_window": 1000000, "reasoning": True},  # Project Glasswing only
    "claude-mythos-preview": {"context_window": 1000000, "reasoning": True},  # -> claude-mythos-5
    "claude-opus-5-6": {"context_window": 1000000, "reasoning": True},  # 2026-12-21, thinking always on
    "claude-opus-5-5": {"context_window": 1000000, "reasoning": True},  # 2026-09-22, thinking always on
    "claude-opus-5": {"context_window": 1000000, "reasoning": True},  # thinking on by default
    "claude-opus-4-8": {"context_window": 1000000, "reasoning": True},
    "claude-opus-4-7": {"context_window": 1000000, "reasoning": True},
    "claude-opus-4-6": {"context_window": 1000000, "reasoning": True},
    "claude-opus-4-5": {"context_window": 200000, "reasoning": True},  # deprecated, retires 2027-01-22
    "claude-opus-4-5-20251101": {"context_window": 200000, "reasoning": True},
    "claude-opus-4-1": {"context_window": 200000, "reasoning": True},  # retired 2026-08-05
    "claude-opus-4-1-20250805": {"context_window": 200000, "reasoning": True},
    "claude-opus-4-0": {"context_window": 200000, "reasoning": True},  # retired 2026-06-15
    "claude-opus-4-20250514": {"context_window": 200000, "reasoning": True},
    "claude-sonnet-5-6": {"context_window": 1000000, "reasoning": True},  # 2026-12-21, thinking always on
    "claude-sonnet-5-5": {"context_window": 1000000, "reasoning": True},  # 2026-09-28, adaptive thinking
    "claude-sonnet-5": {"context_window": 1000000, "reasoning": True},  # thinking on by default
    "claude-sonnet-4-6": {"context_window": 1000000, "reasoning": True},
    "claude-sonnet-4-5": {"context_window": 200000, "reasoning": True},  # retired 2026-11-30
    "claude-sonnet-4-5-20250929": {"context_window": 200000, "reasoning": True},
    "claude-sonnet-4-0": {"context_window": 200000, "reasoning": True},  # retired 2026-06-15
    "claude-sonnet-4-20250514": {"context_window": 200000, "reasoning": True},
    "claude-haiku-5-5": {"context_window": 1000000, "reasoning": True},  # 2026-10-07, adaptive thinking
    "claude-haiku-4-5": {"context_window": 200000, "reasoning": True},
    "claude-haiku-4-5-20251001": {"context_window": 200000, "reasoning": True},
    "claude-3-7-sonnet-20250219": {"context_window": 200000, "reasoning": True},  # retired 2026-02-19
    "claude-3-5-sonnet-20241022": {"context_window": 200000, "reasoning": False},  # retired 2025-10-28
    "claude-3-5-haiku-20241022": {"context_window": 200000, "reasoning": False},  # retired 2026-02-19
    "claude-3-opus-20240229": {"context_window": 200000, "reasoning": False},  # retired 2026-01-05
    "claude-3-haiku-20240307": {"context_window": 200000, "reasoning": False},  # retired 2026-04-20
    # --- GOOGLE ---
    "gemini-4-carbon": {"context_window": 1048576, "reasoning": True},  # 2026-11-10, flagship
    "gemini-4-neon": {"context_window": 1048576, "reasoning": True},  # 2026-11-18
    "gemini-helium": {"context_window": 1048576, "reasoning": True},  # 2026-12-18, succeeds gemini-4-hydrogen
    "gemini-4-hydrogen": {"context_window": 1048576, "reasoning": True},  # 2026-11-12
    "gemini-4-argon": {"context_window": 1048576, "reasoning": True},  # deprecated, routed to gemini-4-carbon
    "gemini-3.8-flash": {"context_window": 1048576, "reasoning": True},  # 2026-09
    "gemini-3.7-flash": {"context_window": 1048576, "reasoning": True},  # routed to gemini-3.8-flash
    "gemini-3.6-flash": {"context_window": 1048576, "reasoning": True},  # 2026-07, previous-generation Flash
    "gemini-3.5-flash": {"context_window": 1048576, "reasoning": True},  # routed to gemini-3.6-flash
    "gemini-3.5-flash-lite": {"context_window": 1048576, "reasoning": True},
    "gemini-3.1-pro": {"context_window": 1048576, "reasoning": True},
    "gemini-3.1-pro-preview": {"context_window": 1048576, "reasoning": True},
    "gemini-3.1-flash-lite": {"context_window": 1048576, "reasoning": True},  # shuts down 2027-05-07
    "gemini-3.1-flash-lite-preview": {"context_window": 1048576, "reasoning": True},  # shut down
    "gemini-3-flash": {"context_window": 1048576, "reasoning": True},
    "gemini-3-flash-preview": {"context_window": 1048576, "reasoning": True},
    "gemini-2.5-pro": {"context_window": 1048576, "reasoning": True},  # routed to gemini-3.8-flash
    "gemini-2.5-flash": {"context_window": 1048576, "reasoning": True},  # routed to gemini-3.5-flash-lite
    "gemini-2.5-flash-lite": {"context_window": 1048576, "reasoning": True},
    "gemini-2.0-pro": {"context_window": 2097152, "reasoning": False},
    "gemini-2.0-flash": {"context_window": 1048576, "reasoning": False},  # shut down 2026-06-01
    "gemini-2.0-flash-lite": {"context_window": 1048576, "reasoning": False},  # shut down 2026-06-01
    "gemini-2.0-flash-thinking": {"context_window": 1048576, "reasoning": True},
    "gemini-1.5-pro": {"context_window": 2097152, "reasoning": False},
    "gemini-1.5-flash": {"context_window": 1048576, "reasoning": False},
    # --- GOOGLE (open models) ---
    "gemma-4-31b": {"context_window": 262144, "reasoning": True},
    "gemma-4-26b-a4b": {"context_window": 262144, "reasoning": True},
    "gemma-4-e4b": {"context_window": 131072, "reasoning": True},
    "gemma-4-e2b": {"context_window": 131072, "reasoning": True},
    "gemma-3-27b-it": {"context_window": 131072, "reasoning": False},
    "gemma-3-12b-it": {"context_window": 131072, "reasoning": False},
    "gemma-3-4b-it": {"context_window": 131072, "reasoning": False},
    "gemma-3-1b-it": {"context_window": 32768, "reasoning": False},
    # --- DEEPSEEK ---
    # Dated builds (deepseek-v4-flash-0731, deepseek-v4-pro-0813, deepseek-v4.1-flash-1017...)
    # resolve to these entries through the prefix rule of `lookup_model_info`.
    "deepseek-flash": {"context_window": 1000000, "reasoning": True},  # current Flash (V4.1), thinking optional
    "deepseek-v4.1-flash": {"context_window": 1000000, "reasoning": True},  # same model, name used by routers
    "deepseek-v4-pro": {"context_window": 1000000, "reasoning": True},
    "deepseek-v4-flash": {"context_window": 1000000, "reasoning": True},  # retired 2026-09-10, routed to V4.1 Flash
    "deepseek-chat": {"context_window": 128000, "reasoning": False},  # deprecated 2026-07-24
    "deepseek-reasoner": {"context_window": 128000, "reasoning": True},  # deprecated 2026-07-24
    # --- XAI ---
    "grok-4.7": {"context_window": 500000, "reasoning": True},  # 2026-09-21
    "grok-4.6": {"context_window": 500000, "reasoning": True},  # 2026-08-12
    "grok-4.5": {"context_window": 500000, "reasoning": True},  # configurable reasoning effort
    "grok-4.3": {"context_window": 1000000, "reasoning": False},
    "grok-4.20-0309-reasoning": {"context_window": 1000000, "reasoning": True},
    "grok-4.20-0309-non-reasoning": {"context_window": 1000000, "reasoning": False},
    "grok-4.20-multi-agent-0309": {"context_window": 1000000, "reasoning": False},
    "grok-build-0.1": {"context_window": 256000, "reasoning": False},  # no longer listed by xAI
    # --- META (open weights) ---
    # Scout advertises 10M; most providers serve far less (often 128k-1M).
    "llama-4-scout": {"context_window": 10485760, "reasoning": False},
    "llama-4-maverick": {"context_window": 1048576, "reasoning": False},
    "llama-3.3-70b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.3-8b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.2-90b-vision-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.2-11b-vision-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.2-3b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.2-1b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.1-405b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.1-70b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3.1-8b-instruct": {"context_window": 131072, "reasoning": False},
    "llama-3-70b-instruct": {"context_window": 8192, "reasoning": False},
    "llama-3-8b-instruct": {"context_window": 8192, "reasoning": False},
    # Groq-hosted aliases
    "llama-3.3-70b-versatile": {"context_window": 131072, "reasoning": False},
    "llama-3.1-70b-versatile": {"context_window": 131072, "reasoning": False},  # decommissioned on Groq
    "llama-3.1-8b-instant": {"context_window": 131072, "reasoning": False},
    # --- MISTRAL ---
    "open-mistral-7b": {"context_window": 32768, "reasoning": False},
    "open-mixtral-8x7b": {"context_window": 32768, "reasoning": False},
    "open-mistral-nemo": {"context_window": 128000, "reasoning": False},
    "codestral-2508": {"context_window": 256000, "reasoning": False},  # deprecated, retires 2026-12-31
    "codestral-latest": {"context_window": 256000, "reasoning": False},  # -> codestral-2508
    "codestral-2501": {"context_window": 256000, "reasoning": False},
    # Mistral 5 (v5.0), public preview since 2026-12-17, open weights. Mistral lists no reasoning control for them.
    "mistral-5-flash": {"context_window": 1048576, "reasoning": False},
    "mistral-5-0-flash": {"context_window": 1048576, "reasoning": False},  # same model
    "mistral-5-nano": {"context_window": 1048576, "reasoning": False},
    "mistral-5-0-nano": {"context_window": 1048576, "reasoning": False},  # same model
    "mistral-large-4": {"context_window": 1048576, "reasoning": True},  # also served as mistral-large-4-0
    "mistral-large-2512": {"context_window": 262144, "reasoning": False},  # Large 3, deprecated, retires 2027-04-30
    "mistral-large-latest": {"context_window": 1048576, "reasoning": True},  # -> mistral-large-4
    # Mistral Medium 3.5 (v26.04), deprecated, retires 2027-04-30; magistral-medium-latest is an alias.
    "mistral-medium-2604": {"context_window": 262144, "reasoning": True},
    "mistral-medium-3-5": {"context_window": 262144, "reasoning": True},  # same model
    "mistral-medium-latest": {"context_window": 262144, "reasoning": True},  # -> mistral-medium-2604
    "magistral-medium-latest": {"context_window": 262144, "reasoning": True},  # -> mistral-medium-2604
    # Mistral Small 4 (v26.03): magistral-small-latest is an alias.
    "mistral-small-2603": {"context_window": 262144, "reasoning": True},
    "mistral-small-latest": {"context_window": 262144, "reasoning": True},  # -> mistral-small-2603
    "magistral-small-latest": {"context_window": 262144, "reasoning": True},  # -> mistral-small-2603
    "mistral-small-2506": {"context_window": 128000, "reasoning": False},  # retired 2026-07-31
    "ministral-3-14b-2512": {"context_window": 262144, "reasoning": False},
    "ministral-3-8b-2512": {"context_window": 262144, "reasoning": False},
    "ministral-3-3b-2512": {"context_window": 131072, "reasoning": False},
    "ministral-14b-2512": {"context_window": 262144, "reasoning": False},
    "ministral-8b-2512": {"context_window": 262144, "reasoning": False},
    "ministral-3b-2512": {"context_window": 131072, "reasoning": False},
    "ministral-14b-latest": {"context_window": 262144, "reasoning": False},
    "ministral-8b-latest": {"context_window": 262144, "reasoning": False},
    "ministral-3b-latest": {"context_window": 131072, "reasoning": False},
    "mixtral-8x7b-32768": {"context_window": 32768, "reasoning": False},
    # Z.ai models served by Mistral
    "zai-glm-5-4": {"context_window": 1048576, "reasoning": True},  # 2026-11-23
    "zai-glm-5-3": {"context_window": 1048576, "reasoning": True},
    "zai-glm-5-3-flash": {"context_window": 1048576, "reasoning": True},
    "zai-glm-latest": {"context_window": 1048576, "reasoning": True},  # -> zai-glm-5-3
    "zai-glm-5-2": {"context_window": 1048576, "reasoning": True},  # retired 2026-10-31
    # --- MISTRAL (open weights) ---
    "devstral-2-2512": {"context_window": 256000, "reasoning": False},
    "devstral-small-1.1": {"context_window": 131072, "reasoning": False},
    "devstral-small-2505": {"context_window": 131072, "reasoning": False},
    "magistral-small-2506": {"context_window": 40000, "reasoning": True},
    "mistral-small-3.2-24b": {"context_window": 128000, "reasoning": False},
    "mistral-small-3.1-24b": {"context_window": 128000, "reasoning": False},
    "mistral-small-3": {"context_window": 32768, "reasoning": False},
    "pixtral-large-2411": {"context_window": 128000, "reasoning": False},
    "codestral-mamba": {"context_window": 256000, "reasoning": False},
    "open-mixtral-8x22b": {"context_window": 65536, "reasoning": False},
    # --- MOONSHOT (KIMI) ---
    "kimi-k3.1-pro": {"context_window": 1048576, "reasoning": True},  # 2026-10-23, flagship
    "kimi-k3.1-pro-highspeed": {"context_window": 1048576, "reasoning": True},  # same model, 2-3x faster
    "kimi-k3": {"context_window": 1000000, "reasoning": True},
    "kimi-k2.7-code": {"context_window": 256000, "reasoning": False},
    "kimi-k2.7-code-highspeed": {"context_window": 256000, "reasoning": False},
    "kimi-k2.6": {"context_window": 256000, "reasoning": True},
    "kimi-k2.5": {"context_window": 256000, "reasoning": True},  # sunset 2026-08-31
    "moonshot-v1-128k": {"context_window": 128000, "reasoning": False},  # sunset 2026-08-31
    "moonshot-v1-32k": {"context_window": 32000, "reasoning": False},  # sunset 2026-08-31
    "moonshot-v1-8k": {"context_window": 8000, "reasoning": False},  # sunset 2026-08-31
    # --- ALIBABA (QWEN, closed weights) ---
    "qwen4-max": {"context_window": 1000000, "reasoning": True},  # 2026-11-16, flagship
    "qwen3.8-max": {"context_window": 1000000, "reasoning": True},  # 2026-08-03
    "qwen3.8-flash": {"context_window": 1000000, "reasoning": True},  # hosted Qwen3.8-Flash-Next
    "qwen3.7-max": {"context_window": 1000000, "reasoning": True},
    "qwen3.7-plus": {"context_window": 1000000, "reasoning": True},
    "qwen3.7-flash": {"context_window": 1000000, "reasoning": True},
    "qwen3.6-flash": {"context_window": 1000000, "reasoning": True},
    # --- ALIBABA (QWEN, open weights, Apache-2.0) ---
    # Qwen3.5/3.6/3.8 are 262144 native, extensible to ~1M via YaRN.
    "qwen4-35b-a3b": {"context_window": 1000000, "reasoning": True},  # 2026-12-04
    "qwen3.8-2.4t-a95b": {"context_window": 262144, "reasoning": True},  # Qwen3.8-Max weights, thinking always on
    "qwen3.8-flash-next": {"context_window": 262144, "reasoning": True},
    "qwen3.8-27b": {"context_window": 262144, "reasoning": True},
    "qwen3.6-27b": {"context_window": 262144, "reasoning": True},
    "qwen3.6-35b-a3b": {"context_window": 262144, "reasoning": True},
    "qwen3.5-397b-a17b": {"context_window": 256000, "reasoning": True},
    "qwen3.5-122b-a10b": {"context_window": 262144, "reasoning": True},
    "qwen3.5-35b-a3b": {"context_window": 262144, "reasoning": True},
    "qwen3.5-27b": {"context_window": 262144, "reasoning": True},
    "qwen3.5-9b": {"context_window": 262144, "reasoning": True},
    "qwen3-235b-a22b": {"context_window": 131072, "reasoning": True},
    "qwen3-30b-a3b": {"context_window": 131072, "reasoning": True},
    "qwen3-32b": {"context_window": 131072, "reasoning": True},
    "qwen3-14b": {"context_window": 131072, "reasoning": True},
    "qwen3-8b": {"context_window": 131072, "reasoning": True},
    "qwen3-coder-480b-a35b": {"context_window": 1048576, "reasoning": False},
    "qwen3-coder-30b-a3b-instruct": {"context_window": 163840, "reasoning": False},
    "qwen2.5-coder-7b-instruct": {"context_window": 131072, "reasoning": False},
    "qwen3-vl-235b-a22b-instruct": {"context_window": 262144, "reasoning": False},
    "qwen3-vl-235b-a22b-thinking": {"context_window": 131072, "reasoning": True},
    "qwen3-vl-32b-instruct": {"context_window": 262144, "reasoning": False},
    "qwen3-vl-30b-a3b-instruct": {"context_window": 262144, "reasoning": False},
    "qwen3-vl-30b-a3b-thinking": {"context_window": 131072, "reasoning": True},
    "qwen3-vl-8b-instruct": {"context_window": 262144, "reasoning": False},
    "qwen3-vl-8b-thinking": {"context_window": 262144, "reasoning": True},
    # --- Z.AI (GLM) ---
    "glm-5.4": {"context_window": 1000000, "reasoning": True},  # 2026-11-23, flagship
    "glm-5.3": {"context_window": 1000000, "reasoning": True},  # 2026-08-14, thinking always on
    "glm-5.3-flash": {"context_window": 1000000, "reasoning": True},  # multimodal
    "glm-5.3-flashx": {"context_window": 1000000, "reasoning": True},  # faster Flash tier
    "glm-5.2": {"context_window": 1000000, "reasoning": True},
    "glm-5.1": {"context_window": 200000, "reasoning": True},
}

# Standard (not batch, not fast mode) text rate billed by the model's own provider,
# for a short prompt; a router or a cloud reselling the same model may bill another.
# Last verified: 2026-12-27. No entry: shut down, or open weights with no first-party rate.
# Order of the figures: input, output, cache_read, cache_write.
PRICING: dict[str, ModelPricing] = {
    # OPENAI: above 272K prompt tokens, input and cache x2, output x1.5 (1M-window models)
    "gpt-6.3-astra": _usd(8, 40, 0.4, 10),
    "gpt-6.2-astra": _usd(8, 40, 0.4, 10),
    "gpt-6.2-sol": _usd(2, 10, 0.1, 2.5),
    "gpt-6.1-terra": _usd(1, 5, 0.05, 1.25),
    "gpt-6.1-sol": _usd(2, 10, 0.1, 2.5),
    "gpt-6-astra": _usd(10, 50, 1, 12.5),
    "gpt-6-sol": _usd(2, 10, 0.2, 2.5),
    "gpt-6-luna": _usd(0.1, 0.5, 0.01, 0.125),
    "gpt-6.2-cyber": _usd(40, 200, 2, 50),
    "gpt-6-cyber": _usd(20, 100, 2, 25),
    "gpt-5.6": _usd(5, 30, 0.5, 6.25),
    "gpt-5.6-cyber": _usd(12.5, 75, 1.25, 15.625),
    "gpt-5.6-sol": _usd(5, 30, 0.5, 6.25),
    "gpt-5.6-terra": _usd(2, 12, 0.2, 2.5),
    "gpt-5.6-luna": _usd(0.2, 1.2, 0.02, 0.25),
    "gpt-5.5-pro": _usd(30, 180),
    "gpt-5.5": _usd(5, 30, 0.5),
    "gpt-5.4-pro": _usd(30, 180),
    "gpt-5.4": _usd(2.5, 15, 0.25),
    "gpt-5.4-mini": _usd(0.75, 4.5, 0.075),
    "gpt-5.4-nano": _usd(0.2, 1.25, 0.02),
    "gpt-5.3-codex": _usd(1.75, 14, 0.175),
    "gpt-5.2-pro": _usd(21, 168),
    "gpt-5.2": _usd(1.75, 14, 0.175),
    "gpt-5.1": _usd(1.25, 10, 0.125),
    "gpt-4.1": _usd(2, 8, 0.5),
    "gpt-4.1-mini": _usd(0.4, 1.6, 0.1),
    "gpt-4o": _usd(2.5, 10, 1.25),
    "gpt-4o-mini": _usd(0.15, 0.6, 0.075),
    # ANTHROPIC: cache_write is the 5-minute rate
    "claude-fable-5-2": _usd(8, 40, 0.2, 10),
    "claude-fable-5-1": _usd(10, 50, 0.25, 12.5),
    "claude-fable-5": _usd(10, 50, 1, 12.5),
    "claude-mythos-5-2": _usd(8, 40, 0.2, 10),
    "claude-mythos-5-1": _usd(10, 50, 0.25, 12.5),
    "claude-mythos-5": _usd(10, 50, 1, 12.5),
    "claude-opus-5-6": _usd(4, 20, 0.2, 5),
    "claude-opus-5-5": _usd(4, 20, 0.2, 5),
    "claude-opus-5": _usd(5, 25, 0.5, 6.25),
    "claude-opus-4-8": _usd(5, 25, 0.5, 6.25),
    "claude-opus-4-7": _usd(5, 25, 0.5, 6.25),
    "claude-opus-4-6": _usd(5, 25, 0.5, 6.25),
    "claude-opus-4-5": _usd(5, 25, 0.5, 6.25),
    "claude-opus-4-5-20251101": _usd(5, 25, 0.5, 6.25),
    "claude-opus-4-1": _usd(15, 75, 1.5, 18.75),
    "claude-opus-4-1-20250805": _usd(15, 75, 1.5, 18.75),
    "claude-opus-4-0": _usd(15, 75, 1.5, 18.75),
    "claude-opus-4-20250514": _usd(15, 75, 1.5, 18.75),
    "claude-sonnet-5-6": _usd(2, 10, 0.1, 2.5),
    "claude-sonnet-5-5": _usd(2, 10, 0.1, 2.5),
    "claude-sonnet-5": _usd(2, 10, 0.2, 2.5),
    "claude-sonnet-4-6": _usd(3, 15, 0.3, 3.75),
    "claude-sonnet-4-5": _usd(3, 15, 0.3, 3.75),
    "claude-sonnet-4-5-20250929": _usd(3, 15, 0.3, 3.75),
    "claude-sonnet-4-0": _usd(3, 15, 0.3, 3.75),
    "claude-sonnet-4-20250514": _usd(3, 15, 0.3, 3.75),
    "claude-haiku-5-5": _usd(0.1, 0.5, 0.01, 0.125),  # above 100K prompt tokens: 0.5, 2.5, 0.05, 0.625
    "claude-haiku-4-5": _usd(1, 5, 0.1, 1.25),
    "claude-haiku-4-5-20251001": _usd(1, 5, 0.1, 1.25),
    # GOOGLE
    "gemini-4-carbon": _usd(4, 20, 0.2),
    "gemini-4-neon": _usd(3, 15, 0.15),
    "gemini-helium": _usd(1.5, 7.5, 0.075),
    "gemini-4-hydrogen": _usd(1.5, 7.5, 0.075),
    "gemini-4-argon": _usd(4, 20, 0.2),
    "gemini-3.8-flash": _usd(0.75, 3.75, 0.075),  # from 2027-01-01: 1.5, 7.5, 0.15
    "gemini-3.7-flash": _usd(0.75, 3.75, 0.075),  # rate of gemini-3.8-flash
    "gemini-3.6-flash": _usd(0.75, 3.75, 0.075),  # from 2027-01-01: 1.5, 7.5, 0.15
    "gemini-3.5-flash-lite": _usd(0.3, 2.5, 0.03),
    "gemini-3.1-pro-preview": _usd(2, 12, 0.2),  # above 200K prompt tokens: 4, 18, 0.4
    "gemini-3.1-flash-lite": _usd(0.25, 1.5, 0.025),
    "gemini-3-flash-preview": _usd(0.5, 3, 0.05),
    "gemini-2.5-pro": _usd(0.75, 3.75, 0.075),  # rate of gemini-3.8-flash
    "gemini-2.5-flash": _usd(0.3, 2.5, 0.03),  # rate of gemini-3.5-flash-lite
    "gemini-2.5-flash-lite": _usd(0.1, 0.4, 0.01),
    # DEEPSEEK: off-peak rate, x2 at peak hours (Mon-Fri, 01:00-04:00 and 06:00-10:00 UTC)
    "deepseek-flash": _usd(0.15, 0.6, 0.003),
    "deepseek-v4.1-flash": _usd(0.15, 0.6, 0.003),
    "deepseek-v4-pro": _usd(0.66, 1.98, 0.022),
    "deepseek-v4-flash": _usd(0.15, 0.6, 0.003),
    # XAI: x2 from 200K prompt tokens
    "grok-4.7": _usd(2, 6, 0.5),
    "grok-4.6": _usd(2, 6, 0.5),
    "grok-4.5": _usd(2, 6, 0.3),
    "grok-4.3": _usd(1.25, 2.5, 0.2),
    "grok-4.20-0309-reasoning": _usd(1.25, 2.5, 0.2),
    "grok-4.20-0309-non-reasoning": _usd(1.25, 2.5, 0.2),
    "grok-4.20-multi-agent-0309": _usd(1.25, 2.5, 0.2),
    # MISTRAL
    "codestral-2508": _usd(0.3, 0.9, 0.03),
    "codestral-latest": _usd(0.3, 0.9, 0.03),
    "mistral-5-flash": _usd(0.21, 0.6, 0.025),
    "mistral-5-0-flash": _usd(0.21, 0.6, 0.025),
    "mistral-5-nano": _usd(0.105, 0.3, 0.0125),
    "mistral-5-0-nano": _usd(0.105, 0.3, 0.0125),
    "mistral-large-4": _usd(0.7, 2.1, 0.07),
    "mistral-large-2512": _usd(0.5, 1.5, 0.05),
    "mistral-large-latest": _usd(0.7, 2.1, 0.07),
    "mistral-medium-2604": _usd(1.5, 7.5, 0.15),
    "mistral-medium-3-5": _usd(1.5, 7.5, 0.15),
    "mistral-medium-latest": _usd(1.5, 7.5, 0.15),
    "magistral-medium-latest": _usd(1.5, 7.5, 0.15),
    "mistral-small-2603": _usd(0.15, 0.6, 0.015),
    "mistral-small-latest": _usd(0.15, 0.6, 0.015),
    "magistral-small-latest": _usd(0.15, 0.6, 0.015),
    "ministral-14b-2512": _usd(0.2, 0.2, 0.02),
    "ministral-8b-2512": _usd(0.15, 0.15, 0.015),
    "ministral-3b-2512": _usd(0.1, 0.1, 0.01),
    "ministral-14b-latest": _usd(0.2, 0.2, 0.02),
    "ministral-8b-latest": _usd(0.15, 0.15, 0.015),
    "ministral-3b-latest": _usd(0.1, 0.1, 0.01),
    "zai-glm-5-4": _usd(1.4, 4.4, 0.14),
    "zai-glm-5-3": _usd(1.4, 4.4, 0.14),
    "zai-glm-5-3-flash": _usd(0.15, 0.5, 0.03),
    "zai-glm-latest": _usd(1.4, 4.4, 0.14),
    # MOONSHOT (KIMI)
    "kimi-k3.1-pro": _usd(2, 10, 0.2, 2),
    "kimi-k3.1-pro-highspeed": _usd(4, 20, 0.2, 4),
    "kimi-k3": _usd(3, 15, 0.3, 3),
    "kimi-k2.7-code": _usd(0.95, 4, 0.19),
    "kimi-k2.7-code-highspeed": _usd(1.9, 8, 0.38),
    "kimi-k2.6": _usd(0.95, 4, 0.16),
    # ALIBABA (QWEN): international (Singapore) rate
    "qwen4-max": _usd(1.5, 4.5),
    "qwen3.8-max": _usd(2, 6, 0.25, 2.5),
    "qwen3.8-flash": _usd(0.15, 0.47, 0.016, 0.2),
    "qwen3.7-max": _usd(2.5, 7.5, 0.5, 3.125),
    "qwen3.7-plus": _usd(0.4, 1.6),  # up to 256K prompt tokens
    "qwen3.7-flash": _usd(0.03, 0.13, 0.006, 0.0375),  # up to 32K prompt tokens
    # Z.AI (GLM)
    "glm-5.4": _usd(1.4, 4.4, 0.26),
    "glm-5.3": _usd(1.4, 4.4, 0.26),
    "glm-5.3-flash": _usd(0.15, 0.5, 0.03),
    "glm-5.3-flashx": _usd(0.37, 1.25, 0.075),
    "glm-5.2": _usd(1.4, 4.4, 0.26),
    "glm-5.1": _usd(1.4, 4.4, 0.26),
}

for _name, _pricing in PRICING.items():
    MODELS[_name]["pricing"] = _pricing
