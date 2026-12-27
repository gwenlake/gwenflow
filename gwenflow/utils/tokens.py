try:
    import tiktoken
except ImportError as e:
    raise ImportError("`tiktoken` is not installed. Please install it with `pip install tiktoken`.") from e
# o200k_base for gpt-4o, cl100k_base for others

from gwenflow.logger import logger

_unavailable_encodings: set = set()
"""Encodings tiktoken could not load in this process, so that the download is tried once, not on every count."""

APPROX_CHARS_PER_TOKEN = 3
"""Fallback estimate. On the high side on purpose (prose is nearer 4 characters per token):
the count guards the context window, and compacting a little early is safer than overflowing."""


def approx_num_tokens(string: str) -> int:
    """Token count estimated from the length of the text, without any tokenizer."""
    return -(-len(string) // APPROX_CHARS_PER_TOKEN)


def _encoding(encoding_name: str):
    """The tiktoken encoding, or `None` when tiktoken cannot load it (no network access)."""
    if encoding_name in _unavailable_encodings:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except ValueError:
        raise  # unknown encoding name: a programming error, not a network one
    except Exception as e:
        _unavailable_encodings.add(encoding_name)
        logger.warning(
            "tiktoken could not load the %r encoding (%s: %s); token counts are estimated from text length "
            "from now on. Set TIKTOKEN_CACHE_DIR to a directory holding the encoding to count exactly offline.",
            encoding_name,
            type(e).__name__,
            e,
        )
        return None


def num_tokens_from_string(string: str, encoding_name: str = "cl100k_base") -> int:
    """Returns the number of tokens in a text string.

    tiktoken downloads an encoding the first time it is used. Without network access
    (container, air-gapped deployment) that fails: the count then falls back to an
    estimate, with one warning, instead of failing the agent's run. To count exactly
    offline, ship the encoding files and set `TIKTOKEN_CACHE_DIR`, or give the memory
    buffer a `tokenizer_fn` (see `hf_tokenizer`).
    """
    encoding = _encoding(encoding_name)
    if encoding is None:
        return approx_num_tokens(string)
    return len(encoding.encode(string))


def hf_tokenizer(model: str, **kwargs):
    """Token counter backed by the Hugging Face tokenizer of `model`.

    Returns a `tokenizer_fn` for the memory buffers (`text -> int`), so a
    model served by vLLM, Ollama or Scaleway is counted with its own
    tokenizer instead of tiktoken's `cl100k_base`:

        agent = Agent(..., history=ChatSummaryMemoryBuffer(
            max_fraction=0.85, tokenizer_fn=hf_tokenizer("Qwen/Qwen3.6-27B")))

    Requires the optional `transformers` package; `kwargs` go to
    `AutoTokenizer.from_pretrained` (`trust_remote_code`, `token`...).
    """
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "`transformers` is not installed. Install it with `pip install transformers` to use hf_tokenizer()."
        ) from e
    tokenizer = AutoTokenizer.from_pretrained(model, **kwargs)

    def count(text) -> int:
        return len(tokenizer.encode(str(text), add_special_tokens=False))

    count.__name__ = f"hf_tokenizer({model})"
    return count


def num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613"):
    """Return the number of tokens used by a list of messages."""
    try:
        encoding_name = tiktoken.encoding_name_for_model(model)
    except KeyError:
        print("Warning: model not found. Using cl100k_base encoding.")
        encoding_name = "cl100k_base"
    if model in {
        "gpt-3.5-turbo-0613",
        "gpt-3.5-turbo-16k-0613",
        "gpt-4-0314",
        "gpt-4-32k-0314",
        "gpt-4-0613",
        "gpt-4-32k-0613",
        "gpt-4o",
        "gpt-4o-mini",
    }:
        tokens_per_message = 3
        tokens_per_name = 1
    elif model == "gpt-3.5-turbo-0301":
        tokens_per_message = 4  # every message follows <|start|>{role/name}\n{content}<|end|>\n
        tokens_per_name = -1  # if there's a name, the role is omitted
    elif "gpt-3.5-turbo" in model:
        print("Warning: gpt-3.5-turbo may update over time. Returning num tokens assuming gpt-3.5-turbo-0613.")
        return num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613")
    elif "gpt-4" in model:
        print("Warning: gpt-4 may update over time. Returning num tokens assuming gpt-4-0613.")
        return num_tokens_from_messages(messages, model="gpt-4-0613")
    else:
        raise NotImplementedError(
            f"""num_tokens_from_messages() is not implemented for model {model}. See https://github.com/openai/openai-python/blob/main/chatml.md for information on how messages are converted to tokens."""
        )
    num_tokens = 0
    for message in messages:
        num_tokens += tokens_per_message
        for key, value in message.items():
            num_tokens += num_tokens_from_string(value, encoding_name)  # an estimate when offline
            if key == "name":
                num_tokens += tokens_per_name
    num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
    return num_tokens


def keep_tokens_from_text(text: str, token_limit: int, tokenizer_fn: callable) -> str:
    """Return the longest word-boundary prefix of `text` fitting `token_limit`.

    Binary search on the word count: tokenizing once per word is quadratic and
    takes over 30s on a large document, which stalls every agent turn.
    """
    if token_limit <= 0 or not text:
        return ""
    if tokenizer_fn(text) <= token_limit:
        return text

    words = text.split(" ")
    low, high = 0, len(words)  # `low` always fits, `high` never does
    while high - low > 1:
        mid = (low + high) // 2
        if tokenizer_fn(" ".join(words[:mid])) <= token_limit:
            low = mid
        else:
            high = mid
    return " ".join(words[:low])
