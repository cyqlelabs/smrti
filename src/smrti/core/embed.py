from __future__ import annotations

import threading
import warnings
from pathlib import Path

# How much of a text the model reads, in tokens: it drops the rest without a
# word. A longer text is embedded a window at a time, each sharing its first
# tokens with the end of the one before so that no sentence is only ever seen
# cut. Past the last window a text is not embedded, which bounds what one
# pasted file can cost; of 118,000 LongMemEval turns three in ten thousand
# are longer.
_WINDOW_TOKENS = 128
_WINDOW_OVERLAP = 32
# A token is a character at least, and the tokenizer adds three of its own,
# so a text up to this many characters is one window.
ONE_WINDOW_CHARS = _WINDOW_TOKENS - 3
_MAX_WINDOWS = 32

_singleton: "EmbeddingProvider | None" = None
_singleton_lock = threading.Lock()


def get_embedding_provider() -> "EmbeddingProvider":
    """Return the process-wide EmbeddingProvider singleton."""
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = EmbeddingProvider()
    return _singleton


def _mapped_model_dir(model_name: str) -> Path:
    """Download the model as FastEmbed would and return a directory holding it with its weights mapped."""
    from fastembed import TextEmbedding
    from fastembed.common.utils import define_cache_dir

    from .weights import externalized

    description = TextEmbedding._get_model_description(model_name)
    model_dir = TextEmbedding.download_model(description, str(define_cache_dir()))
    return externalized(model_dir / description.model_file, with_siblings=True).parent


class EmbeddingProvider:
    """Wraps FastEmbed with lazy initialization. Thread-safe singleton per model name."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self._model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    from .weights import release_heap

                    mapped = _mapped_model_dir(self._model_name)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*now uses mean pooling.*")
                        model = TextEmbedding(
                            model_name=self._model_name,
                            specific_model_path=str(mapped),
                            enable_cpu_mem_arena=False,
                        )
                    # The model's own tokenizer, which already truncates here,
                    # now also hands back what it cut. A second one for the
                    # windows would be 200 MB more.
                    model.model.tokenizer.enable_truncation(_WINDOW_TOKENS, stride=_WINDOW_OVERLAP)
                    self._model = model
                    release_heap()
        return self._model

    def embed(self, text: str) -> list[float]:
        model = self._get_model()
        embeddings = list(model.embed([text]))
        return embeddings[0].tolist()

    def embed_passage(self, text: str) -> list[list[float]]:
        """The vectors of a text to be stored: its opening's, which is the one
        :meth:`embed` gives, then one for each later window of a text longer
        than the model reads at once."""
        if len(text) <= ONE_WINDOW_CHARS:
            return [self.embed(text)]
        return self.embed_batch([text, *self._later_windows(text)])

    def _later_windows(self, text: str) -> list[str]:
        tokenizer = self._get_model().model.tokenizer
        windows = []
        for window in tokenizer.encode(text).overflowing[: _MAX_WINDOWS - 1]:
            spans = [
                span for span, special in zip(window.offsets, window.special_tokens_mask) if not special
            ]
            windows.append(text[spans[0][0] : spans[-1][1]])
        return windows

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        return [e.tolist() for e in model.embed(texts)]

    @property
    def dimensions(self) -> int:
        return 384  # paraphrase-multilingual-MiniLM-L12-v2
