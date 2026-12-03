"""Module implementations. Importing this package registers all of them."""

# Each module keeps heavy imports (transformers, ...) inside __init__.
from starvc.modules import dummy, eres2net, mimi, qwen, whisper  # noqa: F401
from starvc.modules.adapters import SemanticAdapter, SpeakerAdapter
from starvc.modules.base import Backbone, Codec, SemanticEncoder, SpeakerEncoder, Tokenizer

__all__ = [
    "Backbone",
    "Codec",
    "SemanticAdapter",
    "SemanticEncoder",
    "SpeakerAdapter",
    "SpeakerEncoder",
    "Tokenizer",
]
