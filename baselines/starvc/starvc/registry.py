"""Name-based registry so every module role can be swapped from a config.

Usage::

    @register("semantic_encoder", "whisper_small")
    class WhisperSmallEncoder(SemanticEncoder): ...

    enc = build("semantic_encoder", {"name": "whisper_small", "freeze": True})
"""

from __future__ import annotations

from typing import Any, Callable

ROLES = ("semantic_encoder", "speaker_encoder", "codec", "backbone", "tokenizer")

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {role: {} for role in ROLES}


def register(role: str, name: str) -> Callable:
    if role not in _REGISTRY:
        raise KeyError(f"Unknown role {role!r}; expected one of {ROLES}")

    def deco(factory: Callable) -> Callable:
        if name in _REGISTRY[role]:
            raise KeyError(f"{role}/{name} is already registered")
        _REGISTRY[role][name] = factory
        return factory

    return deco


def available(role: str) -> list[str]:
    _import_builtin_modules()
    return sorted(_REGISTRY[role])


def build(role: str, spec: dict[str, Any] | str) -> Any:
    """Instantiate ``spec["name"]`` for ``role``; other keys become kwargs."""
    _import_builtin_modules()
    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    name = spec.pop("name")
    try:
        factory = _REGISTRY[role][name]
    except KeyError:
        raise KeyError(
            f"No {role} named {name!r}. Available: {sorted(_REGISTRY[role])}"
        ) from None
    return factory(**spec)


def _import_builtin_modules() -> None:
    # Importing the package registers built-in implementations. Each module
    # file keeps heavy dependencies inside functions, so this stays cheap.
    import starvc.modules  # noqa: F401
