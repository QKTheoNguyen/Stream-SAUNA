"""StreamVoiceAnon baseline for Stream-SAUNA. Heavy imports load on first use."""

__all__ = ["StreamVoiceAnon"]


def __getattr__(name):
    if name == "StreamVoiceAnon":
        from sva_baseline.anonymizer import StreamVoiceAnon

        return StreamVoiceAnon
    raise AttributeError(name)
