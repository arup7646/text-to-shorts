"""text-to-shorts: an open, scriptable short-video pipeline.

Clean-room implementation of the workflow observed in a commercial
"script -> AI images -> AI voice -> vertical video" app: the same stage
boundaries, the same style-preset schema (model / LoRA / steps / CFG / seed /
negative prompt / Ken-Burns / camera motion), the same local assembly step,
but every provider is pluggable and the default configuration runs offline
with no API keys at all.
"""

__version__ = "0.1.0"
