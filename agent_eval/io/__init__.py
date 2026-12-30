"""Read CLI inputs and serialize a completed evaluation."""

from ..core import identifier


def path_component(text):
    if not identifier(text) or text in (".", "..") or len(text) > 120 or any(
            not (c.isalnum() or c in "._-") for c in text):
        raise ValueError("batch-id 和 revision 仅支持字母、数字、点、下划线或连字符")
    return text
