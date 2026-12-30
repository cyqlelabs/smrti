"""Credentials masked out of a text before it is stored.

A key pasted into a conversation was stored, indexed and recalled word for
word, and handed to every model a later recall fed. Only formats a vendor or a
standard fixes are matched — a prefix nothing else carries, a PEM block, a
JSON web token, the password of a URL — because masking cannot be undone: a
rule on what stands beside a value ("password: ...") would need its word in
every language, and one on how random a value looks takes commit hashes and
ids along with the keys. A secret with no format of its own is stored as
written.
"""
from __future__ import annotations

import re

_MASK = "***"

# Each pattern's one group is what stays: the prefix that says which kind of
# credential stood there, never any of its secret part. ASCII word boundaries,
# so a key written straight after a Chinese or Japanese character is found.
# A pattern that can scan far and still fail starts only where a token does,
# or a text of nothing but prefixes would be scanned again from each of them.
_CREDENTIALS = tuple(
    re.compile(pattern, re.ASCII)
    for pattern in (
        # PEM private keys, to the closing line or, when the text was cut,
        # over the lines of base64 that follow. Two marker lines with no key
        # between them are a sentence about the format.
        r"(-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----)"
        r"(?:(?=(?:[^-]|-(?!----))*?[A-Za-z0-9+/]{16})(?:[^-]|-(?!----))*-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|(?:\s*[A-Za-z0-9+/=]{40,})+)",
        # JSON web tokens
        r"(?<![\w-])(eyJ)[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*",
        # The password of a URL
        r"(://[^\s/:@]*:)[^\s/@]+(?=@)",
        # AWS access keys
        r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
        # GitHub, GitLab
        r"\b(gh[pousr]_)[A-Za-z0-9]{36,}",
        r"\b(github_pat_)[A-Za-z0-9_]{22,}",
        r"\b(gl(?:pat|dt|ft|soat|rt|ptt|cbt|imt|agent|oas)-)[A-Za-z0-9_-]{20,}",
        # Anthropic; then OpenAI and those that copied its prefix, where one
        # unbroken run holding a digit tells a key from a hyphenated name
        # ("sk-learn-preprocessing-pipeline-v2").
        r"\b(sk-ant-[a-z0-9]+-)[A-Za-z0-9_-]{40,}",
        r"(?<![\w-])(sk-(?:[a-z0-9]{1,12}-)*)(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}[A-Za-z0-9_-]*",
        # Stripe
        r"\b([rs]k_(?:live|test)_)[A-Za-z0-9]{16,}",
        r"\b(whsec_)[A-Za-z0-9]{24,}",
        # Slack
        r"\b(xox[abeoprs]-|xapp-)[A-Za-z0-9-]{20,}",
        r"(//hooks\.slack\.com/services/)[A-Za-z0-9/]{20,}",
        # Google
        r"\b(AIza)[A-Za-z0-9_-]{35}",
        r"\b(GOCSPX-)[A-Za-z0-9_-]{28}",
        # npm, PyPI, Hugging Face, SendGrid
        r"\b(npm_)[A-Za-z0-9]{36}\b",
        r"\b(pypi-)AgE[A-Za-z0-9_-]{50,}",
        r"\b(hf_)[A-Za-z0-9]{34}\b",
        r"\b(SG\.)[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}",
    )
)


def mask_secrets(text: str) -> str:
    """*text* with every recognised credential cut to its prefix. Idempotent."""
    for pattern in _CREDENTIALS:
        text = pattern.sub(rf"\g<1>{_MASK}", text)
    return text
