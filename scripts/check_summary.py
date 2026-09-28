"""Check that the project summary is exactly 150 words.

NOVA's Track C submission form specifies a 150-word project summary. Counting
by eye is how people end up at 162.

    python scripts/check_summary.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TARGET = 150
DOC = Path(__file__).resolve().parents[1] / "docs" / "SUMMARY.md"


def extract(text: str) -> str:
    """Everything after the `---` separator is the summary itself."""
    _, _, body = text.partition("\n---\n")
    return body.strip()


def count_words(text: str) -> int:
    # An em dash between words is punctuation, not a word. Hyphenated and
    # slashed compounds count once, which is how submission forms count them.
    cleaned = re.sub(r"[—–]", " ", text)
    tokens = [t for t in cleaned.split() if re.search(r"[A-Za-z0-9]", t)]
    return len(tokens)


def main() -> int:
    if not DOC.exists():
        print(f"missing {DOC}")
        return 2

    body = extract(DOC.read_text())
    n = count_words(body)
    delta = n - TARGET

    print(f"  {DOC.relative_to(DOC.parents[1])}: {n} words (target {TARGET})")
    if delta == 0:
        print("  exact.")
        return 0
    print(f"  {'over' if delta > 0 else 'under'} by {abs(delta)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
