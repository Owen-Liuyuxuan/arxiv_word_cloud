#!/usr/bin/env -S uv run python
"""
Lightweight validation to spot stopwords leaking into top terms.
"""

import json
from pathlib import Path


def load_stopwords(path: Path) -> set[str]:
    stopwords = set()
    if not path.exists():
        return stopwords
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                stopwords.add(line.lower())
    return stopwords


def validate_file(json_path: Path, stopwords: set[str], top_n: int = 30) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    layouts = data.get("layouts", [])
    if not layouts:
        print(f"{json_path.name}: no layouts found")
        return

    first = layouts[0]
    words = first.get("words", [])[:top_n]
    leaking = [w["text"] for w in words if w.get("text", "").lower() in stopwords]

    print(f"{json_path.name}: top {top_n} terms in {first.get('window_id')}")
    print(", ".join(w["text"] for w in words))
    if leaking:
        print(f"  ⚠ stopwords present: {', '.join(leaking)}")
    else:
        print("  ✅ no stopwords detected in top terms")


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    stopwords_path = base / "config" / "stopwords_custom.txt"
    stopwords = load_stopwords(stopwords_path)

    results_dir = base / "data" / "results"
    for name in ("wordcloud_cs_cv.json", "wordcloud_cs_ro.json"):
        validate_file(results_dir / name, stopwords)


if __name__ == "__main__":
    main()
