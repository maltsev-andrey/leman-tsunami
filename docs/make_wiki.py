#!/usr/bin/env python3
"""Assemble the wiki pages: expand {{CODE:path}} markers with file contents."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "wiki_src"
OUT = ROOT / "docs" / "wiki"
OUT.mkdir(parents=True, exist_ok=True)

LANG = {".py": "python", ".cu": "cpp", "": "makefile"}


def expand(text):
    def repl(m):
        p = ROOT / m.group(1)
        lang = LANG.get(p.suffix, "")
        body = p.read_text().rstrip()
        return f"**`{m.group(1)}`**\n\n```{lang}\n{body}\n```"
    return re.sub(r"\{\{CODE:([^}]+)\}\}", repl, text)


for src in sorted(SRC.glob("*.md")):
    out = OUT / src.name
    out.write_text(expand(src.read_text()))
    print(f"{out.name}: {len(out.read_text().splitlines())} lines")
