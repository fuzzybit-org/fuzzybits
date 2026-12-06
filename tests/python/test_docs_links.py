"""The repository's Markdown links resolve: relative paths exist and #anchors name a heading (GitHub slugs)."""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_TOP_LEVEL_SKIPS = {"extern", "input", "build", "dist", "out", "wheelhouse"}  # submodules, models, build trees
_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_REFERENCE = re.compile(r"^\s*\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+\"[^\"]*\")?\s*$")
_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_SETEXT_UNDERLINE = re.compile(r"^ {0,3}(?:={2,}|-{2,})\s*$")  # under a paragraph line: that line is a heading
_NOT_PARAGRAPH = re.compile(r"^\s*$| {4}|\s{0,3}(?:[#>|]|[-*+]\s|\d+[.)]\s)")
_HTML_ANCHOR = re.compile(r"<a\s+(?:id|name)=\"([^\"]+)\"", re.IGNORECASE)
_CODE_SPAN = re.compile(r"`+[^`]*`+")
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: link text kept, markup and punctuation dropped, spaces to hyphens."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"<[^>]+>", "", text).replace("`", "").lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _lines(path: Path):
    """(number, line) for each line outside YAML front matter and fenced code blocks."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    front_matter = bool(lines) and lines[0].strip() == "---"
    fenced = False
    for number, line in enumerate(lines, 1):
        if front_matter:
            front_matter = number == 1 or line.strip() != "---"
        elif _FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            yield number, line


def _anchors(path: Path, cache: dict[Path, set[str]]) -> set[str]:
    if path not in cache:
        seen: dict[str, int] = {}
        found: set[str] = set()
        previous = ""
        for _, line in _lines(path):
            found.update(_HTML_ANCHOR.findall(line))
            atx = _HEADING.match(line)
            setext = _SETEXT_UNDERLINE.match(line) and not _NOT_PARAGRAPH.match(previous)
            if atx or setext:
                base = _slug(atx.group(1) if atx else previous.strip())
                found.add(base if base not in seen else f"{base}-{seen[base]}")
                seen[base] = seen.get(base, 0) + 1
            previous = line
        cache[path] = found
    return cache[path]


def _broken_links(path: Path, cache: dict[Path, set[str]]) -> list[str]:
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    problems = []
    for number, line in _lines(path):
        text = _CODE_SPAN.sub("", line)
        targets = _INLINE_LINK.findall(text)
        reference = _REFERENCE.match(text)
        if reference:
            targets.append(reference.group(1))
        for target in targets:
            if _SCHEME.match(target):
                continue
            file_part, _, anchor = target.partition("#")
            destination = (path.parent / file_part).resolve() if file_part else path
            if not destination.exists():
                problems.append(f"{shown}:{number}: {target}: no such file")
            elif anchor and destination.suffix == ".md" and anchor not in _anchors(destination, cache):
                problems.append(f"{shown}:{number}: {target}: no such heading")
    return problems


def _markdown_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        top = Path(dirpath) == ROOT
        dirnames[:] = [
            d
            for d in dirnames
            if not (top and d in _TOP_LEVEL_SKIPS)
            and d not in {"node_modules", "__pycache__"}
            and (d in {".github", ".claude"} or not d.startswith("."))
        ]
        for name in filenames:
            if name.endswith(".md") and not (top and name == "CHANGELOG.md"):  # the changelog is history
                yield Path(dirpath, name)


def test_markdown_links_resolve():
    cache: dict[Path, set[str]] = {}
    problems = [problem for path in _markdown_files() for problem in _broken_links(path, cache)]
    assert not problems, "\n".join(problems)


def test_the_check_reports_missing_files_and_headings(tmp_path: Path):
    (tmp_path / "b.md").write_text(
        "---\npaths:\n  - x\n---\n# Hardware targets and `SKIP_*` variables\n\n## A/B mode (the gate)\n\n"
        "How many trials\n---------------\n\n- a list item\n---\n"
    )
    (tmp_path / "a.md").write_text(
        "[ok](b.md#hardware-targets-and-skip_-variables) [ok](b.md#ab-mode-the-gate) [ok](#top)\n"
        "<a id=\"top\"></a> `[code](none.md)` [web](https://example.org/x.md) [ok](b.md#how-many-trials)\n"
        "[gone](none.md) [missing](b.md#nowhere) [not a heading](b.md#paths) [list](b.md#--a-list-item)\n"
        "```\n[fenced](none.md)\n```\n"
    )
    problems = [p.split(": ", 1)[1] for p in _broken_links(tmp_path / "a.md", {})]
    assert problems == [
        "none.md: no such file",
        "b.md#nowhere: no such heading",
        "b.md#paths: no such heading",
        "b.md#--a-list-item: no such heading",
    ]
