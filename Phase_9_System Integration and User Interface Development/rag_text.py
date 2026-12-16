"""
rag_text.py - accurate titles and readable text for retrieved guideline passages.

The Phase 7 chunk metadata is unreliable: `chapter` often holds the previous heading
(e.g. ESI Table 3-1 "High-risk Situations" is labelled "Wound Management") and `parent_id`
points to text from another chapter. Chunks are stored in book order, so this module
rebuilds chapter and section from the running headers in the text itself, and cleans the
text (page headers, Markdown, tables) for display.
"""

import re
from typing import Dict, List, Tuple

BOOK_NAMES = {
    "ESI_Handbook": "ESI Implementation Handbook (v4)",
    "Tintinalli_Manual": "Tintinalli's Emergency Medicine Manual",
}

# ---- chapter and section markers --------------------------------------------------------------
_TINT_RUNNING = re.compile(r"CHAPTER\s+(\d+):\s*([A-Z][^\n|*#]{2,90}?)\s*\**\s*\d{1,4}\s*\**\s*(?:\n|$)")
_TINT_OPENING = re.compile(r"#\s*CHAPTER\s+(\d+)\s*#+\s*([^\n#]{3,90})")
_TINT_PLAIN = re.compile(r"(?:^|\n)#*\s*\**CHAPTER\s+(\d+):\s*([A-Z][^\n|*#]{2,90}?)\s*\**\s*(?:\n|$)")
_ESI_CHAPTER = re.compile(r"(?:^|\n)#*\s*\**\s*(Chapter\s+(\d+)\.\s+[^\n|*…]{3,90}?)\s*\**\s*(?:\n|$)")
_ESI_APPENDIX = re.compile(r"(?:^|\n)#*\s*\**\s*(Appendix\s+[A-D]\.\s+[^\n|*…]{3,90}?)\s*\**\s*(?:\n|$)")
_HEADING = re.compile(r"^\s*(?:#{1,6}\s*\**\s*(.+?)\s*\**\s*|\*\*([^*\n]{3,80})\*\*\s*)$", re.M)
_TABLE_TITLE = re.compile(r"\**\s*(TABLE\s+[\dA-Z]+-[\dA-Z]+)\s*\**\s*(?:<br/>|\|)?\s*\|?\s*([^|\n<]{3,120})", re.I)
_RUNNING_LINE = re.compile(
    r"^\s*#*\s*\**\s*(?:\d{1,4}\s+)?(?:SECTION\s+\d+:[^\n]*|CHAPTER\s+\d+:[^\n]*?\d{1,4}\**|"
    r"Chapter\s+\d+\.\s[^\n]{3,90}|Appendix\s+[A-D]\.\s[^\n]{3,90}|\d{1,4})\s*\**\s*$", re.M)


_SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the", "to", "vs", "with"}


def smart_title(s: str) -> str:
    """'EMERGENCY DEPARTMENT CARE AND DISPOSITION' -> 'Emergency Department Care and Disposition'."""
    words = s.lower().split()
    return " ".join(w if (i and w in _SMALL) else w[:1].upper() + w[1:] for i, w in enumerate(words))


def _is_running_or_toc(line: str) -> bool:
    return bool(re.search(r"SECTION\s+\d+:|CHAPTER\s+\d+|Chapter\s+\d+\.|\.{4,}|…", line))


def _tidy(s: str) -> str:
    s = re.sub(r"<br\s*/?>", " / ", s)
    s = re.sub(r"[*_`#]+", "", s).replace("\\", " ")
    return re.sub(r"\s+", " ", s).strip(" -|:")


def build_metadata(children: List[Dict]) -> List[Dict[str, str]]:
    """Chapter and section for every chunk, carried forward through each book in reading order."""
    meta, cur = [], {}
    for c in children:
        src, text = c.get("source", ""), c.get("text", "")
        state = cur.setdefault(src, {"chapter": "", "section": "", "table": ""})
        chapter_here = None
        if src == "Tintinalli_Manual":
            for pat in (_TINT_OPENING, _TINT_RUNNING, _TINT_PLAIN):
                m = pat.search(text)
                if m:
                    chapter_here = f"Chapter {int(m.group(1))}: {smart_title(_tidy(m.group(2))) if m.group(2).isupper() else _tidy(m.group(2))}"
                    break
        else:
            for pat in (_ESI_CHAPTER, _ESI_APPENDIX):
                m = pat.search(text)
                if m and "…" not in m.group(0) and "...." not in m.group(0):
                    chapter_here = _tidy(m.group(1))
                    break
        if chapter_here and chapter_here != state["chapter"]:
            state["chapter"], state["section"], state["table"] = chapter_here, "", ""

        # section: a table title or heading at the start of the chunk, else the last heading before it
        head = _RUNNING_LINE.sub("", text).lstrip()[:400]          # drop page headers before looking
        section_here = None
        t = _TABLE_TITLE.match(head.lstrip("| #*"))
        if t:
            section_here = f"{t.group(1).title()}: {_tidy(t.group(2)).lstrip('. ')}"
            state["table"] = section_here
        elif head.startswith("|") and state.get("table"):
            section_here = state["table"]                    # this chunk continues the previous table
        else:
            for m in _HEADING.finditer(head):
                h = _tidy(m.group(1) or m.group(2) or "")
                if h and not _is_running_or_toc(h) and len(h) <= 90 and not h.isdigit():
                    section_here = smart_title(h) if h.isupper() else h
                    break
        section = section_here or state["section"]
        meta.append({"book": BOOK_NAMES.get(src, src), "chapter": state["chapter"], "section": section})
        # carry the last heading inside this chunk forward to the next one
        last = [(_tidy(m.group(1) or m.group(2) or "")) for m in _HEADING.finditer(text)]
        last = [h for h in last if h and not _is_running_or_toc(h) and len(h) <= 90 and not h.isdigit()]
        if text.rstrip().endswith("|") and state.get("table"):
            state["section"] = state["table"]
        elif last:
            state["section"] = smart_title(last[-1]) if last[-1].isupper() else last[-1]
        if not text.rstrip().endswith("|"):
            state["table"] = ""
    return meta


# ---- readable text -----------------------------------------------------------------------------
def _table_rows(block: List[str]) -> List[str]:
    rows, seen = [], set()
    for line in block:
        if re.match(r"^\s*\|?\s*:?-{3,}", line):
            continue
        cells = [_tidy(c) for c in line.strip().strip("|").split("|")]
        cells = [c for c in cells if c and not re.fullmatch(r"-+", c)]
        uniq = []
        for c in cells:                        # PDF extraction repeats the header text in every cell
            if c not in uniq:
                uniq.append(c)
        row = " — ".join(uniq)
        if row and row not in seen:
            seen.add(row)
            rows.append(row)
    return rows


def clean_text(text: str) -> str:
    """Page headers, page numbers and Markdown removed; tables become one line per row."""
    text = _RUNNING_LINE.sub("", text)
    out, block = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            block.append(line)
            continue
        if block:
            out.extend(_table_rows(block)); block = []
        s = _tidy(line)
        if s and not _is_running_or_toc(s):
            out.append(s)
    if block:
        out.extend(_table_rows(block))
    text = "\n".join(out)
    # join lines broken mid-sentence by the PDF layout
    text = re.sub(r"(?<=[a-z,;(])\n(?=[a-z(])", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def units(clean: str) -> List[str]:
    """Sentences and table rows, the pieces an excerpt is chosen from."""
    parts = []
    for line in clean.splitlines():
        if " — " in line:
            parts.append(line)
        else:
            parts.extend(s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", line) if s)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


def excerpt(scored_units: List[Tuple[int, str, float]], k: int = 3, max_chars: int = 650) -> str:
    """The k most relevant units, shown in reading order."""
    best = sorted(scored_units, key=lambda x: x[2], reverse=True)[:k]
    out, total = [], 0
    for _, u, _ in sorted(best, key=lambda x: x[0]):
        u = u if len(u) <= 300 else u[:297].rsplit(" ", 1)[0] + "…"
        if total + len(u) > max_chars and out:
            break
        out.append(u)
        total += len(u)
    text = " … ".join(out)
    return ("…" + text) if text[:1].islower() else text
