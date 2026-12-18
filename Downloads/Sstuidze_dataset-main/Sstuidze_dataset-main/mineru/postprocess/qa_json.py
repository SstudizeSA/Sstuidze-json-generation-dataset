"""
qa_json.py — unified MinerU result folder → QA JSON converter.

This file is a straight MERGE of two known-good scripts:

    question_to_json.py   →  everything in the "QUESTION SIDE" section
    answer_to_json.py     →  everything in the "ANSWER SIDE" section

The parsing logic of both scripts is preserved verbatim. Nothing was
"improved", rewritten, or reinterpreted. The only functional change is that
the answer side now prints the SAME summary block as the question side.

No LLM / model-based extraction is used anywhere. Output is 100% rule-based
and therefore deterministic: no merged questions, no invented text, no
dropped/added sentences.

Usage (CLI):
    python qa_json.py <mineru_result_folder>                  # auto-detect
    python qa_json.py <mineru_result_folder> --type questions
    python qa_json.py <mineru_result_folder> --type answers
    python qa_json.py <mineru_result_folder> -t answers -o out.json

Usage (library):
    from qa_json import generate_qa_json
    generate_qa_json(parse_dir, file_stem, "questions")
    generate_qa_json(parse_dir, file_stem, "answers")

Question schema:
    {
      "questions": [
        {"page_no": null, "question_number": 1, "question": "...",
         "options": ["(a) ...", "(b) ...", "(c) ...", "(d) ..."], "img": null}
      ]
    }

Answer schema:
    {
      "answers": [
        {"Index": "1", "correctOption": "a", "SolutionData": "...", "img": null}
      ]
    }
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

DocumentType = Literal["questions", "answers", "none"]

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SHARED CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

OPTION_LABELS = ["a", "b", "c", "d"]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")


# ══════════════════════════════════════════════════════════════════════════════
# ██  QUESTION SIDE  ██  (verbatim from question_to_json.py)
# ══════════════════════════════════════════════════════════════════════════════

_FOOTER_PATTERNS = [
    re.compile(r'Gyanam\s+Test\s+Generator', re.IGNORECASE),
    re.compile(r'Kota\s*,\s*Rajasthan',       re.IGNORECASE),
    re.compile(r'\b\d{10}\s*/\s*\d{10}\b'),
]


# ── Run-time stats collector ───────────────────────────────────────────────────

@dataclass
class Stats:
    detected_in_md:      int       = 0
    total_in_json:       int       = 0
    with_images:         int       = 0
    highest_question_no: int       = 0
    all_question_nos:    list[int] = field(default_factory=list)   # every q_no written to JSON
    gaps:                list[str] = field(default_factory=list)
    recovered:           list[str] = field(default_factory=list)
    still_missing:       list[int] = field(default_factory=list)
    image_warnings:      list[str] = field(default_factory=list)
    footer_lines_rm:     int       = 0


STATS = Stats()


def reset_stats() -> None:
    """Reset the module-level STATS so repeated runs never accumulate."""
    global STATS
    STATS = Stats()


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class Marker:
    start:       int
    question_no: int


@dataclass
class Question:
    question_no: int
    question:    str
    options:     list[str]
    img:         object
    page_no:     int | None = None


# ── File helpers ───────────────────────────────────────────────────────────────

def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc).replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode: {path}")


def find_single_markdown(folder: Path) -> Path:
    mds = sorted(p for p in folder.glob("*.md") if p.is_file())
    if not mds:
        raise FileNotFoundError(f"No .md file in {folder}")
    if len(mds) > 1:
        raise ValueError(f"Multiple .md files: {', '.join(p.name for p in mds)}")
    return mds[0]


# ── Footer stripping ───────────────────────────────────────────────────────────

def strip_footer_lines(markdown: str) -> str:
    lines     = markdown.split("\n")
    cleaned   = []
    skip_next = False
    removed   = 0

    for i, line in enumerate(lines):
        if skip_next:
            skip_next = False
            removed  += 1
            continue
        if any(pat.search(line) for pat in _FOOTER_PATTERNS):
            if i + 1 < len(lines) and any(pat.search(lines[i + 1]) for pat in _FOOTER_PATTERNS):
                skip_next = True
            removed += 1
            continue
        cleaned.append(line)

    STATS.footer_lines_rm = removed
    return "\n".join(cleaned)


# ── Text cleaning ──────────────────────────────────────────────────────────────

_MD_IMAGE_RE    = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_DETAILS_RE     = re.compile(r'<details>[\s\S]*?</details>', re.IGNORECASE)
_LATEX_IMAGE_RE = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{[^}]+\}')


def clean_question_text(text: str) -> str:
    text = _MD_IMAGE_RE.sub('', text)
    text = _DETAILS_RE.sub('', text)
    text = _LATEX_IMAGE_RE.sub('', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ── Image helpers ──────────────────────────────────────────────────────────────

def extract_image_refs(text: str) -> list[str]:
    found: list[str] = []
    seen:  set[str]  = set()
    for pat in (
        r'!\[[^\]]*\]\(([^)\s]+)',
        r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']',
    ):
        for m in re.finditer(pat, text, re.IGNORECASE):
            ref = unquote(m.group(1).strip())
            if ref and ref not in seen:
                seen.add(ref)
                found.append(ref)
    return found


def resolve_image(ref: str, md_path: Path) -> Path | None:
    parsed = urlparse(ref)
    if parsed.scheme not in ("", "file"):
        return None
    name = unquote(parsed.path if parsed.scheme == "file" else ref).strip()
    raw  = Path(name)
    if raw.is_absolute():
        candidates = [raw]
    else:
        candidates = [
            md_path.parent / raw,
            md_path.parent / "images" / raw.name,
            md_path.parent / raw.name,
        ]
    for c in candidates:
        try:
            r = c.resolve()
            if r.is_file():
                return r
        except Exception:
            pass
    for ext in IMAGE_EXTENSIONS:
        for hit in md_path.parent.rglob(f"*{ext}"):
            if hit.name == raw.name:
                return hit.resolve()
    return None


def to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def collect_images(text: str, md_path: Path, q_no: int):
    b64s: list[str] = []
    for ref in extract_image_refs(text):
        p = resolve_image(ref, md_path)
        if p is None:
            STATS.image_warnings.append(f"Q{q_no}: not found — {ref}")
            continue
        try:
            b64s.append(to_b64(p))
        except Exception as e:
            STATS.image_warnings.append(f"Q{q_no}: cannot read {p} — {e}")
    if not b64s:       return None
    if len(b64s) == 1: return b64s[0]
    return b64s


# ── Question boundary detection ────────────────────────────────────────────────

_LINE_RE = re.compile(
    r"""
    ^[ \t]*
    (?:\#{1,6}[ \t]*)?
    (?:
        [Qq]\.?\s*(?P<n1>\d{1,5})[.)]?
      |
        \*{0,2}(?P<n2>\d{1,5})[.)]\*{0,2}
    )
    [ \t]*
    (?=[^\d\n])
    """,
    re.VERBOSE,
)


def find_markers(markdown: str) -> list[Marker]:
    markers:  list[Marker] = []
    seen_nos: set[int]     = set()
    pos = 0
    for line in markdown.split("\n"):
        m = _LINE_RE.match(line)
        if m:
            q_no = int(m.group("n1") or m.group("n2"))
            if q_no not in seen_nos:
                seen_nos.add(q_no)
                markers.append(Marker(start=pos, question_no=q_no))
        pos += len(line) + 1
    markers.sort(key=lambda x: x.start)
    return markers


# ── Option parsing ─────────────────────────────────────────────────────────────

_OPT_RE    = re.compile(r"\(([A-Da-d])\)[ \t]*")
_LABEL_MAP = {"a": "a", "b": "b", "c": "c", "d": "d", "A": "a", "B": "b", "C": "c", "D": "d"}


def _to_slot(label: str, idx: int) -> str:
    if label in _LABEL_MAP:
        return _LABEL_MAP[label]
    return OPTION_LABELS[idx] if idx < 4 else label.lower()


def parse_options(block: str) -> list[str]:
    result  = {lbl: "" for lbl in OPTION_LABELS}
    matches = list(_OPT_RE.finditer(block))
    if not matches:
        return ["", "", "", ""]

    for idx, m in enumerate(matches):
        slot       = _to_slot(m.group(1), idx)
        text_start = m.end()
        text_end   = matches[idx + 1].start() if idx + 1 < len(matches) else len(block)
        raw        = block[text_start:text_end]
        cleaned    = re.sub(r"[ \t]+$", "", raw, flags=re.MULTILINE)
        cleaned    = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

        if slot in result and not result[slot]:
            result[slot] = f"({slot}) {cleaned}"
        elif slot not in result:
            pos_slot = OPTION_LABELS[idx] if idx < 4 else None
            if pos_slot and not result[pos_slot]:
                result[pos_slot] = f"({pos_slot}) {cleaned}"

    return [result[lbl] for lbl in OPTION_LABELS]


# ── Strip leading question number ──────────────────────────────────────────────

_STRIP_PATS = [
    re.compile(r"^\s*(?:\#{1,6}\s*)?[Qq]?\.?\s*\d{1,5}\s*[.)]\s*"),
    re.compile(r"^\s*\*{1,2}\d{1,5}[.)]\*{1,2}\s*"),
]


def strip_number(text: str) -> str:
    for pat in _STRIP_PATS:
        updated = pat.sub("", text, count=1)
        if updated != text:
            return updated.strip()
    return text.strip()


# ── Parse single chunk ─────────────────────────────────────────────────────────

def _split_chunk(chunk: str) -> tuple[str, str]:
    m = _OPT_RE.search(chunk)
    if m:
        return chunk[:m.start()].strip(), chunk[m.start():]
    return chunk.strip(), ""


def make_question(q_no: int, chunk: str, md_path: Path) -> Question:
    chunk    = chunk.replace("\u00a0", " ")
    chunk    = re.sub(r"\n{4,}", "\n\n\n", chunk).strip()
    img_data = collect_images(chunk, md_path, q_no)
    q_raw, opts_block = _split_chunk(chunk)
    q_text   = strip_number(q_raw)
    q_text   = clean_question_text(q_text)
    options  = parse_options(opts_block) if opts_block else ["", "", "", ""]
    return Question(question_no=q_no, question=q_text, options=options, img=img_data)


# ── Orphan block recovery ──────────────────────────────────────────────────────

def _group_option_runs(matches: list[re.Match]) -> list[list[re.Match]]:
    if not matches:
        return []
    runs: list[list[re.Match]] = [[]]
    prev_slot_idx = -1
    for m in matches:
        label     = m.group(1)
        slot      = _LABEL_MAP.get(label, label.lower())
        slot_idx  = OPTION_LABELS.index(slot) if slot in OPTION_LABELS else len(runs[-1])
        if slot_idx <= prev_slot_idx or len(runs[-1]) >= 4:
            runs.append([])
            prev_slot_idx = -1
        runs[-1].append(m)
        prev_slot_idx = slot_idx
    return runs


def recover_orphans(chunk: str, marker_no: int, next_no: int, md_path: Path) -> list[Question]:
    chunk           = chunk.replace("\u00a0", " ")
    chunk           = re.sub(r"\n{4,}", "\n\n\n", chunk).strip()
    all_opt_matches = list(_OPT_RE.finditer(chunk))
    runs            = _group_option_runs(all_opt_matches)

    if len(runs) <= 1:
        return [make_question(marker_no, chunk, md_path)]

    results:   list[Question] = []
    n_missing = next_no - marker_no - 1

    for run_idx, run in enumerate(runs):
        q_no      = marker_no + run_idx
        run_start = run[0].start()
        run_end   = runs[run_idx + 1][0].start() if run_idx + 1 < len(runs) else len(chunk)

        if run_idx == 0:
            q_text_raw = chunk[:run_start].strip()
            q_text_raw = strip_number(q_text_raw)
        else:
            prev_run   = runs[run_idx - 1]
            q_text_raw = chunk[prev_run[-1].end():run_start].strip()

        q_text_raw = clean_question_text(q_text_raw)
        img_data   = collect_images(chunk[run_start:run_end], md_path, q_no)
        options    = parse_options(chunk[run_start:run_end])

        results.append(Question(question_no=q_no, question=q_text_raw, options=options, img=img_data))

    # Track recovered numbers
    recovered_nos = [r.question_no for r in results[1:]]
    if recovered_nos:
        lo, hi = recovered_nos[0], recovered_nos[-1]
        label  = f"Q{lo}" if lo == hi else f"Q{lo}–Q{hi}"
        STATS.recovered.append(label)

    # Track still-missing
    expected = set(range(marker_no + 1, next_no))
    got      = set(r.question_no for r in results)
    for m in sorted(expected - got):
        STATS.still_missing.append(m)

    return results


# ── Main question parser ───────────────────────────────────────────────────────

def parse_questions(md_path: Path) -> dict:
    md_path = Path(md_path)
    reset_stats()

    markdown = read_text(md_path)
    markdown = strip_footer_lines(markdown)
    markers  = find_markers(markdown)

    STATS.detected_in_md = len(markers)

    if not markers:
        _debug_preview(markdown)
        return {"questions": []}

    all_questions: list[Question] = []

    for idx, marker in enumerate(markers):
        chunk_end = markers[idx + 1].start if idx + 1 < len(markers) else len(markdown)
        chunk     = markdown[marker.start:chunk_end]
        next_no   = markers[idx + 1].question_no if idx + 1 < len(markers) else marker.question_no + 1
        gap       = next_no - marker.question_no

        if gap <= 1:
            all_questions.append(make_question(marker.question_no, chunk, md_path))
        else:
            STATS.gaps.append(f"Q{marker.question_no}→Q{next_no} ({gap - 1} missing)")
            recovered = recover_orphans(chunk, marker.question_no, next_no, md_path)
            all_questions.extend(recovered)

    all_questions.sort(key=lambda q: q.question_no)

    STATS.total_in_json       = len(all_questions)
    STATS.with_images         = sum(1 for q in all_questions if q.img is not None)
    STATS.all_question_nos    = [q.question_no for q in all_questions]
    STATS.highest_question_no = max(
        (m.question_no for m in markers), default=0
    )

    return {
        "questions": [
            {
                "page_no":         q.page_no,
                "question_number": q.question_no,
                "question":        q.question,
                "options":         q.options,
                "img":             q.img,
            }
            for q in all_questions
        ]
    }


def _debug_preview(md: str) -> None:
    print("[WARN] No question markers detected!")
    print("[WARN] First 30 lines of your markdown:")
    for i, line in enumerate(md.splitlines()[:30], 1):
        print(f"  {i:>3}: {line}")


# ══════════════════════════════════════════════════════════════════════════════
# ██  ANSWER SIDE  ██  (verbatim from answer_to_json.py)
# ══════════════════════════════════════════════════════════════════════════════

# ---------------------------------------------------------------------------
# Patterns that constitute an answer heading (all three variants).
# Each pattern must expose named groups  "num"  and  "opt".
# ---------------------------------------------------------------------------
_NORMAL_HEADING = re.compile(
    r"(?m)^\s*(?:#{1,6}\s*)?(?P<num>\d{1,5})\s*\.\s*\((?P<opt>[a-dA-D])\)"
)
_TEXT_HEADING = re.compile(
    r"\\text\s*\{\s*(?P<num>\d{1,5})\s*\.\s*\((?P<opt>[a-dA-D])\)"
)
_SPACED_HEADING = re.compile(
    r"(?m)^\s*(?P<num>\d(?:\s+\d){1,4})\s*\.\s*\(\\mathbf\s*\{\s*(?P<opt>[a-dA-D])\s*\}\)"
)


@dataclass
class AnswerMarker:
    start: int           # character position of the heading in the full markdown
    end: int             # character position just after the heading line/block
    question_no: int
    correct_option: str  # 'a', 'b', 'c', or 'd'


def read_answer_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def compact_spaced_number(text: str) -> int:
    return int(re.sub(r"\s+", "", text))


def find_answer_markers(markdown: str) -> list[AnswerMarker]:
    """
    Return one AnswerMarker per answer heading, sorted by appearance order.
    Deduplication is done by question number, keeping the earliest occurrence.
    """
    raw: list[AnswerMarker] = []

    # --- Pattern 1: normal heading on its own line --------------------------
    for m in _NORMAL_HEADING.finditer(markdown):
        line_end = markdown.find("\n", m.end())
        end = line_end + 1 if line_end != -1 else len(markdown)
        raw.append(AnswerMarker(m.start(), end, int(m.group("num")), m.group("opt").lower()))

    # --- Pattern 2: heading inside \text{} in a display-math block ----------
    for m in _TEXT_HEADING.finditer(markdown):
        block_start = markdown.rfind("\n$$", 0, m.start())
        start = block_start + 1 if block_start != -1 else m.start()
        block_end = markdown.find("\n$$", m.end())
        end = block_end + 3 if block_end != -1 else m.end()
        raw.append(AnswerMarker(start, end, int(m.group("num")), m.group("opt").lower()))

    # --- Pattern 3: spaced digits in math blocks ----------------------------
    for m in _SPACED_HEADING.finditer(markdown):
        block_start = markdown.rfind("\n$$", 0, m.start())
        start = block_start + 1 if block_start != -1 else m.start()
        block_end = markdown.find("\n$$", m.end())
        end = block_end + 3 if block_end != -1 else m.end()
        raw.append(
            AnswerMarker(
                start, end,
                compact_spaced_number(m.group("num")),
                m.group("opt").lower(),
            )
        )

    raw.sort(key=lambda marker: marker.start)

    seen_qnos: set[int] = set()
    deduped: list[AnswerMarker] = []
    for marker in raw:
        if marker.question_no in seen_qnos:
            continue
        seen_qnos.add(marker.question_no)
        deduped.append(marker)

    return deduped


# ---------------------------------------------------------------------------
# Image helpers (answer side)
# ---------------------------------------------------------------------------

# Matches markdown image syntax:  ![alt](path)  or  ![alt](path "title")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\((?P<path>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
# Matches HTML image syntax:  <img src="path" ...>
_HTML_IMAGE = re.compile(
    r"<img\b[^>]*\bsrc=[\"'](?P<path>[^\"']+)[\"'][^>]*>",
    re.IGNORECASE,
)


def extract_image_paths(text: str) -> list[str]:
    """Return every image path referenced in *text* (markdown or HTML syntax),
    in document order, including duplicates."""
    paths: list[str] = []
    for m in _MD_IMAGE.finditer(text):
        paths.append(m.group("path").strip())
    for m in _HTML_IMAGE.finditer(text):
        paths.append(m.group("path").strip())
    return paths


def resolve_image_path(image_ref: str, md_path: Path) -> Path | None:
    """
    Resolve *image_ref* (as it appears in the markdown) to an actual file.

    Search order:
      1. Treat as a path relative to the markdown file's directory.
      2. Treat as a path relative to  <md_dir>/images/
      3. Same as (1) but using only the basename (strips any sub-directory
         prefix that MinerU may have stored differently on disk).
      4. Same as (2) but basename only.
      5. For paths without an extension, try every IMAGE_EXTENSION in the
         above locations.
    """
    parsed = urlparse(image_ref)
    if parsed.scheme and parsed.scheme != "file":
        return None  # http/https — cannot read from disk

    # Decode percent-encoding (e.g. %20 → space)
    clean = unquote(parsed.path if parsed.scheme == "file" else image_ref)
    raw = Path(clean)
    md_dir = md_path.parent

    def candidates_for(p: Path) -> list[Path]:
        """All locations to try for a given relative path."""
        if p.is_absolute():
            return [p]
        locs = [
            md_dir / p,                          # relative to .md dir
            md_dir / "images" / p,               # inside images/ folder
            md_dir / p.name,                     # basename only, .md dir
            md_dir / "images" / p.name,          # basename only, images/
        ]
        return locs

    if raw.suffix:
        # Path already has an extension — try known locations directly.
        for candidate in candidates_for(raw):
            if candidate.is_file():
                return candidate
    else:
        # No extension — try every image extension in every location.
        for ext in IMAGE_EXTENSIONS:
            for candidate in candidates_for(raw.with_suffix(ext)):
                if candidate.is_file():
                    return candidate

    return None


def image_to_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def collect_answer_images(raw_slice: str, md_path: Path, question_no: int) -> str | list[str] | None:
    """
    Extract, resolve, and base64-encode EVERY image referenced in *raw_slice*.

    Called on the RAW (unprocessed) slice so that no text-cleaning step can
    corrupt image paths before we read them.

    Returns:
        None            — no images found
        str             — exactly one image (base64)
        list[str]       — two or more images (base64 list)

    Raises FileNotFoundError if any referenced image cannot be found on disk.
    """
    refs = extract_image_paths(raw_slice)
    if not refs:
        return None

    encoded: list[str] = []
    seen: set[str] = set()          # deduplicate identical refs
    for ref in refs:
        if ref in seen:
            continue
        seen.add(ref)

        resolved = resolve_image_path(ref, md_path)
        if resolved is None:
            raise FileNotFoundError(
                f"Question {question_no}: image '{ref}' not found.\n"
                f"  Looked relative to: {md_path.parent}\n"
                f"  and inside:         {md_path.parent / 'images'}"
            )
        encoded.append(image_to_base64(resolved))

    if not encoded:
        return None
    if len(encoded) == 1:
        return encoded[0]
    return encoded


# ---------------------------------------------------------------------------
# Text cleaning (answer side)
# ---------------------------------------------------------------------------

def _fix_spaces(text: str) -> str:
    """
    Fix common spacing problems introduced by MinerU OCR.

    Rules applied OUTSIDE image tags only so that file paths are never
    corrupted:
      1. Missing space between a word char and an opening $ (inline math).
      2. Missing space between a closing $ and a word char.
      3. Missing space after . , ; between two letters.

    Image tags (both markdown  ![]()  and HTML <img>) are temporarily
    replaced with placeholders before substitution and restored afterwards.
    """
    # --- Temporarily remove image tags so their content is never touched ---
    placeholders: list[str] = []

    def stash(m: re.Match) -> str:
        placeholders.append(m.group(0))
        return f"\x00IMG{len(placeholders) - 1}\x00"

    text = _MD_IMAGE.sub(stash, text)
    text = _HTML_IMAGE.sub(stash, text)

    # --- Apply spacing fixes on the image-free text -------------------------

    # 1. word/digit/closing-paren before $  →  insert space
    text = re.sub(r"(?<=[A-Za-z0-9\)\}])\$", " $", text)

    # 2. closing $ before word/digit/opening-paren  →  insert space
    text = re.sub(r"(?<!\\)\$(?=[A-Za-z0-9\(])", "$ ", text)

    # 3. Letter immediately followed by .Letter  →  add space after dot
    #    (heuristic; avoids touching decimal numbers like 3.14)
    text = re.sub(r"(?<=[a-zA-Z])\.(?=[A-Za-z])", ". ", text)
    text = re.sub(r",(?=[A-Za-z])", ", ", text)
    text = re.sub(r";(?=[A-Za-z])", "; ", text)

    # --- Restore image tags -------------------------------------------------
    def restore(m: re.Match) -> str:
        return placeholders[int(m.group(1))]

    text = re.sub(r"\x00IMG(\d+)\x00", restore, text)
    return text


def clean_solution_text(text: str) -> str:
    """Collapse excess blank lines and fix OCR spacing."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _fix_spaces(text)
    return text.strip()


# ---------------------------------------------------------------------------
# Heading removal
# ---------------------------------------------------------------------------

def remove_all_headings(text: str) -> str:
    """
    Remove EVERY occurrence of a question-number + option heading from *text*,
    no matter where it appears — top, middle, inline with solution text,
    or inside a LaTeX math block.

    Patterns removed (case-insensitive for the option letter):

      1. Normal line  : "# 145. (d)"  "145. (d)"  "## 3. (A)"
         - heading is the whole line  -> line is deleted entirely
         - heading is fused with text -> only the heading prefix removed
           e.g. "145. (d)4k" becomes "4k"

      2. text-block   : entire $$...$$ block whose first content is
                        \\text{145.(d)...}

      3. Spaced digits: entire $$...$$ block whose first content is
                        3 9 8 . (\\mathbf{b})

    Image tags are protected so they are never accidentally matched or
    modified by the heading patterns.
    """

    # --- Step 1: protect image tags from being touched ----------------------
    img_stash: list[str] = []

    def stash_img(m: re.Match) -> str:
        img_stash.append(m.group(0))
        return f"\x00IMG{len(img_stash) - 1}\x00"

    text = _MD_IMAGE.sub(stash_img, text)
    text = _HTML_IMAGE.sub(stash_img, text)

    # --- Step 2: remove $$...$$ math blocks that are headings ---------------
    _MATH_TEXT_HEADING = re.compile(
        r"\$\$\s*\\text\s*\{\s*\d{1,5}\s*\.\s*\([a-dA-D]\)[^$]*\$\$",
        re.DOTALL | re.IGNORECASE,
    )
    _MATH_SPACED_HEADING = re.compile(
        r"\$\$\s*\d(?:\s+\d){1,4}\s*\.\s*\(\\mathbf\s*\{\s*[a-dA-D]\s*\}\)\s*\$\$",
        re.DOTALL | re.IGNORECASE,
    )
    text = _MATH_TEXT_HEADING.sub("", text)
    text = _MATH_SPACED_HEADING.sub("", text)

    # --- Step 3: line-by-line removal of normal headings --------------------
    # Matches heading prefix at the start of a line (with optional #-marks).
    # Captures whatever comes after the closing paren as group "rest".
    _LINE_HEADING = re.compile(
        r"^\s*(?:#+\s*)?\d{1,5}\s*\.\s*\([a-dA-D]\)\s*(?P<rest>.*)$",
        re.IGNORECASE,
    )

    output_lines: list[str] = []
    for line in text.split("\n"):
        m = _LINE_HEADING.match(line)
        if m:
            rest = m.group("rest").strip()
            if rest:
                output_lines.append(rest)   # keep the text that followed
            # else: drop the line entirely (heading with nothing after it)
        else:
            output_lines.append(line)

    text = "\n".join(output_lines)

    # Collapse runs of 3+ blank lines left by removed math blocks / headings
    text = re.sub(r"\n{3,}", "\n\n", text)

    # --- Step 4: restore image tags -----------------------------------------
    def restore_img(m: re.Match) -> str:
        return img_stash[int(m.group(1))]

    text = re.sub(r"\x00IMG(\d+)\x00", restore_img, text)

    return text.strip()


# ---------------------------------------------------------------------------
# Main answer parser
# ---------------------------------------------------------------------------

def parse_answers(md_path: Path) -> dict:
    md_path = Path(md_path)
    reset_stats()

    markdown = read_answer_text(md_path).strip()
    markers = find_answer_markers(markdown)
    answers: list[dict] = []

    STATS.detected_in_md = len(markers)

    for index, marker in enumerate(markers):
        # Slice the raw markdown for this answer (heading start → next heading)
        next_start = markers[index + 1].start if index + 1 < len(markers) else len(markdown)
        raw_slice = markdown[marker.start:next_start]

        # ── Images: collected from the RAW slice BEFORE any text modification ──
        # This ensures spacing fixes / heading removal never corrupt image paths.
        img_value = collect_answer_images(raw_slice, md_path, marker.question_no)

        # ── Remove headings from the solution text ──
        solution_text = remove_all_headings(raw_slice)

        # ── Clean up blank lines and fix OCR spacing ──
        # Always clean even if empty, to get a consistent empty string vs None.
        solution_text = clean_solution_text(solution_text)

        # ── Always include the question, even if no solution text was found ──
        # Questions with no solution get SolutionData: null instead of being skipped.
        answers.append(
            {
                "Index": str(marker.question_no),
                "correctOption": marker.correct_option,
                "SolutionData": solution_text if solution_text else None,
                "img": img_value,
            }
        )

    # ── Fill the SAME stats the question side fills, so the terminal summary
    #    printed for answers is identical in shape to the question summary. ──
    STATS.total_in_json       = len(answers)
    STATS.with_images         = sum(1 for a in answers if a["img"] is not None)
    STATS.all_question_nos    = [int(a["Index"]) for a in answers]
    STATS.highest_question_no = max((m.question_no for m in markers), default=0)

    return {"answers": answers}


# ══════════════════════════════════════════════════════════════════════════════
# ██  SHARED TERMINAL SUMMARY  ██
#     Same block for questions AND answers (this is the only behaviour change
#     made to the answer side).
# ══════════════════════════════════════════════════════════════════════════════

def _compact(nums: list[int]) -> str:
    if not nums:
        return "None"
    groups = []
    start = end = nums[0]
    for n in nums[1:]:
        if n == end + 1:
            end = n
        else:
            groups.append(str(start) if start == end else f"{start}–{end}")
            start = end = n
    groups.append(str(start) if start == end else f"{start}–{end}")
    return ", ".join(groups) + f"  (total: {len(nums)})"


def print_summary(md_path: Path, out_path: Path, document_type: str = "questions") -> None:
    st = STATS

    # Highest number actually seen in the markdown
    highest = st.highest_question_no if st.highest_question_no else st.detected_in_md

    # Every number from 1..highest that is NOT in JSON is missing
    in_json_nos = set(st.all_question_nos)
    all_expected = set(range(1, highest + 1))
    truly_missing = sorted(all_expected - in_json_nos)

    label = "question" if document_type == "questions" else "answer"
    in_json_label = "Questions in JSON" if document_type == "questions" else "Answers in JSON"

    print()
    print(f"  Total / Highest {label:<8} : {highest}")
    print(f"  {in_json_label:<24} : {st.total_in_json}")
    print(f"  Missing list             : {_compact(truly_missing)}")
    print(f"  Saved to                 : {out_path}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# ██  PUBLIC API  ██
# ══════════════════════════════════════════════════════════════════════════════

def extract_with_rules(
    md_path: str | Path,
    document_type: Literal["questions", "answers"],
) -> dict[str, Any]:
    """Rule-based extraction for either document type."""
    md_path = Path(md_path)
    if document_type == "questions":
        return parse_questions(md_path)
    if document_type == "answers":
        return parse_answers(md_path)
    raise ValueError(f"Unsupported QA document type: {document_type}")


def detect_document_type(md_path: str | Path) -> Literal["questions", "answers"]:
    """
    Cheap heuristic used only when the caller does not say which type it is.

    Answer files are dominated by "<n>. (x)" style headings; question files are
    dominated by "<n>." markers followed by (a)/(b)/(c)/(d) option blocks.
    """
    md_path = Path(md_path)
    text = read_text(md_path)
    answer_hits = len(find_answer_markers(text))
    question_hits = len(find_markers(text))
    return "answers" if answer_hits >= max(1, question_hits * 0.6) else "questions"


def generate_qa_json(
    parse_dir: str | Path,
    file_stem: str,
    document_type: DocumentType,
    *,
    output_path: str | Path | None = None,
    verbose: bool = True,
    **_ignored: Any,
) -> Path | None:
    """
    Generate the final exam JSON next to MinerU's Markdown output.

    `**_ignored` swallows legacy model-related keyword arguments
    (source_backend, model_base_url, model_name, api_key, model_caller,
    allow_rule_fallback, ...) so existing call sites keep working. Extraction
    is now always rule-based — no model is ever called.
    """
    if document_type == "none":
        return None

    parse_dir = Path(parse_dir)
    markdown_path = parse_dir / f"{file_stem}.md"
    if not markdown_path.is_file():
        # Fall back to "the single .md in this folder" like the standalone
        # scripts do, so an unexpected stem does not break the run.
        markdown_path = find_single_markdown(parse_dir)

    payload = extract_with_rules(markdown_path, document_type)

    if output_path is not None:
        out = Path(output_path)
    elif document_type == "questions":
        out = parse_dir / f"{file_stem}_questions.json"
    else:
        out = parse_dir / f"{file_stem}_answers.json"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if verbose:
        print_summary(markdown_path, out, document_type)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# ██  CLI  ██
# ══════════════════════════════════════════════════════════════════════════════

def default_output(folder: Path, document_type: str) -> Path:
    d = Path(__file__).resolve().parent / "json"
    d.mkdir(parents=True, exist_ok=True)
    suffix = "questions" if document_type == "questions" else "answers"
    return d / f"{folder.name}_{suffix}.json"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Convert a MinerU markdown folder → questions/answers JSON"
    )
    ap.add_argument("folder", help="Folder containing the .md file")
    ap.add_argument(
        "-t", "--type",
        choices=["questions", "answers", "auto"],
        default="auto",
        help="Document type (default: auto-detect)",
    )
    ap.add_argument("-o", "--output", help="Output JSON path (optional)")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        print(f"[ERROR] Not a directory: {folder}")
        return 1

    md_path = find_single_markdown(folder)

    doc_type = args.type
    if doc_type == "auto":
        doc_type = detect_document_type(md_path)
        print(f"  Detected type            : {doc_type}")

    result = extract_with_rules(md_path, doc_type)

    out = Path(args.output).resolve() if args.output else default_output(folder, doc_type)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.flush()

    print_summary(md_path, out, doc_type)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())