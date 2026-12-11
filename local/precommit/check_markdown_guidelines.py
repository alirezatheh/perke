"""Validate repository markdown guidelines.

Rules enforced:
- No manual table of contents.
- Headings are title cased: every word starts with a capital, and minor
  words that are neither first nor last start with a lower case letter.
  Inline code spans, package and app names, identifiers, acronyms, and
  single-letter words keep the case they were written with.
- Use `-` for bullet points (not `*` or `+`).
- Use `*` for italic and `**` for bold (not `_` / `__`).
- Use `>` for notes (flag plain "Note:" lines).
- Use one line separator (`---`) before `##` headings.
- Use one empty line before a `---` separator, so the line above it is not
  parsed as a setext heading.
- Use one empty line before `##+` headings.
- No empty line after `##+` headings.
- Tables must have aligned columns with exactly one space padding.
- Do not hard-wrap prose lines in Markdown files or Jupyter notebook
  Markdown cells; keep each paragraph, list item, or blockquote paragraph
  on a single line.

Pass --fix to automatically fix issues where possible.
"""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.rules_block import (
    StateBlock,
)
from markdown_it.rules_block import blockquote as md_blockquote
from markdown_it.rules_block import html_block as md_html_block
from markdown_it.rules_block import lheading as md_lheading
from markdown_it.rules_block import paragraph as md_paragraph
from markdown_it.rules_block import table as md_table
from markdown_it.rules_block.html_block import HTML_SEQUENCES
from markdown_it.token import Token

REPO_ROOT = Path(__file__).resolve().parents[2]

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
HEADING_TOKEN_RE = re.compile(r"`[^`]*`|[A-Za-z][A-Za-z0-9_'’]*")
STAR_OR_PLUS_BULLET_RE = re.compile(r"^\s*([*+])\s+")
MANUAL_TOC_RE = re.compile(r"^\s*[-*+]\s+\[[^\]]+\]\(#.+\)\s*$", re.IGNORECASE)
ITALIC_UNDERSCORE_RE = re.compile(r"(?<![\w`])_(\S(?:.*?\S)?)_(?![\w`])")
BOLD_UNDERSCORE_RE = re.compile(r"(?<![\w`])__(\S(?:.*?\S)?)__(?![\w`])")
NOTE_LINE_RE = re.compile(r"^\s*note\s*:", re.IGNORECASE)
TABLE_ROW_RE = re.compile(r"^\|.+\|$")
TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-+:?$")
HORIZONTAL_RULE_RE = re.compile(r"^-{3,}$")
FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
FRONTMATTER_LIST_MARKER_RE = re.compile(r"^\d+[.)](?:\s|$)")
BARE_LIST_MARKER_RE = re.compile(r"^(?:[-*+]|\d+[.)])$")
LIST_MARKER_PREFIX_RE = re.compile(r"^([ \t]*)([-*+]|\d{1,9}[.)])([ \t]*)(.*)$")
INDENTED_ALPHA_LIST_RE = re.compile(r"^(\s+)([a-z][.)])(\s+)(.*)$")
REF_LINK_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*\S")
FOOTNOTE_DEF_RE = re.compile(r"^\s*\[\^[^\]]+\]:")
STANDALONE_IMAGE_RE = re.compile(
    r"^\s*(?:!\[[^\]]*\]\([^)]*\)|\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\))\s*$"
)
GITHUB_ALERT_RE = re.compile(
    r"^\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$",
    re.IGNORECASE,
)
HTML_BLOCK_TYPE7_RE = re.compile(
    r"^(?:<[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z_:][\w.:-]*"
    r"(?:\s*=\s*(?:[^\s\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*\s*/?>"
    r"|</[A-Za-z][A-Za-z0-9-]*\s*>)$"
)
HTML_STANDALONE_TAG_RE = re.compile(
    r"^\s*</?(?:br|img)(?:\s|>|/>|$)",
    re.IGNORECASE,
)
HTML_SOURCE_BLOCK_OPEN_RE = re.compile(
    r"^</?source(?:\s|>|/>|$)",
    re.IGNORECASE,
)
DEDENTED_BLOCK_STARTER_RE = re.compile(
    r"^(?:>|#{1,6}(?:[ \t]|$)|(?:=+|-+)[ \t]*$"
    r"|(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)"
    r"|(?:\*[ \t]*){3,}$|(?:-[ \t]*){3,}$|(?:_[ \t]*){3,}$)"
)
YAML_KEY_LINE_RE = re.compile(
    r"""^(?:"[^"\n]+"\s*|'[^'\n]+'\s*|"""
    r"""[^\s:*#>|`~](?:[^:\n]|:(?=\S))*?):(?:\s|$)"""
)
YAML_SEQ_ITEM_RE = re.compile(r"^-(?:\s|$)")
SKIP_INLINE_KINDS = frozenset(
    {
        "frontmatter",
        "fence",
        "indented_code",
        "html_block",
        "math",
    }
)
BLOCK_TOKEN_KINDS = {
    "fence": "fence",
    "code_block": "indented_code",
    "html_block": "html_block",
    "math_block": "math",
    "table_open": "table",
}
LIST_BLOCK_INNER_KINDS = frozenset(
    {
        "fence",
        "indented_code",
        "html_block",
        "math",
        "table",
    }
)
WRAPPED_LINE_MESSAGE = (
    "Do not hard-wrap prose lines in Markdown; keep each paragraph, list item,"
    " or blockquote paragraph on a single line."
)

MINOR_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "from",
        "in",
        "into",
        "nor",
        "of",
        "on",
        "onto",
        "or",
        "over",
        "per",
        "so",
        "the",
        "to",
        "up",
        "via",
        "vs",
        "with",
        "yet",
    }
)


def _package_names() -> frozenset[str]:
    """Collect the repo's package names, which stay lowercase in headings.

    Packages are referred to by their directory or distribution name even
    outside backticks, so their lowercase spelling is preserved in headings.

    Returns:
        The repository name and every package directory name under `src/`.
    """
    names = {REPO_ROOT.name}
    src = REPO_ROOT / "src"
    if src.is_dir():
        names.update(
            path.name
            for path in src.iterdir()
            if path.is_dir() and not path.name.endswith(".egg-info")
        )
    return frozenset(names)


LOWERCASE_WORDS = _package_names()


@dataclass
class Violation:
    """A single markdown guideline violation."""

    line_no: int
    message: str
    fixable: bool = True


def _title_case_word(word: str, position: int, total: int) -> str:
    """Return a heading word with the case the guidelines require.

    Args:
        word: The word as it appears in the heading.
        position: The word's zero-based index among the heading's words.
        total: How many words the heading has.

    Returns:
        The word, capitalized unless it is a package name, an identifier,
        an acronym, or a minor word in neither the first nor the last slot.
        Single-letter words keep the case they were written with, so the `a`
        of "a verifier" and the `A` of "Option A" both survive.
    """
    if word in LOWERCASE_WORDS:
        return word
    if any(char.isdigit() or char == "_" for char in word):
        return word
    if position in (0, total - 1):
        return word[0].upper() + word[1:]
    if word.lower() in MINOR_WORDS:
        if len(word) == 1:
            return word
        return word[0].lower() + word[1:]
    if any(char.isupper() for char in word[1:]):
        return word
    return word[0].upper() + word[1:]


def _to_title_case(text: str) -> str:
    """Rewrite a heading in the repo's title case.

    Inline code spans count as words when working out which slot is first
    and which is last, so a heading ending in `` `main.py` `` does not drag
    the minor word before it into a capital.

    Args:
        text: The heading text, without its leading hashes.

    Returns:
        The heading in title case, with inline code spans left untouched.
    """
    tokens = list(HEADING_TOKEN_RE.finditer(text))
    pieces = []
    cursor = 0
    for position, token in enumerate(tokens):
        word = token.group()
        pieces.append(text[cursor : token.start()])
        if word.startswith("`"):
            pieces.append(word)
        else:
            pieces.append(_title_case_word(word, position, len(tokens)))
        cursor = token.end()
    pieces.append(text[cursor:])
    return "".join(pieces)


def _is_capitalized_heading(text: str) -> bool:
    """Check that every word of a heading is capitalized."""
    return text == _to_title_case(text)


def _count_blank_lines_before(lines: list[str], index: int) -> int:
    count = 0
    i = index - 1
    while i >= 0 and lines[i].strip() == "":
        count += 1
        i -= 1
    return count


def _required_blank_lines_before_heading(level: int) -> int | None:
    """Return required blank lines before a heading level."""
    if level >= 2:
        return 1
    return None


def _normalize_blank_lines_before(result: list[str], required: int) -> None:
    """Force the trailing blank lines of `result` to `required`.

    Args:
        result: The lines emitted so far, modified in place.
        required: The number of blank lines to leave at the end.
    """
    blank_count = 0
    index = len(result) - 1
    while index >= 0 and result[index].strip() == "":
        blank_count += 1
        index -= 1

    if index < 0:
        return

    while blank_count > required:
        result.pop()
        blank_count -= 1
    while blank_count < required:
        result.append("")
        blank_count += 1


def _is_allowed_blank_after_heading(lines: list[str], index: int) -> bool:
    """Allow blank-after-heading if needed for next heading."""
    if index + 1 >= len(lines) or lines[index + 1].strip() != "":
        return False

    next_idx = index + 1
    blank_count = 0
    while next_idx < len(lines) and lines[next_idx].strip() == "":
        blank_count += 1
        next_idx += 1

    if next_idx >= len(lines):
        return False

    next_heading_match = HEADING_RE.match(lines[next_idx])
    if not next_heading_match:
        return False

    next_level = len(next_heading_match.group(1))
    required = _required_blank_lines_before_heading(level=next_level)
    return required is not None and blank_count == required


def _find_previous_non_empty_index(lines: list[str], index: int) -> int | None:
    """Return index of previous non-empty line before `index`, if any."""
    i = index - 1
    while i >= 0:
        if lines[i].strip() != "":
            return i
        i -= 1
    return None


def _split_lines_lf(text: str) -> list[str]:
    """Split `text` on LF only (stripping trailing CR).

    Avoids `str.splitlines()`, which also splits on form feed, vertical tab,
    NEL, U+2028, and U+2029.

    Args:
        text: Input text.

    Returns:
        Lines without trailing LF or CRLF terminators.
    """
    if not text:
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


def _frontmatter_end(lines: list[str]) -> int | None:
    """Return the index of the closing YAML frontmatter delimiter.

    Validates lines between the opening and closing column-0 `---` delimiters
    so YAML mappings (including empty `---`/`---`, trailing blank lines,
    namespaced/numeric/special keys like `og:title` or `$schema`, single-`#`
    comments, indented continuations, and column-0 sequences under empty-value
    keys) are preserved while leading `---` thematic breaks before Markdown
    sections are rejected.

    Args:
        lines: The lines of the document.

    Returns:
        The index of the closing `---`, or None when there is no
        frontmatter block.
    """
    if len(lines) < 2 or lines[0].rstrip() != "---":
        return None
    if lines[1].rstrip() == "---":
        return 1
    if not lines[1].strip():
        return None
    saw_key = False
    allow_root_seq = False
    for index in range(1, len(lines)):
        line = lines[index]
        stripped = line.strip()
        if line.rstrip() == "---":
            return index if saw_key else None
        if not stripped:
            continue
        if line[0] in (" ", "\t"):
            if not saw_key:
                return None
            continue
        if line.startswith("#"):
            if line.startswith("##"):
                return None
            continue
        if (
            line.startswith(">")
            or STAR_OR_PLUS_BULLET_RE.match(line)
            or TABLE_ROW_RE.match(stripped)
        ):
            return None
        if YAML_SEQ_ITEM_RE.match(line):
            if allow_root_seq:
                continue
            return None
        if FRONTMATTER_LIST_MARKER_RE.match(line):
            return None
        key_match = YAML_KEY_LINE_RE.match(line)
        if key_match:
            saw_key = True
            after_colon = line[key_match.end() :].strip()
            allow_root_seq = (not after_colon) or after_colon.startswith("#")
            continue
        return None
    return None


def _check_horizontal_rule(
    lines: list[str], index: int, line_no: int
) -> list[Violation]:
    """Check that a `---` separator has exactly one empty line above it.

    A `---` placed directly under a paragraph is parsed as a setext
    heading, which silently turns that paragraph into an `<h2>` instead of
    drawing a separator.

    Args:
        lines: The lines of the document.
        index: The index of the `---` line.
        line_no: The one-based line number of the `---` line.

    Returns:
        The violations found, if any.
    """
    if index == 0:
        return []
    if _find_previous_non_empty_index(lines=lines, index=index) is None:
        return []
    if _count_blank_lines_before(lines=lines, index=index) == 1:
        return []
    return [
        Violation(
            line_no,
            "Use exactly one empty line before a `---` separator, otherwise"
            " the line above it is parsed as a setext heading.",
        )
    ]


def _is_md_file(path: Path) -> bool:
    return path.suffix.lower() in {".md", ".markdown"}


def _is_notebook_file(path: Path) -> bool:
    return path.suffix.lower() == ".ipynb"


def _is_fence_open(line: str) -> tuple[str, int] | None:
    """Return `(fence_char, fence_len)` when `line` opens a fenced code block.

    Args:
        line: The markdown line to inspect.

    Returns:
        The fence character and fence length, or None if not an opening fence.
    """
    match = FENCE_OPEN_RE.match(line)
    if not match:
        return None
    fence, info = match.group(1), match.group(2)
    fence_char = fence[0]
    if fence_char == "`" and "`" in info:
        return None
    return (fence_char, len(fence))


def _indent_columns(line: str, start_column: int = 0) -> int:
    """Return the visual width of leading spaces and tabs (tab stop 4).

    Args:
        line: Line or slice whose leading whitespace is measured.
        start_column: Visual column where `line` begins.

    Returns:
        Visual column count of leading spaces and tabs.
    """
    column = start_column
    for char in line:
        if char == " ":
            column += 1
        elif char == "\t":
            column += 4 - column % 4
        else:
            break
    return column - start_column


def _has_hard_line_break(line: str) -> bool:
    """Return True when `line` requests an explicit Markdown hard break."""
    return line.endswith("  ") or line.endswith("\\")


def _join_wrapped_lines(prev: str, curr: str) -> str:
    """Join a wrapped continuation line onto the previous line.

    Args:
        prev: The preceding line.
        curr: The continuation line.

    Returns:
        The joined single line.
    """
    left = prev.rstrip()
    right = curr.lstrip()
    if left.endswith("`/") and right.startswith("`"):
        return left + right
    if (
        left.endswith("|")
        and len(left) >= 2
        and left[-2] != " "
        and left.count("`") % 2 == 1
    ):
        return left + right
    return f"{left} {right}"


def _is_display_math_close(stripped: str) -> bool:
    """Return True when `stripped` closes an open display math block."""
    if not stripped.endswith("$$") or stripped.endswith("\\$$"):
        return False
    return "$$" not in stripped[:-2].replace("\\$$", "")


def _find_display_math_close(
    state: StateBlock,
    start_line: int,
    end_line: int,
    allow_blank: bool,
) -> int | None:
    """Return the exclusive end line of a multi-line `$$` block, or None.

    Args:
        state: Active `markdown-it-py` block parser state.
        start_line: First line after the `$$` opener to inspect.
        end_line: Exclusive upper bound of lines in the current container.
        allow_blank: Whether blank lines are allowed inside the math block.

    Returns:
        Exclusive line index after the closing `$$`, or None if unclosed.
    """
    saw_blank = False
    line_idx = start_line
    while line_idx < end_line:
        pos = state.bMarks[line_idx] + state.tShift[line_idx]
        raw = state.src[pos : state.eMarks[line_idx]]
        stripped = raw.strip()
        if not stripped:
            if not allow_blank:
                return None
            saw_blank = True
            line_idx += 1
            continue
        if state.blkIndent > 0 and state.sCount[line_idx] < state.blkIndent:
            if saw_blank or DEDENTED_BLOCK_STARTER_RE.match(raw):
                return None
        if _is_display_math_close(stripped):
            return line_idx + 1
        if _is_fence_open(raw) is not None:
            return None
        line_idx += 1
    return None


def _consume_lazy_tail(
    state: StateBlock,
    start_line: int,
    end_line: int,
) -> None:
    """Keep lazy continuation lines after container-nested `$$` inside it.

    Args:
        state: Active `markdown-it-py` block parser state.
        start_line: First line immediately after the closed `math_block`.
        end_line: Exclusive upper bound of lines in the current container.
    """
    if (
        start_line >= end_line
        or state.isEmpty(start_line)
        or state.sCount[start_line] >= state.blkIndent
    ):
        return
    old_parent = state.parentType
    state.parentType = "paragraph"
    try:
        for terminator_rule in state.md.block.ruler.getRules("paragraph"):
            if terminator_rule(state, start_line, end_line, True):
                return
        # Check setext headings before falling back to a plain paragraph;
        # `md_lheading` mutates `state.parentType` without restoring on False.
        if md_lheading(state, start_line, end_line, False):
            return
    finally:
        state.parentType = old_parent
    md_paragraph(state, start_line, end_line, False)


def _math_block_rule(
    state: StateBlock,
    start_line: int,
    end_line: int,
    silent: bool,
) -> bool:
    """Recognize `$$...$$` display math blocks in `markdown-it-py`.

    Args:
        state: Active `markdown-it-py` block parser state.
        start_line: Zero-based candidate opener line index.
        end_line: Exclusive upper bound of lines in the current container.
        silent: When True, only check whether a math block starts here.

    Returns:
        True when a closed display math block starts at `start_line`.
    """
    if state.sCount[start_line] - state.blkIndent >= 4:
        return False
    pos = state.bMarks[start_line] + state.tShift[start_line]
    stripped = state.src[pos : state.eMarks[start_line]].strip()
    if not stripped.startswith("$$") or stripped.startswith("$$$"):
        return False

    rest = stripped[2:]
    if rest:
        if rest.endswith("$$") and not rest.endswith("\\$$"):
            if silent or "$$" in rest[:-2].replace("\\$$", ""):
                return False
            next_line = start_line + 1
        elif "$$" in rest.replace("\\$$", ""):
            return False
        else:
            found = _find_display_math_close(
                state=state,
                start_line=start_line + 1,
                end_line=end_line,
                allow_blank=False,
            )
            if found is None:
                return False
            next_line = found
    else:
        found = _find_display_math_close(
            state=state,
            start_line=start_line + 1,
            end_line=end_line,
            allow_blank=True,
        )
        if found is None:
            return False
        next_line = found

    if silent:
        return True
    token = state.push("math_block", "math", 0)
    token.block = True
    token.markup = "$$"
    token.map = [start_line, next_line]
    state.line = next_line
    _consume_lazy_tail(state=state, start_line=next_line, end_line=end_line)
    return True


def _source_html_block_rule(
    state: StateBlock,
    start_line: int,
    end_line: int,
    silent: bool,
) -> bool:
    """Match CommonMark 0.29 / GFM type-6 `<source>` HTML blocks.

    `markdown-it-py` 4.x follows CommonMark 0.31, which removed `<source>`
    from the type-6 HTML block tag list; GitHub `cmark-gfm` still treats
    `<source>` as a type-6 HTML block opener.

    Args:
        state: Active `markdown-it-py` block parser state.
        start_line: Zero-based candidate opener line index.
        end_line: Exclusive upper bound of lines in the current container.
        silent: When True, only check whether a `<source>` HTML block starts.

    Returns:
        True when a `<source>` HTML block starts at `start_line`.
    """
    if state.sCount[start_line] - state.blkIndent >= 4:
        return False
    pos = state.bMarks[start_line] + state.tShift[start_line]
    raw = state.src[pos : state.eMarks[start_line]]
    if not HTML_SOURCE_BLOCK_OPEN_RE.match(raw):
        return False
    if silent:
        return True
    next_line = start_line + 1
    while next_line < end_line:
        if state.sCount[next_line] < state.blkIndent or state.isEmpty(next_line):
            break
        next_line += 1
    token = state.push("html_block", "", 0)
    token.map = [start_line, next_line]
    token.content = state.getLines(start_line, next_line, state.blkIndent, True)
    state.line = next_line
    return True


def _blockquote_rule(
    state: StateBlock,
    start_line: int,
    end_line: int,
    silent: bool,
) -> bool:
    """Prevent 4-space-indented `>` lines from continuing a blockquote.

    `markdown-it-py`'s `blockquote` checks `src[pos] == ">"` on continuation
    lines without checking `is_code_block`, unlike CommonMark and GitHub
    `cmark-gfm` where 4+ columns of indentation cannot be a blockquote marker.

    Args:
        state: Active `markdown-it-py` block parser state.
        start_line: Zero-based candidate blockquote opening line index.
        end_line: Exclusive upper bound of lines in the current container.
        silent: When True, only check whether a blockquote starts here.

    Returns:
        True when a blockquote starts at `start_line`.
    """
    pos = state.bMarks[start_line] + state.tShift[start_line]
    if (
        silent
        or state.is_code_block(start_line)
        or pos >= state.eMarks[start_line]
        or state.src[pos] != ">"
    ):
        return md_blockquote(state, start_line, end_line, silent)

    last_empty = not state.src[pos + 1 : state.eMarks[start_line]].strip(" \t")
    saved_tshift: list[tuple[int, int]] = []
    old_parent = state.parentType
    terminator_rules = state.md.block.ruler.getRules("blockquote")
    try:
        state.parentType = "blockquote"
        for line_idx in range(start_line + 1, end_line):
            line_pos = state.bMarks[line_idx] + state.tShift[line_idx]
            line_end = state.eMarks[line_idx]
            if line_pos >= line_end:
                break
            if state.is_code_block(line_idx):
                if state.tShift[line_idx] > 0 and state.src[line_pos] == ">":
                    saved_tshift.append((line_idx, state.tShift[line_idx]))
                    state.tShift[line_idx] -= 1
                if last_empty:
                    break
                continue
            if state.src[line_pos] == ">" and state.sCount[line_idx] >= state.blkIndent:
                last_empty = not state.src[line_pos + 1 : line_end].strip(" \t")
                continue
            if last_empty:
                break
            if any(rule(state, line_idx, end_line, True) for rule in terminator_rules):
                break
        state.parentType = old_parent
        return md_blockquote(state, start_line, end_line, False)
    finally:
        state.parentType = old_parent
        for line_idx, orig_shift in saved_tshift:
            state.tShift[line_idx] = orig_shift


def _html_block_rule(
    state: StateBlock,
    start_line: int,
    end_line: int,
    silent: bool,
) -> bool:
    """Allow type-7 HTML blocks to terminate lazy container continuations.

    `markdown-it-py` returns False in silent mode for type-7 HTML blocks even
    when terminating a blockquote, table, or dedented list paragraph, whereas
    CommonMark and GitHub `cmark-gfm` only disallow type-7 HTML blocks from
    interrupting a paragraph inside a matched container.

    Args:
        state: Active `markdown-it-py` block parser state.
        start_line: Zero-based candidate HTML block line index.
        end_line: Exclusive upper bound of lines in the current container.
        silent: When True, only check whether an HTML block starts here.

    Returns:
        True when an HTML block starts at `start_line`.
    """
    if md_html_block(state, start_line, end_line, silent):
        return True
    if (
        not silent
        or state.is_code_block(start_line)
        or not (
            state.parentType in ("blockquote", "table")
            or (
                state.parentType == "paragraph"
                and state.sCount[start_line] < state.blkIndent
            )
        )
    ):
        return False
    pos = state.bMarks[start_line] + state.tShift[start_line]
    line_text = state.src[pos : state.eMarks[start_line]]
    return line_text.startswith("<") and bool(HTML_SEQUENCES[6][0].search(line_text))


def _build_markdown_parser() -> MarkdownIt:
    """Create the CommonMark + GFM table + display-math parser."""
    parser = MarkdownIt("commonmark").enable("table")
    # Default maxNesting (20) drops block tokens past ~10 nested list levels;
    # 100 supports ~50 nested lists while keeping safe recursion headroom.
    parser.options["maxNesting"] = 100
    orig_tokenize = parser.block.tokenize

    def _bounded_tokenize(
        state: StateBlock,
        start_line: int,
        end_line: int,
    ) -> None:
        old_line_max = state.lineMax
        state.lineMax = end_line
        try:
            orig_tokenize(state, start_line, end_line)
        finally:
            state.lineMax = old_line_max

    parser.block.tokenize = _bounded_tokenize
    parser.block.ruler.at(
        "blockquote",
        _blockquote_rule,
        {"alt": ["paragraph", "reference", "blockquote", "list"]},
    )
    parser.block.ruler.at(
        "html_block",
        _html_block_rule,
        {"alt": ["paragraph", "reference", "blockquote"]},
    )
    # `markdown-it-py` runs `table` before block containers and headings, while
    # GitHub `cmark-gfm` gives lists, quotes, fences, HTML, and headings
    # precedence over pipe tables.
    parser.block.ruler.disable(["table"])
    parser.block.ruler.before(
        "lheading",
        "gfm_table",
        md_table,
        {"alt": ["paragraph", "reference"]},
    )
    parser.block.ruler.before(
        "html_block",
        "source_html_block",
        _source_html_block_rule,
        {"alt": ["paragraph", "reference", "blockquote", "list"]},
    )
    parser.block.ruler.before(
        "fence",
        "math_block",
        _math_block_rule,
        {"alt": ["paragraph", "reference", "blockquote", "list"]},
    )
    return parser


_MD_PARSER = _build_markdown_parser()


def _parse_markdown_lines(
    lines: list[str],
    allow_frontmatter: bool = True,
) -> tuple[int, list[Token]]:
    """Parse `lines` after optional YAML frontmatter into `markdown-it` tokens.

    Args:
        lines: Source Markdown lines without trailing newlines.
        allow_frontmatter: Whether to skip a leading `---` YAML frontmatter
            block before parsing Markdown.

    Returns:
        A tuple of `(body_offset, tokens)` where `body_offset` is the
        zero-based index of the first non-frontmatter line.
    """
    offset = 0
    if allow_frontmatter:
        fm_end = _frontmatter_end(lines)
        if fm_end is not None:
            offset = fm_end + 1
    body_lines = lines[offset:]
    if not body_lines:
        return offset, []
    # Replace bare CR so markdown-it-py never splits a line and shifts maps.
    body_text = "\n".join(line.replace("\r", " ") for line in body_lines) + "\n"
    tokens = _MD_PARSER.parse(body_text)
    return offset, tokens


def _classify_markdown_lines(
    lines: list[str],
    allow_frontmatter: bool = True,
    parsed: tuple[int, list[Token]] | None = None,
) -> list[str]:
    """Return block-level kind tags for each Markdown line.

    Args:
        lines: Source Markdown lines without trailing newlines.
        allow_frontmatter: Whether to treat a leading `---` block as YAML
            frontmatter.
        parsed: Optional pre-parsed `(body_offset, tokens)` tuple for `lines`.

    Returns:
        List of kind tags aligned 1-to-1 with `lines`.
    """
    total = len(lines)
    kinds = ["content"] * total
    if parsed is None:
        offset, tokens = _parse_markdown_lines(
            lines=lines,
            allow_frontmatter=allow_frontmatter,
        )
    else:
        offset, tokens = parsed

    for idx in range(offset):
        kinds[idx] = "frontmatter"

    for idx in range(offset, total):
        if not lines[idx].strip():
            kinds[idx] = "blank"

    list_item_starts: set[int] = set()
    for token in tokens:
        if not token.map:
            continue
        start = token.map[0] + offset
        end = min(token.map[1] + offset, total)
        if token.type == "list_item_open":
            list_item_starts.add(start)
            continue
        mapped_kind = BLOCK_TOKEN_KINDS.get(token.type)
        if mapped_kind is not None:
            for line_idx in range(start, end):
                kinds[line_idx] = mapped_kind

    for line_idx in list_item_starts:
        if line_idx < total and kinds[line_idx] in LIST_BLOCK_INNER_KINDS:
            kinds[line_idx] = "list_block"

    return kinds


def _is_non_merging_paragraph_line(content_line: str) -> bool:
    """Return True for lines inside a paragraph that must stay standalone."""
    stripped = content_line.strip()
    return bool(
        STANDALONE_IMAGE_RE.match(content_line)
        or GITHUB_ALERT_RE.match(content_line)
        or FOOTNOTE_DEF_RE.match(content_line)
        or HTML_STANDALONE_TAG_RE.match(content_line)
        or HTML_BLOCK_TYPE7_RE.match(stripped)
        or REF_LINK_DEF_RE.match(content_line)
        or TABLE_ROW_RE.match(stripped)
    )


def _strip_leading_columns(
    text: str,
    columns: int,
    start_column: int = 0,
) -> str:
    """Drop `columns` visual columns from `text` starting at `start_column`."""
    col = start_column
    target = start_column + columns
    idx = 0
    length = len(text)
    while idx < length and col < target:
        if text[idx] == "\t":
            next_col = col + 4 - (col % 4)
            if next_col > target:
                return (" " * (next_col - target)) + text[idx + 1 :]
            col = next_col
        else:
            col += 1
        idx += 1
    return text[idx:]


def _strip_one_blockquote_marker(
    text: str,
    start_column: int = 0,
) -> tuple[str, bool, int]:
    """Strip one CommonMark `>` marker if indented under 4 columns."""
    col = start_column
    idx = 0
    length = len(text)
    while idx < length and text[idx] in (" ", "\t"):
        if text[idx] == "\t":
            col += 4 - (col % 4)
        else:
            col += 1
        idx += 1
    if col - start_column >= 4 or idx >= length or text[idx] != ">":
        return text, False, start_column
    idx += 1
    col += 1
    if idx < length and text[idx] == " ":
        return text[idx + 1 :], True, col + 1
    if idx < length and text[idx] == "\t":
        remaining = (4 - (col % 4)) - 1
        return (" " * remaining) + text[idx + 1 :], True, col + 1
    return text[idx:], True, col


def _strip_container_prefixes(
    line: str,
    containers: list[tuple[str, int]],
    allow_marker: bool = False,
) -> tuple[str, int]:
    """Strip enclosing list and blockquote prefixes in nesting order.

    Args:
        line: Raw line from the source document.
        containers: Active container stack (`("bq", 0)` or `("list", width)`)
            from outermost to innermost.
        allow_marker: When True, strip list column widths unconditionally so a
            nested item starting on the same line as an outer marker drops the
            outer marker; when False, only strip leading whitespace columns.

    Returns:
        `(stripped_text, start_column)` with matching container prefixes
        removed and `start_column` set to the visual column where
        `stripped_text` begins in `line`.
    """
    text = line
    col = 0
    for kind, width in containers:
        if kind == "bq":
            text, stripped, col = _strip_one_blockquote_marker(
                text=text,
                start_column=col,
            )
            if not stripped:
                break
        else:
            if not allow_marker and _indent_columns(text, start_column=col) < width:
                break
            text = _strip_leading_columns(text, width, start_column=col)
            col += width
    return text, col


def _list_item_content_width(line: str, start_column: int = 0) -> int:
    """Return the CommonMark content column offset of a list item line."""
    match = LIST_MARKER_PREFIX_RE.match(line)
    if not match:
        return 0
    before_ws, marker, after_ws, rest = match.groups()
    before_cols = _indent_columns(before_ws, start_column=start_column)
    marker_end = start_column + before_cols + len(marker)
    after_cols = _indent_columns(after_ws, start_column=marker_end)
    if not rest or after_cols >= 5:
        return before_cols + len(marker) + 1
    return before_cols + len(marker) + after_cols


def _unwrap_paragraph_block(
    raw_lines: list[str],
    first_content_line: str,
    containers: list[tuple[str, int]],
    start_idx: int,
) -> tuple[list[str], list[int]]:
    """Unwrap one multi-line CommonMark paragraph or setext text block.

    Args:
        raw_lines: Original source lines for this paragraph.
        first_content_line: Container-stripped text of `raw_lines[0]`.
        containers: Enclosing container stack (`("bq", 0)` or `("list", w)`).
        start_idx: Zero-based index of `raw_lines[0]` in the document.

    Returns:
        `(unwrapped_lines, wrapped_line_numbers)` with 1-based line numbers.
    """
    result: list[str] = []
    wrapped: list[int] = []
    can_join = False
    alpha_indent: int | None = None

    for offset, raw_line in enumerate(raw_lines):
        content_line = (
            first_content_line
            if offset == 0
            else _strip_container_prefixes(raw_line, containers)[0]
        )
        if _is_non_merging_paragraph_line(content_line):
            result.append(raw_line)
            can_join = False
            alpha_indent = None
            continue

        if INDENTED_ALPHA_LIST_RE.match(raw_line):
            result.append(raw_line)
            alpha_indent = _indent_columns(raw_line)
            can_join = not _has_hard_line_break(raw_line)
            continue

        if alpha_indent is not None and _indent_columns(raw_line) <= alpha_indent:
            alpha_indent = None
            can_join = False

        if not can_join:
            result.append(raw_line)
            # Do not pull a continuation onto a bare marker (e.g. `1.` after a
            # hard break), which would turn the line into a new list item.
            can_join = not (
                _has_hard_line_break(raw_line)
                or BARE_LIST_MARKER_RE.match(content_line.strip())
            )
            continue

        result[-1] = _join_wrapped_lines(prev=result[-1], curr=content_line)
        wrapped.append(start_idx + offset + 1)
        if _has_hard_line_break(raw_line):
            can_join = False

    return result, wrapped


def _unwrap_markdown_lines(
    lines: list[str],
    allow_frontmatter: bool = True,
    parsed: tuple[int, list[Token]] | None = None,
) -> tuple[list[str], list[int]]:
    """Join soft-wrapped prose lines while preserving Markdown structure.

    Args:
        lines: Source Markdown lines without trailing newlines.
        allow_frontmatter: Whether to treat a leading `---` block as YAML
            frontmatter.
        parsed: Optional pre-parsed `(body_offset, tokens)` tuple for `lines`.

    Returns:
        A tuple of `(unwrapped_lines, wrapped_line_numbers)` where
        `wrapped_line_numbers` contains 1-based line numbers of continuation
        lines that were joined onto a preceding line.
    """
    total = len(lines)
    if parsed is None:
        offset, tokens = _parse_markdown_lines(
            lines=lines,
            allow_frontmatter=allow_frontmatter,
        )
    else:
        offset, tokens = parsed

    paragraphs: dict[int, tuple[int, str, list[tuple[str, int]]]] = {}
    containers: list[tuple[str, int]] = []
    for token_idx, token in enumerate(tokens):
        if token.type == "blockquote_open":
            containers.append(("bq", 0))
            continue
        if token.type == "blockquote_close":
            containers.pop()
            continue
        if token.type == "list_item_open" and token.map:
            start_line = token.map[0] + offset
            after_outer, outer_col = _strip_container_prefixes(
                line=lines[start_line],
                containers=containers,
                allow_marker=True,
            )
            containers.append(
                (
                    "list",
                    _list_item_content_width(after_outer, start_column=outer_col),
                )
            )
            continue
        if token.type == "list_item_close":
            containers.pop()
            continue
        if not token.map:
            continue

        start = token.map[0] + offset
        end = min(token.map[1] + offset, total)
        if token.type == "paragraph_open":
            para_end = end
        elif (
            token.type == "heading_open"
            and token.markup == "-"
            and end - start >= 3
            and HORIZONTAL_RULE_RE.match(lines[end - 1].strip())
        ):
            # A multi-line paragraph directly above `---` parses as a setext
            # heading; unwrap its text lines so check and --fix stay one-pass.
            para_end = end - 1
        else:
            continue

        if para_end - start < 2:
            continue
        inline = tokens[token_idx + 1]
        first_line = inline.content.split("\n", 1)[0]
        paragraphs[start] = (para_end, first_line, list(containers))

    result: list[str] = []
    wrapped_line_numbers: list[int] = []
    idx = 0
    while idx < total:
        para = paragraphs.get(idx)
        if para is not None:
            end, first_line, para_containers = para
            unwrapped, wrapped = _unwrap_paragraph_block(
                raw_lines=lines[idx:end],
                first_content_line=first_line,
                containers=para_containers,
                start_idx=idx,
            )
            result.extend(unwrapped)
            wrapped_line_numbers.extend(wrapped)
            idx = end
            continue
        result.append(lines[idx])
        idx += 1

    return result, wrapped_line_numbers


def _unwrap_notebook_cell_source(
    source: str | list[str],
) -> tuple[str | list[str], list[int]]:
    """Unwrap soft-wrapped prose lines inside a notebook Markdown cell.

    Args:
        source: The cell's `source` field (list of lines or a single string).

    Returns:
        A tuple of `(updated_source, wrapped_line_numbers)`.
    """
    if isinstance(source, list):
        if not all(isinstance(item, str) for item in source):
            return source, []
        text = "".join(source)
        as_list = True
    elif isinstance(source, str):
        text = source
        as_list = False
    else:
        return source, []

    if not text:
        return source, []

    had_trailing_nl = text.endswith("\n")
    lines = _split_lines_lf(text)
    unwrapped, wrapped = _unwrap_markdown_lines(lines=lines, allow_frontmatter=False)
    if not wrapped:
        return source, []

    if as_list:
        new_source: str | list[str] = [f"{line}\n" for line in unwrapped[:-1]]
        if unwrapped:
            suffix = "\n" if had_trailing_nl else ""
            new_source.append(f"{unwrapped[-1]}{suffix}")
        return new_source, wrapped

    new_text = "\n".join(unwrapped) + ("\n" if had_trailing_nl else "")
    return new_text, wrapped


def _parse_table_cells(line: str) -> list[str]:
    """Split a table row into raw cell strings (without outer pipes)."""
    return line[1:-1].split("|")


def _is_separator_row(cells: list[str]) -> bool:
    """Check if all cells are separator cells (e.g. `---`, `:---:`)."""
    return all(TABLE_SEPARATOR_CELL_RE.match(c.strip()) for c in cells)


def _compute_table_column_widths(
    parsed_rows: list[list[str]],
) -> list[int] | None:
    """Compute expected content widths per column. None if malformed."""
    if _is_separator_row(parsed_rows[0]):
        return None
    col_count = len(parsed_rows[0])
    for row in parsed_rows:
        if len(row) != col_count:
            return None

    content_widths: list[int] = []
    for col_idx in range(col_count):
        max_width = 0
        for row in parsed_rows:
            if _is_separator_row(row):
                continue
            content = row[col_idx].strip()
            if len(content) > max_width:
                max_width = len(content)
        content_widths.append(max_width)
    return content_widths


def _build_expected_cell(
    cell: str, col_idx: int, content_widths: list[int], is_sep: bool
) -> str:
    """Build the expected cell string for a given column."""
    expected_width = content_widths[col_idx]
    expected_cell_width = expected_width + 2

    if is_sep:
        stripped = cell.strip()
        has_left_colon = stripped.startswith(":")
        has_right_colon = stripped.endswith(":")
        dash_count = expected_cell_width - (int(has_left_colon) + int(has_right_colon))
        if has_left_colon and has_right_colon:
            return ":" + "-" * dash_count + ":"
        elif has_left_colon:
            return ":" + "-" * dash_count
        elif has_right_colon:
            return "-" * dash_count + ":"
        else:
            return "-" * expected_cell_width
    else:
        content = cell.strip()
        return " " + content.ljust(expected_width) + " "


def _check_table(table_lines: list[str], start_line_no: int) -> list[Violation]:
    """Validate a markdown table has properly aligned columns."""
    violations: list[Violation] = []
    parsed_rows = [_parse_table_cells(line) for line in table_lines]

    content_widths = _compute_table_column_widths(parsed_rows)
    if content_widths is None:
        return violations

    for row_idx, (row, line) in enumerate(zip(parsed_rows, table_lines)):
        line_no = start_line_no + row_idx
        is_sep = _is_separator_row(row)

        for col_idx, cell in enumerate(row):
            expected = _build_expected_cell(cell, col_idx, content_widths, is_sep)
            if cell != expected:
                msg = (
                    "Table column separator width must match column content width."
                    if is_sep
                    else (
                        "Table cells must have exactly one space"
                        " padding and be aligned to column width."
                    )
                )
                violations.append(Violation(line_no, msg))
                if not is_sep:
                    break

    return violations


def _fix_table(table_lines: list[str]) -> list[str]:
    """Return table lines with proper column alignment."""
    parsed_rows = [_parse_table_cells(line) for line in table_lines]

    content_widths = _compute_table_column_widths(parsed_rows)
    if content_widths is None:
        return table_lines

    fixed_lines: list[str] = []
    for row in parsed_rows:
        is_sep = _is_separator_row(row)
        cells = [
            _build_expected_cell(cell, col_idx, content_widths, is_sep)
            for col_idx, cell in enumerate(row)
        ]
        fixed_lines.append("|" + "|".join(cells) + "|")
    return fixed_lines


# ---------------------------------------------------------------------------
# Line-level checking and fixing (shared logic)
# ---------------------------------------------------------------------------


def _split_inline_code(line: str) -> list[tuple[bool, str]]:
    """Split a markdown line into `(is_code, text)` segments.

    Recognizes CommonMark inline code spans delimited by matching runs of
    backticks, leaving unmatched backtick runs as plain text.

    Args:
        line: The markdown line to split.

    Returns:
        Plain-text and inline-code segments whose concatenation equals `line`.
    """
    segments: list[tuple[bool, str]] = []
    plain_start = 0
    cursor = 0
    length = len(line)

    while cursor < length:
        if line[cursor] != "`":
            cursor += 1
            continue

        tick_end = cursor
        while tick_end < length and line[tick_end] == "`":
            tick_end += 1
        tick_count = tick_end - cursor

        search = tick_end
        closing_end: int | None = None
        while search < length:
            if line[search] != "`":
                search += 1
                continue
            run_end = search
            while run_end < length and line[run_end] == "`":
                run_end += 1
            if run_end - search == tick_count:
                closing_end = run_end
                break
            search = run_end

        if closing_end is None:
            cursor = tick_end
            continue

        if cursor > plain_start:
            segments.append((False, line[plain_start:cursor]))
        segments.append((True, line[cursor:closing_end]))
        cursor = closing_end
        plain_start = closing_end

    if plain_start < length:
        segments.append((False, line[plain_start:]))

    return segments


def _mask_inline_code(line: str) -> tuple[str, list[tuple[int, int, str]]]:
    """Replace inline code spans with equal-length backtick placeholders.

    Args:
        line: Source Markdown line.

    Returns:
        `(masked_line, spans)` where `masked_line` has the same length as
        `line` and `spans` lists `(start, end, original_span)` offsets.
    """
    parts: list[str] = []
    spans: list[tuple[int, int, str]] = []
    offset = 0
    for is_code, segment in _split_inline_code(line):
        end = offset + len(segment)
        if is_code:
            spans.append((offset, end, segment))
            parts.append("`" + ("\x00" * (len(segment) - 2)) + "`")
        else:
            parts.append(segment)
        offset = end
    return "".join(parts), spans


def _check_line(line: str, line_no: int) -> list[Violation]:
    """Check a single non-heading, non-table line for violations."""
    violations: list[Violation] = []

    if MANUAL_TOC_RE.match(line):
        violations.append(
            Violation(
                line_no, "Manual table of contents is not allowed.", fixable=False
            )
        )

    bullet_match = STAR_OR_PLUS_BULLET_RE.match(line)
    if bullet_match:
        violations.append(
            Violation(line_no, "Use `-` for bullet points, not `*` or `+`.")
        )

    if NOTE_LINE_RE.match(line):
        violations.append(
            Violation(line_no, "Use `>` blockquotes for notes.", fixable=False)
        )

    masked, _ = _mask_inline_code(line)
    if BOLD_UNDERSCORE_RE.search(masked):
        violations.append(Violation(line_no, "Use `**` for bold text, not `__`."))
        masked = BOLD_UNDERSCORE_RE.sub(r"**\1**", masked)

    if ITALIC_UNDERSCORE_RE.search(masked):
        violations.append(Violation(line_no, "Use `*` for italic text, not `_`."))

    return violations


def _fix_line(line: str) -> str:
    """Apply inline fixes to a single line (bullets, bold, italic)."""
    bullet_match = STAR_OR_PLUS_BULLET_RE.match(line)
    if bullet_match:
        line = line[: bullet_match.start(1)] + "-" + line[bullet_match.end(1) :]

    masked, spans = _mask_inline_code(line)
    if BOLD_UNDERSCORE_RE.search(masked):
        masked = BOLD_UNDERSCORE_RE.sub(r"**\1**", masked)
    if ITALIC_UNDERSCORE_RE.search(masked):
        masked = ITALIC_UNDERSCORE_RE.sub(r"*\1*", masked)

    if not spans:
        return masked

    rebuilt: list[str] = []
    cursor = 0
    for start, end, raw_span in spans:
        rebuilt.append(masked[cursor:start])
        rebuilt.append(raw_span)
        cursor = end
    rebuilt.append(masked[cursor:])
    return "".join(rebuilt)


def _check_heading(
    line: str, line_no: int, lines: list[str], idx: int
) -> list[Violation]:
    """Check heading-specific rules. Returns violations."""
    violations: list[Violation] = []
    heading_match = HEADING_RE.match(line)
    if not heading_match:
        return violations

    hashes, heading_text = heading_match.groups()
    level = len(hashes)

    if not _is_capitalized_heading(heading_text):
        violations.append(Violation(line_no, "Heading titles should be title cased."))

    blank_before = _count_blank_lines_before(lines=lines, index=idx)
    required_before = _required_blank_lines_before_heading(level=level)
    if required_before is not None and idx > 0 and blank_before != required_before:
        violations.append(
            Violation(line_no, "Use exactly one empty line before `##+` headings.")
        )

    if level == 2:
        prev_non_empty_idx = _find_previous_non_empty_index(lines=lines, index=idx)
        if prev_non_empty_idx is None or lines[prev_non_empty_idx].strip() != "---":
            violations.append(
                Violation(
                    line_no, "Use one line separator (`---`) before `##` headings."
                )
            )

    if (
        level >= 2
        and idx + 1 < len(lines)
        and lines[idx + 1].strip() == ""
        and not _is_allowed_blank_after_heading(lines=lines, index=idx)
    ):
        violations.append(
            Violation(line_no, "Do not use empty lines after `##+` headings.")
        )

    return violations


def _fix_heading_text(line: str) -> str:
    """Capitalize heading if needed."""
    heading_match = HEADING_RE.match(line)
    if not heading_match:
        return line

    hashes, heading_text = heading_match.groups()
    title_cased = _to_title_case(heading_text)
    if title_cased != heading_text:
        return f"{hashes} {title_cased}"
    return line


def _skip_json_ws(text: str, pos: int) -> int:
    """Advance `pos` past JSON whitespace characters."""
    length = len(text)
    while pos < length and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _line_number_at(text: str, pos: int) -> int:
    """Return the 1-based line number for character offset `pos` in `text`."""
    return text.count("\n", 0, pos) + 1


def _build_source_line_map(source_elements: list[tuple[int, str]]) -> list[int]:
    """Map each logical line in a cell's source to its 1-based JSON line."""
    line_map: list[int] = []
    at_line_start = True
    for elem_line, elem in source_elements:
        if not elem:
            continue
        normalized = elem.replace("\r\n", "\n")
        parts = normalized.split("\n")
        if at_line_start:
            line_map.append(elem_line)
        for part_idx in range(1, len(parts)):
            if parts[part_idx] != "" or part_idx < len(parts) - 1:
                line_map.append(elem_line)
        at_line_start = normalized.endswith("\n")
    return line_map


def _parse_notebook_cell_source_lines(
    raw_text: str,
    pos: int,
    decoder: json.JSONDecoder,
) -> tuple[list[int], int]:
    """Parse one cell object and return `(source_line_map, next_pos)`."""
    length = len(raw_text)
    if pos >= length or raw_text[pos] != "{":
        _, pos = decoder.raw_decode(raw_text, pos)
        return [], pos

    pos = _skip_json_ws(raw_text, pos + 1)
    source_elements: list[tuple[int, str]] = []
    while pos < length and raw_text[pos] != "}":
        key, pos = decoder.raw_decode(raw_text, pos)
        pos = _skip_json_ws(raw_text, pos)
        if pos >= length or raw_text[pos] != ":":
            break
        pos = _skip_json_ws(raw_text, pos + 1)
        if key == "source" and pos < length and raw_text[pos] == "[":
            pos = _skip_json_ws(raw_text, pos + 1)
            while pos < length and raw_text[pos] != "]":
                elem_line = _line_number_at(raw_text, pos)
                elem, pos = decoder.raw_decode(raw_text, pos)
                if isinstance(elem, str):
                    source_elements.append((elem_line, elem))
                pos = _skip_json_ws(raw_text, pos)
                if pos < length and raw_text[pos] == ",":
                    pos = _skip_json_ws(raw_text, pos + 1)
            if pos < length and raw_text[pos] == "]":
                pos += 1
        elif key == "source" and pos < length and raw_text[pos] == '"':
            elem_line = _line_number_at(raw_text, pos)
            elem, pos = decoder.raw_decode(raw_text, pos)
            if isinstance(elem, str):
                source_elements.append((elem_line, elem))
        else:
            _, pos = decoder.raw_decode(raw_text, pos)

        pos = _skip_json_ws(raw_text, pos)
        if pos < length and raw_text[pos] == ",":
            pos = _skip_json_ws(raw_text, pos + 1)

    if pos < length and raw_text[pos] == "}":
        pos += 1
    return _build_source_line_map(source_elements), pos


def _map_notebook_source_lines(raw_text: str) -> dict[int, list[int]]:
    """Map each cell index to 1-based JSON line numbers per source line."""
    decoder = json.JSONDecoder()
    length = len(raw_text)
    pos = _skip_json_ws(raw_text, 0)
    if pos >= length or raw_text[pos] != "{":
        return {}

    pos = _skip_json_ws(raw_text, pos + 1)
    cell_line_maps: dict[int, list[int]] = {}
    try:
        while pos < length and raw_text[pos] != "}":
            key, pos = decoder.raw_decode(raw_text, pos)
            pos = _skip_json_ws(raw_text, pos)
            if pos >= length or raw_text[pos] != ":":
                break
            pos = _skip_json_ws(raw_text, pos + 1)
            if key == "cells" and pos < length and raw_text[pos] == "[":
                pos = _skip_json_ws(raw_text, pos + 1)
                cell_idx = 0
                while pos < length and raw_text[pos] != "]":
                    line_map, pos = _parse_notebook_cell_source_lines(
                        raw_text=raw_text,
                        pos=pos,
                        decoder=decoder,
                    )
                    cell_line_maps[cell_idx] = line_map
                    cell_idx += 1
                    pos = _skip_json_ws(raw_text, pos)
                    if pos < length and raw_text[pos] == ",":
                        pos = _skip_json_ws(raw_text, pos + 1)
                if pos < length and raw_text[pos] == "]":
                    pos += 1
            else:
                _, pos = decoder.raw_decode(raw_text, pos)

            pos = _skip_json_ws(raw_text, pos)
            if pos < length and raw_text[pos] == ",":
                pos = _skip_json_ws(raw_text, pos + 1)
    except json.JSONDecodeError:
        return {}
    return cell_line_maps


def _check_notebook_file(path: Path) -> list[tuple[int, str]]:
    """Return wrapped-line violations in Markdown cells of a notebook."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        notebook = json.loads(raw_text)
    except (UnicodeDecodeError, OSError, json.JSONDecodeError):
        return []

    if not isinstance(notebook, dict):
        return []
    cells = notebook.get("cells", [])
    if not isinstance(cells, list):
        return []

    cell_line_maps = _map_notebook_source_lines(raw_text)
    violations: list[tuple[int, str]] = []
    for cell_idx, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") != "markdown":
            continue
        _, wrapped = _unwrap_notebook_cell_source(cell.get("source", []))
        line_map = cell_line_maps.get(cell_idx, [])
        for cell_line_no in wrapped:
            if 1 <= cell_line_no <= len(line_map):
                file_line_no = line_map[cell_line_no - 1]
            elif line_map:
                file_line_no = line_map[-1]
            else:
                file_line_no = 1
            violations.append(
                (
                    file_line_no,
                    (
                        f"markdown cell {cell_idx + 1}, line {cell_line_no}:"
                        f" {WRAPPED_LINE_MESSAGE}"
                    ),
                )
            )
    return violations


def _fix_notebook_file(path: Path) -> bool:
    """Unwrap prose lines in Markdown cells of a notebook.

    Args:
        path: Path to the `.ipynb` file.

    Returns:
        True if the notebook file was modified.
    """
    try:
        original_content = path.read_text(encoding="utf-8")
        notebook = json.loads(original_content)
    except (UnicodeDecodeError, OSError, json.JSONDecodeError):
        return False

    if not isinstance(notebook, dict):
        return False
    cells = notebook.get("cells", [])
    if not isinstance(cells, list):
        return False

    modified = False
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", [])
        updated_source, wrapped = _unwrap_notebook_cell_source(source)
        if wrapped:
            cell["source"] = updated_source
            modified = True

    if not modified:
        return False

    # Match pre-commit's `pretty-format-json --autofix --no-sort-keys` output.
    fixed_content = json.dumps(notebook, indent=2, ensure_ascii=True) + "\n"
    if fixed_content != original_content:
        path.write_text(fixed_content, encoding="utf-8")
        return True
    return False


def check_file(path: Path) -> list[tuple[int, str]]:
    """Return markdown guideline violations as `(line_no, message)` tuples."""
    if _is_notebook_file(path):
        return _check_notebook_file(path)

    try:
        lines = _split_lines_lf(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, OSError):
        return []

    violations: list[Violation] = []
    parsed = _parse_markdown_lines(lines=lines, allow_frontmatter=True)
    _, wrapped_lines = _unwrap_markdown_lines(
        lines=lines,
        allow_frontmatter=True,
        parsed=parsed,
    )
    for wrapped_line_no in wrapped_lines:
        violations.append(Violation(wrapped_line_no, WRAPPED_LINE_MESSAGE))

    kinds = _classify_markdown_lines(
        lines=lines,
        allow_frontmatter=True,
        parsed=parsed,
    )
    table_buffer: list[str] = []
    table_start_line: int = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        line_no = idx + 1
        kind = kinds[idx]

        if kind in SKIP_INLINE_KINDS or kind == "blank":
            if table_buffer:
                violations.extend(_check_table(table_buffer, table_start_line))
                table_buffer = []
            continue

        if kind == "list_block":
            if table_buffer:
                violations.extend(_check_table(table_buffer, table_start_line))
                table_buffer = []
            if STAR_OR_PLUS_BULLET_RE.match(line):
                violations.append(
                    Violation(line_no, "Use `-` for bullet points, not `*` or `+`.")
                )
            continue

        if kind == "table":
            if TABLE_ROW_RE.match(stripped):
                if not table_buffer:
                    table_start_line = line_no
                table_buffer.append(stripped)
            elif table_buffer:
                violations.extend(_check_table(table_buffer, table_start_line))
                table_buffer = []
            continue

        if table_buffer:
            violations.extend(_check_table(table_buffer, table_start_line))
            table_buffer = []

        violations.extend(_check_line(line, line_no))

        if HORIZONTAL_RULE_RE.match(stripped):
            violations.extend(_check_horizontal_rule(lines, idx, line_no))

        heading_match = HEADING_RE.match(line)
        if heading_match:
            violations.extend(_check_heading(line, line_no, lines, idx))

    if table_buffer:
        violations.extend(_check_table(table_buffer, table_start_line))

    violations.sort(key=lambda violation: violation.line_no)
    return [(v.line_no, v.message) for v in violations]


def fix_file(path: Path) -> bool:
    """Auto-fix markdown guideline issues. Return True if file was modified."""
    if _is_notebook_file(path):
        return _fix_notebook_file(path)

    try:
        original_content = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return False

    lines, _ = _unwrap_markdown_lines(
        lines=_split_lines_lf(original_content),
        allow_frontmatter=True,
    )
    kinds = _classify_markdown_lines(lines=lines, allow_frontmatter=True)

    result: list[str] = []
    table_rows: list[tuple[str, str]] = []

    def _flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            fixed_rows = _fix_table([row for _, row in table_rows])
            result.extend(
                f"{indent}{row}" for (indent, _), row in zip(table_rows, fixed_rows)
            )
            table_rows = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        kind = kinds[i]

        if kind in SKIP_INLINE_KINDS or kind == "blank":
            _flush_table()
            result.append(line)
            i += 1
            continue

        if kind == "list_block":
            _flush_table()
            bullet_match = STAR_OR_PLUS_BULLET_RE.match(line)
            if bullet_match:
                line = line[: bullet_match.start(1)] + "-" + line[bullet_match.end(1) :]
            result.append(line)
            i += 1
            continue

        if kind == "table":
            if TABLE_ROW_RE.match(stripped):
                indent = line[: len(line) - len(line.lstrip())]
                table_rows.append((indent, stripped))
            else:
                _flush_table()
                result.append(line)
            i += 1
            continue

        _flush_table()
        line = _fix_line(line)

        if HORIZONTAL_RULE_RE.match(line.strip()):
            _normalize_blank_lines_before(result, required=1)
            result.append(line.strip())
            i += 1
            continue

        heading_match = HEADING_RE.match(line)
        if heading_match:
            hashes = heading_match.group(1)
            level = len(hashes)

            line = _fix_heading_text(line)

            blank_before = 0
            ri = len(result) - 1
            while ri >= 0 and result[ri].strip() == "":
                blank_before += 1
                ri -= 1

            required_before = _required_blank_lines_before_heading(level=level)
            if required_before is not None and len(result) > 0:
                while blank_before > required_before:
                    result.pop()
                    blank_before -= 1
                while blank_before < required_before:
                    result.append("")
                    blank_before += 1

            if level == 2:
                prev_idx = len(result) - 1
                while prev_idx >= 0 and result[prev_idx].strip() == "":
                    prev_idx -= 1
                if prev_idx < 0 or result[prev_idx].strip() != "---":
                    insert_at = prev_idx + 1
                    result.insert(insert_at, "---")
                    if prev_idx >= 0:
                        result.insert(insert_at, "")
                    elif len(result) == 1:
                        result.append("")

            result.append(line)

            if (
                level >= 2
                and i + 1 < len(lines)
                and lines[i + 1].strip() == ""
                and not _is_allowed_blank_after_heading(lines=lines, index=i)
            ):
                i += 1
                while i < len(lines) and lines[i].strip() == "":
                    i += 1
                continue

            i += 1
            continue

        result.append(line)
        i += 1

    _flush_table()

    fixed_content = "\n".join(result) + "\n"

    if fixed_content != original_content:
        path.write_text(fixed_content, encoding="utf-8")
        return True
    return False


def main(argv: list[str]) -> int:
    """CLI entry point."""
    auto_fix = "--fix" in argv
    files = [f for f in argv[1:] if not f.startswith("--")]

    if auto_fix:
        fixed_any = False
        for filename in files:
            path = Path(filename)
            if not (_is_md_file(path) or _is_notebook_file(path)):
                continue
            if fix_file(path=path):
                fixed_any = True
                print(f"{path}: fixed")
        if fixed_any:
            return 1
        return 0

    had_violations = False

    for filename in files:
        path = Path(filename)
        if not (_is_md_file(path) or _is_notebook_file(path)):
            continue

        violations = check_file(path=path)
        for line_no, message in violations:
            had_violations = True
            print(f"{path}:{line_no}: {message}")

    return 1 if had_violations else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
