"""Render the canonical `local/agents/` sources into per-agent-tool files.

Every coding agent looks for its customization in a different place and with
slightly different front matter, so this repo keeps one source of truth in
`local/agents/` and generates the tool-specific copies from it. The generated
files are gitignored — run `python local/precommit/generate_agent_files.py`
after cloning and whenever `local/agents/` changes (the `agent-files`
pre-commit hook does it automatically).

Sources:
- `local/agents/instructions.md` — repo-wide instructions.
- `local/agents/commands/<name>.md` — slash commands.
- `local/agents/skills/<name>/SKILL.md` — skills, copied with their whole
  directory.
- `local/agents/roles/<name>.md` — role-based agents with name and description.
- `local/agents/permissions.yaml` — the commands agents may run unattended.

Conventions the sources must follow:
- Instructions, commands, and skills use flat `key: value` front matter;
  values are passed through verbatim so inline YAML lists still work.
- Roles require YAML `name` and `description` fields followed by a prompt.
- Links to files outside the source's own directory are written relative to
  the repo root; this script rewrites them for each output location.
- `$ARGUMENTS` marks where the user's invocation text belongs in a command.
"""

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from agent_permissions import load_permissions

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = REPO_ROOT / "local" / "agents"
INSTRUCTIONS_SOURCE = SOURCE_DIR / "instructions.md"
COMMANDS_SOURCE = SOURCE_DIR / "commands"
SKILLS_SOURCE = SOURCE_DIR / "skills"
ROLES_SOURCE = SOURCE_DIR / "roles"

BANNER = (
    "<!-- Generated from {source} by "
    "local/precommit/generate_agent_files.py. Do not edit. -->"
)
ROLE_BANNER_PREFIX = "<!-- Generated from local/agents/roles/"
ARGUMENTS_PLACEHOLDER = "$ARGUMENTS"
LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)([^)]*)\)")
FRONTMATTER_LINE_RE = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")


@dataclass(frozen=True)
class CommandTarget:
    """Where and how one tool expects slash commands to be written.

    Attributes:
        directory: Output directory, relative to the repo root.
        suffix: File suffix the tool requires, including the extension.
        keys: Source front-matter keys to carry over, in output order.
        renames: Source key to output key mapping applied after filtering.
        extra: Front-matter entries the tool needs that no source provides.
        uses_input_variable: Whether `$ARGUMENTS` becomes a VS Code
            `${input:...}` variable instead of staying literal.
    """

    directory: str
    suffix: str
    keys: tuple[str, ...]
    renames: dict[str, str] = field(default_factory=dict)
    extra: tuple[tuple[str, str], ...] = ()
    uses_input_variable: bool = False


INSTRUCTION_TARGETS = (
    "AGENTS.md",
    "CLAUDE.md",
    ".github/copilot-instructions.md",
)

SKILL_TARGETS = (
    ".claude/skills",
    ".github/skills",
)

ROLE_TARGETS = (
    (".claude/agents", ".md"),
    (".github/agents", ".agent.md"),
    (".cursor/agents", ".md"),
)

PERMISSIONS_TARGET = ".claude/settings.json"

COMMAND_TARGETS = (
    CommandTarget(
        directory=".claude/commands",
        suffix=".md",
        keys=("description", "argument-hint", "allowed-tools", "model"),
    ),
    CommandTarget(
        directory=".github/prompts",
        suffix=".prompt.md",
        keys=("description", "allowed-tools", "model"),
        renames={"allowed-tools": "tools"},
        extra=(("mode", "agent"),),
        uses_input_variable=True,
    ),
    CommandTarget(
        directory=".cursor/commands",
        suffix=".md",
        keys=("description",),
    ),
)

GENERATED_PATHS = (
    INSTRUCTION_TARGETS
    + SKILL_TARGETS
    + tuple(target.directory for target in COMMAND_TARGETS)
)


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split a markdown document into its front matter and body.

    Args:
        text: Full contents of a source markdown file.

    Returns:
        The front-matter keys mapped to their raw string values, and the
        remaining body. An empty mapping is returned when there is no front
        matter.
    """
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    frontmatter: dict[str, str] = {}
    for line in text[4:end].splitlines():
        match = FRONTMATTER_LINE_RE.match(line)
        if match:
            frontmatter[match.group(1)] = match.group(2).strip()
    return frontmatter, text[end + len("\n---\n") :]


def _render_frontmatter(entries: list[tuple[str, str]]) -> str:
    """Render front-matter entries back into a YAML block.

    Args:
        entries: Ordered key/value pairs to emit.

    Returns:
        The `---`-delimited block, or an empty string when there are no
        entries.
    """
    if not entries:
        return ""
    lines = [f"{key}: {value}" for key, value in entries]
    return "---\n" + "\n".join(lines) + "\n---\n"


def _relative_posix_path(target: Path, start: Path) -> str:
    """Return the relative POSIX path from `start` to `target`.

    Args:
        target: Destination path.
        start: Base directory path.

    Returns:
        Relative POSIX path using `..` segments where needed.
    """
    target_parts = target.resolve().parts
    start_parts = start.resolve().parts
    common = 0
    for left, right in zip(target_parts, start_parts):
        if left != right:
            break
        common += 1
    up = ("..",) * (len(start_parts) - common)
    parts = up + target_parts[common:]
    return "/".join(parts) if parts else "."


def _rewrite_links(text: str, source: Path, output: Path) -> str:
    """Repoint repo-root-relative markdown links at the output location.

    Links that already resolve next to the source file are left alone so that
    a skill can reference its own `references/` files.

    Args:
        text: Markdown body to rewrite.
        source: Path of the source file the body came from.
        output: Path the body is being written to.

    Returns:
        The body with cross-directory links made relative to `output`.
    """

    def replace(match: re.Match[str]) -> str:
        bang, label, target, title = match.groups()
        if "://" in target or target.startswith(("#", "/", "mailto:")):
            return match.group(0)
        path, _, anchor = target.partition("#")
        if not path:
            return match.group(0)
        if (source.parent / path).exists():
            return match.group(0)
        if not (REPO_ROOT / path).exists():
            return match.group(0)
        relative = _relative_posix_path(target=REPO_ROOT / path, start=output.parent)
        suffix = f"#{anchor}" if anchor else ""
        return f"{bang}[{label}]({relative}{suffix}{title})"

    return LINK_RE.sub(replace, text)


def _arguments_token(target: CommandTarget, hint: str) -> str:
    """Build the text that replaces `$ARGUMENTS` for one command target.

    Args:
        target: The tool the command is being rendered for.
        hint: The source `argument-hint` value, possibly empty.

    Returns:
        The literal `$ARGUMENTS` for tools that understand it, or an
        equivalent VS Code input variable.
    """
    if not target.uses_input_variable:
        return ARGUMENTS_PLACEHOLDER
    if hint:
        return "${input:arguments:" + hint + "}"
    return "${input:arguments}"


def _write(output: Path, content: str) -> None:
    """Write `content` to `output`, creating parent directories as needed.

    Args:
        output: File to write.
        content: Full file contents.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")


def _compose(frontmatter: str, banner: str, body: str) -> str:
    """Join front matter, the generated-file banner, and the body.

    Args:
        frontmatter: Rendered front-matter block, possibly empty.
        banner: The do-not-edit comment.
        body: Markdown body.

    Returns:
        The complete file contents, ending in exactly one newline.
    """
    return f"{frontmatter}{banner}\n\n{body.lstrip()}".rstrip() + "\n"


def _generate_instructions() -> list[Path]:
    """Render `local/agents/instructions.md` for every instruction target.

    Returns:
        The paths that were written.
    """
    text = INSTRUCTIONS_SOURCE.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(text)
    written = []
    for relative in INSTRUCTION_TARGETS:
        output = REPO_ROOT / relative
        banner = BANNER.format(source="local/agents/instructions.md")
        rendered = _rewrite_links(body, INSTRUCTIONS_SOURCE, output)
        entries = list(frontmatter.items())
        _write(output, _compose(_render_frontmatter(entries), banner, rendered))
        written.append(output)
    return written


def _generate_commands() -> list[Path]:
    """Render every `local/agents/commands/*.md` for every command target.

    Returns:
        The paths that were written.
    """
    written = []
    for source in sorted(COMMANDS_SOURCE.glob("*.md")):
        frontmatter, body = _split_frontmatter(source.read_text(encoding="utf-8"))
        hint = frontmatter.get("argument-hint", "")
        for target in COMMAND_TARGETS:
            output = REPO_ROOT / target.directory / f"{source.stem}{target.suffix}"
            entries = [
                (target.renames.get(key, key), frontmatter[key])
                for key in target.keys
                if key in frontmatter
            ]
            entries.extend(target.extra)
            rendered = _rewrite_links(body, source, output)
            rendered = rendered.replace(
                ARGUMENTS_PLACEHOLDER, _arguments_token(target, hint)
            )
            banner = BANNER.format(source=f"local/agents/commands/{source.name}")
            _write(output, _compose(_render_frontmatter(entries), banner, rendered))
            written.append(output)
    return written


def _generate_skills() -> list[Path]:
    """Copy every `local/agents/skills/<name>/` tree to every skill target.

    Markdown files get link rewriting and a banner; anything else is copied
    byte for byte.

    Returns:
        The paths that were written.
    """
    written = []
    for skill in sorted(p for p in SKILLS_SOURCE.iterdir() if p.is_dir()):
        for directory in SKILL_TARGETS:
            destination = REPO_ROOT / directory / skill.name
            for source in sorted(skill.rglob("*")):
                if source.is_dir():
                    continue
                output = destination / source.relative_to(skill)
                if source.suffix != ".md":
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, output)
                    written.append(output)
                    continue
                frontmatter, body = _split_frontmatter(
                    source.read_text(encoding="utf-8")
                )
                relative = source.relative_to(REPO_ROOT).as_posix()
                banner = BANNER.format(source=relative)
                rendered = _rewrite_links(body, source, output)
                entries = list(frontmatter.items())
                _write(
                    output,
                    _compose(_render_frontmatter(entries), banner, rendered),
                )
                written.append(output)
    return written


def _read_settings(path: Path) -> dict:
    """Read an existing JSON settings file as a dictionary."""
    if not path.exists():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Invalid settings file: {path}")
    return document


def _is_generated_role(path: Path) -> bool:
    """Return True when `path` contains a managed role file banner."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        _, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        return False
    return body.lstrip().startswith(ROLE_BANNER_PREFIX)


def _plan_roles() -> dict[Path, str]:
    """Validate role sources and collisions before changing generated files."""
    planned = {}
    if ROLES_SOURCE.is_symlink() or (
        ROLES_SOURCE.exists() and not ROLES_SOURCE.is_dir()
    ):
        raise ValueError(f"Role source must be a regular directory: {ROLES_SOURCE}")
    for directory, _ in ROLE_TARGETS:
        target = REPO_ROOT / directory
        if target.exists() and not target.is_dir():
            raise ValueError(f"Role output must be a directory: {target}")
        for path in (target, *target.parents):
            if path == REPO_ROOT:
                break
            if path.is_symlink():
                raise ValueError(f"Refusing a symlink role directory: {path}")
    for source in sorted(ROLES_SOURCE.glob("*.md")):
        text = source.read_text(encoding="utf-8")
        end = text.find("\n---\n", 4)
        if not text.startswith("---\n") or end == -1:
            raise ValueError(f"Missing role front matter: {source}")
        metadata = yaml.safe_load(text[4:end])
        if not isinstance(metadata, dict) or set(metadata) != {"name", "description"}:
            raise ValueError(f"Roles require only name and description: {source}")
        name, description = metadata["name"], metadata["description"]
        if (
            name != source.stem
            or len(source.stem) > 64
            or not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", source.stem)
        ):
            raise ValueError(f"Role name must match its lowercase filename: {source}")
        body = text[end + len("\n---\n") :]
        if (
            not isinstance(description, str)
            or not description.strip()
            or not body.strip()
        ):
            raise ValueError(f"Role description and body must not be empty: {source}")
        frontmatter = _render_frontmatter(
            [
                ("name", name),
                ("description", json.dumps(description, ensure_ascii=False)),
            ]
        )
        banner = BANNER.format(source=source.relative_to(REPO_ROOT).as_posix())
        for directory, suffix in ROLE_TARGETS:
            output = REPO_ROOT / directory / f"{name}{suffix}"
            if output.is_symlink() or (
                output.exists() and not _is_generated_role(output)
            ):
                raise ValueError(f"Refusing to overwrite an unmanaged role: {output}")
            planned[output] = _compose(
                frontmatter, banner, _rewrite_links(body, source, output)
            )
    return planned


def _generate_roles(planned: dict[Path, str]) -> list[Path]:
    """Replace managed role files while preserving unrelated local agents."""
    for directory, suffix in ROLE_TARGETS:
        for path in (REPO_ROOT / directory).glob(f"*{suffix}"):
            if path not in planned and _is_generated_role(path):
                path.unlink()
    for output, content in planned.items():
        _write(output, content)
    return list(planned)


def _generate_permissions() -> list[Path]:
    """Render `local/agents/permissions.yaml` into `.claude/settings.json`.

    Each entry is spelled as a matcher over the tool it applies to, and a
    trailing `*` matches any trailing arguments for that command prefix.

    Returns:
        The paths that were written.
    """
    permissions = load_permissions()
    allow = [f"Bash({prefix}*)" for prefix in permissions["shell"]]
    allow += [f"Read({path})" for path in permissions["read"]]
    output = REPO_ROOT / PERMISSIONS_TARGET
    document = _read_settings(output)
    document.setdefault("permissions", {})["allow"] = allow
    _write(output, json.dumps(document, indent=2) + "\n")
    return [output]


def _clean() -> None:
    """Delete previously generated files so renames don't leave strays."""
    for relative in GENERATED_PATHS:
        path = REPO_ROOT / relative
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def main() -> int:
    """Regenerate agent files from `local/agents/`.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only report the number of generated files.",
    )
    args = parser.parse_args()

    if not SOURCE_DIR.is_dir():
        print(f"Missing source directory: {SOURCE_DIR}", file=sys.stderr)
        return 1

    _read_settings(REPO_ROOT / PERMISSIONS_TARGET)
    try:
        roles = _plan_roles()
    except (ValueError, OSError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    _clean()
    written = _generate_instructions()
    written += _generate_commands()
    written += _generate_skills()
    written += _generate_roles(roles)
    written += _generate_permissions()

    if args.quiet:
        print(f"Generated {len(written)} agent files.")
        return 0
    for path in written:
        print(path.relative_to(REPO_ROOT).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
