"""Shared deterministic LaTeX scanning, masking, and symbol extraction helpers."""

from __future__ import annotations

import posixpath
import re

VERBATIM_ENVS: frozenset[str] = frozenset(
    {
        "verbatim",
        "verbatim*",
        "Verbatim",
        "BVerbatim",
        "lstlisting",
        "minted",
        "filecontents",
        "filecontents*",
        "comment",
    }
)

_VERBATIM_END_RE: dict[str, re.Pattern[str]] = {
    env: re.compile(rf"\\end\{{{re.escape(env)}\}}") for env in VERBATIM_ENVS
}
_ENV_AT_RE = re.compile(r"\\(begin|end)\{([^{}\s]+)\}")
_VERB_INLINE_RE = re.compile(r"\\verb\*?(.)(?:(?!\1).)*\1")
_CITE_KEYS_RE = re.compile(r"\\(?:[a-zA-Z]*cite[a-zA-Z]*)\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_LABEL_DEF_RE = re.compile(r"\\label\{([^}]+)\}")
_REF_USE_RE = re.compile(r"\\(?:eq|auto|c|C|page|name)?ref\*?\{([^}]+)\}")


def normalize_newlines(text: str) -> str:
    """Normalize CRLF/CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_path(path: str | None) -> str:
    """Normalize a LaTeX workspace file path to a clean relative POSIX path."""
    clean = (path or "").strip().replace("\\", "/").lstrip("/")
    while clean.startswith("./"):
        clean = clean[2:]
    return posixpath.normpath(clean) if clean else ""


def is_tex_or_sty_path(path: str, *, is_root: bool = False) -> bool:
    """Return True if `path` is a `.tex`/`.sty` (or extensionless) source file and not `.bib`."""
    lower = path.lower()
    if lower.endswith(".bib"):
        return False
    filename = path.rsplit("/", 1)[-1]
    return is_root or lower.endswith((".tex", ".sty")) or "." not in filename


def strip_latex_comments(text: str) -> str:
    """Strip unescaped `%` LaTeX comments line by line using backslash parity."""
    if not text:
        return ""
    norm = normalize_newlines(text)
    cleaned_lines: list[str] = []
    for line in norm.split("\n"):
        out_chars: list[str] = []
        backslashes = 0
        for ch in line:
            if ch == "%":
                if backslashes % 2 == 0:
                    break
                out_chars.append(ch)
                backslashes = 0
            elif ch == "\\":
                out_chars.append(ch)
                backslashes += 1
            else:
                out_chars.append(ch)
                backslashes = 0
        cleaned_lines.append("".join(out_chars))
    return "\n".join(cleaned_lines)


def _mask_single_line(
    raw_line: str,
    env_stack: list[str],
    *,
    skipped_envs: frozenset[str],
    strip_inline_verb: bool,
) -> str:
    """Mask verbatim/skipped interiors and unescaped `%` comments along one source line."""
    pos = 0
    length = len(raw_line)
    out: list[str] = []

    while pos < length:
        active_verb = (
            env_stack[-1] if (env_stack and env_stack[-1] in VERBATIM_ENVS) else None
        )
        if active_verb is not None:
            end_m = _VERBATIM_END_RE[active_verb].search(raw_line, pos)
            if end_m is None:
                if active_verb not in skipped_envs:
                    out.append(raw_line[pos:])
                break
            if active_verb not in skipped_envs:
                out.append(raw_line[pos : end_m.end()])
            else:
                out.append(end_m.group(0))
            env_stack.pop()
            pos = end_m.end()
            continue

        # Normal LaTeX mode: scan left-to-right for unescaped `%`, `\verb`, or `\begin`/`\end`
        idx = pos
        backslashes = 0
        switched_to_verbatim = False

        while idx < length:
            ch = raw_line[idx]
            if ch == "%" and backslashes % 2 == 0:
                if not any(e in skipped_envs for e in env_stack):
                    out.append(raw_line[pos:idx])
                return "".join(out)

            if ch == "\\" and backslashes % 2 == 0:
                verb_m = _VERB_INLINE_RE.match(raw_line, idx)
                if verb_m is not None:
                    inside_skipped = any(e in skipped_envs for e in env_stack)
                    if not inside_skipped:
                        out.append(raw_line[pos:idx])
                        if not strip_inline_verb:
                            out.append(verb_m.group(0))
                    pos = idx = verb_m.end()
                    backslashes = 0
                    continue

                env_m = _ENV_AT_RE.match(raw_line, idx)
                if env_m is not None:
                    was_skipped = any(e in skipped_envs for e in env_stack)
                    if not was_skipped:
                        out.append(raw_line[pos:idx])

                    kind, env_name = env_m.group(1), env_m.group(2)
                    if kind == "begin":
                        env_stack.append(env_name)
                        if not was_skipped:
                            out.append(env_m.group(0))
                        pos = idx = env_m.end()
                        backslashes = 0
                        if env_name in VERBATIM_ENVS:
                            switched_to_verbatim = True
                            break
                        continue

                    if env_name in env_stack:
                        rev_idx = len(env_stack) - 1 - env_stack[::-1].index(env_name)
                        del env_stack[rev_idx:]
                    now_skipped = any(e in skipped_envs for e in env_stack)
                    if not now_skipped:
                        out.append(env_m.group(0))
                    pos = idx = env_m.end()
                    backslashes = 0
                    continue

                backslashes += 1
                idx += 1
                continue

            if ch == "\\":
                backslashes += 1
            else:
                backslashes = 0
            idx += 1

        if not switched_to_verbatim:
            if not any(e in skipped_envs for e in env_stack):
                out.append(raw_line[pos:length])
            break

    return "".join(out)


def mask_environments(
    content: str,
    *,
    skipped_envs: frozenset[str] = VERBATIM_ENVS,
    strip_inline_verb: bool = False,
) -> list[str]:
    """Return 1-to-1 line list with comments stripped and `skipped_envs` interiors masked."""
    if not content:
        return []

    raw_lines = normalize_newlines(content).splitlines()
    masked: list[str] = []
    env_stack: list[str] = []

    for line in raw_lines:
        masked.append(
            _mask_single_line(
                line,
                env_stack,
                skipped_envs=skipped_envs,
                strip_inline_verb=strip_inline_verb,
            )
        )

    return masked


def extract_cite_keys(clean_tex: str) -> tuple[str, ...]:
    """Extract ordered unique citation keys from `\\cite*{...}` macros in cleaned LaTeX."""
    seen: dict[str, None] = {}
    for match in _CITE_KEYS_RE.finditer(clean_tex):
        for part in match.group(1).split(","):
            key = part.strip()
            if key:
                seen.setdefault(key, None)
    return tuple(seen.keys())


def extract_label_defs(clean_tex: str) -> tuple[str, ...]:
    """Extract ordered unique `\\label{...}` keys in cleaned LaTeX."""
    seen: dict[str, None] = {}
    for match in _LABEL_DEF_RE.finditer(clean_tex):
        key = match.group(1).strip()
        if key:
            seen.setdefault(key, None)
    return tuple(seen.keys())


def extract_ref_uses(clean_tex: str) -> tuple[str, ...]:
    """Extract ordered unique referenced label keys across `\\ref`/`\\eqref`/`\\cref` etc."""
    seen: dict[str, None] = {}
    for match in _REF_USE_RE.finditer(clean_tex):
        for part in match.group(1).split(","):
            key = part.strip()
            if key:
                seen.setdefault(key, None)
    return tuple(seen.keys())
