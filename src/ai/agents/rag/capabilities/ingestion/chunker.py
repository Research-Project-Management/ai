"""Structure-aware Markdown chunker with table preservation and contextual headers."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import requests
import tiktoken

from ai.agents.rag.capabilities.ingestion.contracts import ParsedDocument
from ai.shared.contracts.knowledge import KnowledgeChunkInput

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_START_RE = re.compile(r"^(```|~~~|\$\$)")
_Token = int | bytes


class _OfflineEncoding:
    """Conservative character fallback when tiktoken data is unavailable offline."""

    def encode(self, text: str, *, disallowed_special: tuple[str, ...] = ()) -> list[_Token]:
        del disallowed_special
        encoded = text.encode("utf-8")
        return [encoded[index : index + 4] for index in range(0, len(encoded), 4)]

    def decode(self, tokens: Sequence[_Token]) -> str:
        return b"".join(token if isinstance(token, bytes) else bytes([token]) for token in tokens).decode(
            "utf-8", errors="ignore"
        )


@dataclass(frozen=True)
class _Block:
    kind: str
    text: str
    section: str
    page_number: int | None


class _ChunkBuffer:
    """Mutable accumulator for assembling token-bounded Markdown chunks."""

    def __init__(self, sep_tokens: int) -> None:
        self._sep_tokens = sep_tokens
        self.parts: list[str] = []
        self.part_tokens: list[int] = []
        self.tokens: int = 0
        self.page: int | None = None
        self.section: str = ""

    def __bool__(self) -> bool:
        return bool(self.parts)

    def projected_tokens(self, block_tokens: int) -> int:
        return self.tokens + (self._sep_tokens if self.parts else 0) + block_tokens

    def heading_overlap(self) -> tuple[str, int]:
        if self.parts and self.parts[-1].startswith("#"):
            return self.parts[-1], self.part_tokens[-1]
        return "", 0

    def append(self, text: str, tokens: int, *, page: int | None, section: str) -> None:
        if self.parts:
            self.tokens += self._sep_tokens
        else:
            self.page = page
            self.section = section
        self.parts.append(text)
        self.part_tokens.append(tokens)
        self.tokens += tokens

    def flush(self, out: list[tuple[int | None, str, str]]) -> None:
        body = "\n\n".join(part for part in self.parts if part.strip()).strip()
        if body:
            out.append((self.page, self.section, body))
        self.parts = []
        self.part_tokens = []
        self.tokens = 0
        self.page = None
        self.section = ""


def _consume_fence(lines: list[str], start: int, marker: str) -> tuple[str, int]:
    total = len(lines)
    fence_lines = [lines[start]]
    idx = start + 1
    while idx < total:
        fence_lines.append(lines[idx])
        if lines[idx].strip().startswith(marker):
            idx += 1
            break
        idx += 1
    return "\n".join(fence_lines).strip(), idx


def _consume_table(lines: list[str], start: int) -> tuple[str, int]:
    total = len(lines)
    table_lines = [lines[start]]
    idx = start + 1
    while idx < total and lines[idx].strip().startswith("|"):
        table_lines.append(lines[idx])
        idx += 1
    return "\n".join(table_lines).strip(), idx


def _consume_prose(lines: list[str], start: int) -> tuple[str, int]:
    total = len(lines)
    prose_lines = [lines[start]]
    idx = start + 1
    while idx < total:
        nxt = lines[idx].strip()
        if not nxt or _HEADING_RE.match(nxt) or _FENCE_START_RE.match(nxt) or nxt.startswith("|"):
            break
        prose_lines.append(lines[idx])
        idx += 1
    return "\n".join(prose_lines).strip(), idx


def _split_blocks(
    markdown: str,
    *,
    page_number: int | None,
    headings: dict[int, str],
) -> list[_Block]:
    blocks: list[_Block] = []
    lines = markdown.splitlines()
    idx = 0
    total = len(lines)

    def current_section() -> str:
        return " > ".join(headings[k] for k in sorted(headings))

    while idx < total:
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            for existing_lvl in [k for k in headings if k >= level]:
                del headings[existing_lvl]
            headings[level] = title
            blocks.append(
                _Block(
                    kind="heading",
                    text=stripped,
                    section=current_section(),
                    page_number=page_number,
                )
            )
            idx += 1
            continue

        fence_match = _FENCE_START_RE.match(stripped)
        if fence_match:
            text, idx = _consume_fence(lines, idx, fence_match.group(1))
            kind = "fence"
        elif stripped.startswith("|"):
            text, idx = _consume_table(lines, idx)
            kind = "table"
        else:
            text, idx = _consume_prose(lines, idx)
            kind = "prose"

        blocks.append(
            _Block(kind=kind, text=text, section=current_section(), page_number=page_number)
        )

    return blocks


def _format_contextual_header(*, doc_title: str, section: str) -> str:
    parts = [
        *(f"Document: {doc_title}" for _ in (1,) if doc_title),
        *(f"Section: {section}" for _ in (1,) if section),
    ]
    return f"[{' | '.join(parts)}]\n" if parts else ""


def _format_contextual_chunk(*, doc_title: str, section: str, body: str) -> str:
    header = _format_contextual_header(doc_title=doc_title, section=section)
    return f"{header}{body}" if header else body


class MarkdownStructureChunker:
    """Structure-aware recursive chunker keeping headings, tables, and fenced blocks intact."""

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 384,
        chunk_overlap_tokens: int = 48,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        self._chunk_size = chunk_size_tokens
        self._overlap = chunk_overlap_tokens
        self._encoding: Any
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except (OSError, ValueError, requests.exceptions.RequestException):
            # Startup must remain usable offline; exact tiktoken counts resume when cached.
            self._encoding = _OfflineEncoding()
        self._sep_tokens = self.count_tokens("\n\n")

    def count_tokens(self, text: str) -> int:
        """Count exact tokenizer tokens without tripping on special marker strings."""
        return len(self._encoding.encode(text, disallowed_special=()))

    def _split_long_prose(self, text: str, *, max_tokens: int | None = None) -> list[str]:
        limit = max(1, self._chunk_size if max_tokens is None else max_tokens)
        overlap = min(self._overlap, max(0, limit - 1))
        tokens = self._encoding.encode(text, disallowed_special=())
        if len(tokens) <= limit:
            return [text]
        pieces: list[str] = []
        step = max(1, limit - overlap)
        for start in range(0, len(tokens), step):
            window = tokens[start : start + limit]
            piece = self._encoding.decode(window).strip()
            if piece:
                pieces.append(piece)
            if start + limit >= len(tokens):
                break
        return pieces

    def _split_long_fence(self, fence_text: str, *, max_tokens: int | None = None) -> list[str]:
        limit = max(1, self._chunk_size if max_tokens is None else max_tokens)
        lines = fence_text.splitlines()
        first_stripped = lines[0].strip() if lines else ""
        fence_match = _FENCE_START_RE.match(first_stripped)
        if not fence_match or len(lines) < 2:
            return self._split_long_prose(fence_text, max_tokens=limit)

        marker = fence_match.group(1)
        open_line = lines[0]
        has_closing = len(lines) >= 2 and lines[-1].strip().startswith(marker)
        close_line = lines[-1].strip() if has_closing else marker
        inner_lines = lines[1:-1] if has_closing else lines[1:]
        if not inner_lines:
            return self._split_long_prose(fence_text, max_tokens=limit)

        wrapper_tokens = self.count_tokens(f"{open_line}\n\n{close_line}")
        if wrapper_tokens >= limit:
            return self._split_long_prose(fence_text, max_tokens=limit)

        inner_budget = max(1, limit - wrapper_tokens)
        splits: list[str] = []
        cur_lines: list[str] = []
        cur_tokens = 0

        for line in inner_lines:
            line_tokens = self.count_tokens(line) + 1
            if line_tokens > inner_budget:
                if cur_lines:
                    splits.append(f"{open_line}\n" + "\n".join(cur_lines) + f"\n{close_line}")
                    cur_lines = []
                    cur_tokens = 0
                for sub in self._split_long_prose(line, max_tokens=inner_budget):
                    splits.append(f"{open_line}\n{sub}\n{close_line}")
                continue

            if cur_lines and cur_tokens + line_tokens > inner_budget:
                splits.append(f"{open_line}\n" + "\n".join(cur_lines) + f"\n{close_line}")
                cur_lines = [line]
                cur_tokens = line_tokens
            else:
                cur_lines.append(line)
                cur_tokens += line_tokens

        if cur_lines:
            splits.append(f"{open_line}\n" + "\n".join(cur_lines) + f"\n{close_line}")
        return splits or [fence_text]

    def _split_oversize_table(
        self,
        table_text: str,
        *,
        total_tokens: int | None = None,
        max_tokens: int | None = None,
    ) -> list[str]:
        limit = max(1, self._chunk_size if max_tokens is None else max_tokens)
        rows = [row for row in table_text.splitlines() if row.strip()]
        table_tokens = self.count_tokens(table_text) if total_tokens is None else total_tokens
        if len(rows) <= 3 or table_tokens <= limit * 2:
            return [table_text]

        header_rows = rows[:2] if "---" in rows[1] else rows[:1]
        data_rows = rows[len(header_rows) :]
        header_block = "\n".join(header_rows)
        header_tokens = self.count_tokens(header_block)

        splits: list[str] = []
        current_rows: list[str] = []
        current_tokens = header_tokens
        for row in data_rows:
            row_tokens = self.count_tokens(row) + 1
            if current_rows and current_tokens + row_tokens > limit:
                splits.append("\n".join([*header_rows, *current_rows]))
                current_rows = [row]
                current_tokens = header_tokens + row_tokens
            else:
                current_rows.append(row)
                current_tokens += row_tokens

        if current_rows:
            splits.append("\n".join([*header_rows, *current_rows]))
        return splits or [table_text]

    def _split_oversized_block(
        self,
        block: _Block,
        *,
        block_tokens: int,
        budget: int,
    ) -> list[str] | None:
        if block.kind == "table":
            parts = self._split_oversize_table(
                block.text,
                total_tokens=block_tokens,
                max_tokens=budget,
            )
            return parts if (len(parts) > 1 or block_tokens > budget) else None
        if block_tokens <= budget:
            return None
        splitters = {
            "fence": self._split_long_fence,
            "prose": self._split_long_prose,
        }
        splitter = splitters.get(block.kind)
        return splitter(block.text, max_tokens=budget) if splitter is not None else None

    def chunk(self, document: ParsedDocument, *, title: str = "") -> list[KnowledgeChunkInput]:
        doc_title = (title or document.title).strip()
        headings: dict[int, str] = {}
        all_blocks: list[_Block] = []
        for page in document.pages:
            all_blocks.extend(
                _split_blocks(
                    page.markdown,
                    page_number=page.page_number,
                    headings=headings,
                )
            )

        if not all_blocks:
            return []

        raw_chunks: list[tuple[int | None, str, str]] = []
        buf = _ChunkBuffer(self._sep_tokens)
        header_token_cache: dict[str, int] = {}

        def _body_budget(section: str) -> int:
            if section not in header_token_cache:
                hdr = _format_contextual_header(doc_title=doc_title, section=section)
                header_token_cache[section] = self.count_tokens(hdr) if hdr else 0
            return max(1, self._chunk_size - header_token_cache[section])

        for block in all_blocks:
            if not block.text.strip():
                continue

            if buf and (buf.page != block.page_number or buf.section != block.section):
                buf.flush(raw_chunks)

            budget = _body_budget(block.section)
            block_tokens = self.count_tokens(block.text)
            projected_tokens = buf.projected_tokens(block_tokens)

            if block.kind == "table" and buf and projected_tokens > budget:
                buf.flush(raw_chunks)

            oversized_parts = self._split_oversized_block(
                block,
                block_tokens=block_tokens,
                budget=budget,
            )
            if oversized_parts is not None:
                buf.flush(raw_chunks)
                for part in oversized_parts:
                    raw_chunks.append((block.page_number, block.section, part))
                continue

            if buf and projected_tokens > budget:
                overlap_tail, overlap_tokens = buf.heading_overlap()
                buf.flush(raw_chunks)
                if (
                    overlap_tail
                    and block.kind != "heading"
                    and overlap_tokens + self._sep_tokens + block_tokens <= budget
                ):
                    buf.append(
                        overlap_tail,
                        overlap_tokens,
                        page=block.page_number,
                        section=block.section,
                    )

            buf.append(
                block.text,
                block_tokens,
                page=block.page_number,
                section=block.section,
            )

        buf.flush(raw_chunks)

        results: list[KnowledgeChunkInput] = []
        for idx, (page_num, section, body) in enumerate(raw_chunks):
            enriched = _format_contextual_chunk(
                doc_title=doc_title,
                section=section,
                body=body,
            )
            chunk_meta = (
                {"section": section, "raw_content": body} if section else {"raw_content": body}
            )
            results.append(
                KnowledgeChunkInput(
                    chunk_index=idx,
                    content=enriched,
                    page=page_num,
                    metadata=chunk_meta,
                )
            )
        return results
