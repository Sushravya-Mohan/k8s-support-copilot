"""Convert the English Kubernetes Hugo docs into retrieval chunks."""

import argparse
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from urllib.parse import quote

import yaml

TOKENS_PER_WORD = 1.3
FRONT_MATTER = re.compile(r"\A---[^\S\n]*\n(.*?)^(?:---|\.\.\.)[^\S\n]*(?:\n|\Z)", re.M | re.S)
HUGO_MARKUP = re.compile(r"<!--.*?-->|\{\{<.*?>\}\}|\{\{%.*?%\}\}", re.S)
FENCE = re.compile(r"^[ \t]*(?P<quotes>(?:>[ \t]*)*)(?P<marker>`{3,}|~{3,})(?P<info>[^\n]*)")
LIST_ITEM = re.compile(r" {0,3}(?:[-+*]|[0-9]{1,9}[.)]) {1,4}(?=\S)")
HEADING = re.compile(r"^ {0,3}(#{2,3})[ \t]+(\S[^\n]*)", re.M)


class Chunk(TypedDict):
    """One JSONL record with document and section provenance."""

    chunk_id: str
    text: str
    title: str
    heading_path: str
    source_path: str
    url: str


@dataclass(frozen=True)
class IngestStats:
    """File counts and estimated chunk sizes for a completed run."""

    files: int
    skipped: int
    chunks: int
    average: float
    minimum: float
    maximum: float


def parse_front_matter(markdown: str) -> tuple[dict[str, str], str]:
    """Extract YAML title and description, accepting plain Markdown too."""
    markdown = markdown.removeprefix("\ufeff").replace("\r\n", "\n")
    match = FRONT_MATTER.match(markdown)
    if match is None:
        return {}, markdown

    metadata = yaml.safe_load(match[1])
    if metadata is None:
        return {}, markdown[match.end():]
    if not isinstance(metadata, dict):
        raise ValueError("YAML front matter must be a mapping")
    fields = {
        key: str(metadata[key]).strip()
        for key in ("title", "description")
        if metadata.get(key) is not None
    }
    return fields, markdown[match.end():]


def _markdown_blocks(markdown: str) -> Iterator[tuple[bool, str]]:
    """Yield prose and complete fenced or indented code blocks in order."""
    lines = markdown.splitlines(keepends=True)
    list_indents: list[int] = []
    start = index = 0
    while index < len(lines):
        line = lines[index]
        expanded = line.expandtabs(4)
        if not expanded.strip():
            index += 1
            continue

        indent = len(expanded) - len(expanded.lstrip(" "))
        after_blank = index == 0 or not lines[index - 1].strip()
        if after_blank:
            while list_indents and indent < list_indents[-1]:
                list_indents.pop()
        base = list_indents[-1] if list_indents else 0
        item = LIST_ITEM.match(expanded, base)
        if item is None and indent < base:
            # A sibling marker can interrupt the previous item without a blank line.
            for parent in reversed([0, *list_indents[:-1]]):
                item = LIST_ITEM.match(expanded, parent)
                if item:
                    while list_indents and list_indents[-1] > parent:
                        list_indents.pop()
                    break
        if item:
            list_indents.append(item.end())

        fence = FENCE.match(expanded[item.end():] if item else expanded)
        code_indent = base + 4
        indented = item is None and after_blank and indent >= code_indent
        if fence and fence["marker"][0] == "`" and "`" in fence["info"]:
            fence = None
        if not (fence or indented):
            index += 1
            continue

        if start < index:
            yield False, "".join(lines[start:index])
        start = index
        index += 1
        if fence:
            marker = fence["marker"]
            quote_prefix = r"(?:>[ \t]*)" * fence["quotes"].count(">")
            close = re.compile(r"^[ \t]*" + quote_prefix + re.escape(marker) + r"+[ \t]*$")
            while index < len(lines):
                closing_line = close.match(lines[index])
                index += 1
                if closing_line:
                    break
        else:
            while index < len(lines) and (
                lines[index].expandtabs(4).startswith(" " * code_indent) or not lines[index].strip()
            ):
                index += 1
        yield True, "".join(lines[start:index])
        start = index

    if start < len(lines):
        yield False, "".join(lines[start:])


def clean_body(body: str) -> str:
    """Remove Hugo shortcode tags and comments while preserving code and inner prose."""
    return "".join(
        block if is_code else HUGO_MARKUP.sub("", block)
        for is_code, block in _markdown_blocks(body)
    ).strip("\n")


def _sections(body: str, title: str) -> Iterator[tuple[str, str]]:
    """Split on H2/H3 headings and track their ancestry from the title."""
    heading_path = title
    parent = title
    heading_line = ""
    content: list[str] = []
    for is_code, block in _markdown_blocks(body):
        if is_code:
            content.append(block)
            continue

        start = 0
        for heading in HEADING.finditer(block):
            content.append(block[start:heading.start()])
            section_body = "".join(content)
            if section_body.strip():
                yield heading_path, (heading_line + section_body).strip("\n")

            name = re.sub(r"[ \t]+(?:#+|\{#[^}]+\})[ \t]*$", "", heading[2]).strip()
            if len(heading[1]) == 2:
                parent = f"{title} > {name}"
                heading_path = parent
            else:
                heading_path = f"{parent} > {name}"
            heading_line = heading[0]
            content.clear()
            start = heading.end()
        content.append(block[start:])

    section_body = "".join(content)
    if section_body.strip():
        yield heading_path, (heading_line + section_body).strip("\n")


def _word_units(section: str) -> Iterator[tuple[int, int, int]]:
    """Yield character spans and word counts, with code blocks as indivisible units."""
    offset = 0
    for is_code, block in _markdown_blocks(section):
        if is_code:
            yield offset, offset + len(block), len(block.split())
        else:
            for word in re.finditer(r"\S+", block):
                yield offset + word.start(), offset + word.end(), 1
        offset += len(block)


def _split_section(section: str, max_tokens: int, overlap_tokens: int) -> Iterator[str]:
    """Keep chunks within the target unless a single code block exceeds it."""
    max_words = int(max_tokens / TOKENS_PER_WORD)
    overlap_words = int(overlap_tokens / TOKENS_PER_WORD)
    units = list(_word_units(section))
    start = end = words = 0
    while end < len(units):
        while end < len(units):
            unit_words = units[end][2]
            if words + unit_words > max_words and start < end:
                break
            words += unit_words
            end += 1

        yield section[units[start][0]:units[end - 1][1]].rstrip("\n")
        if end == len(units):
            return

        # Leave room for the first new unit, so overlap can never stall progress.
        budget = min(overlap_words, max_words - units[end][2])
        start = end
        words = 0
        while start and words + units[start - 1][2] <= budget:
            start -= 1
            words += units[start][2]


def chunk_body(body: str, title: str, max_tokens: int = 500, overlap_tokens: int = 50) -> Iterator[tuple[str, str]]:
    """Yield heading paths and text for chunks of the cleaned Markdown."""
    if max_tokens < 2 or not 0 <= overlap_tokens < max_tokens:
        raise ValueError("Expected max_tokens >= 2 and 0 <= overlap_tokens < max_tokens")
    for heading_path, section in _sections(body, title):
        for chunk in _split_section(section, max_tokens, overlap_tokens):
            yield heading_path, chunk


def build_url(relative_path: Path) -> str:
    """Build the Kubernetes URL from a path relative to content/en/docs."""
    page = relative_path.parent if relative_path.name == "_index.md" else relative_path.with_suffix("")
    parts = "/".join(quote(part, safe="") for part in page.parts)
    return f"https://kubernetes.io/docs/{parts + '/' if parts else ''}"


def _file_chunks(path: Path, input_dir: Path) -> Iterator[Chunk]:
    """Read one Hugo file and attach source metadata to each chunk."""
    try:
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error
    relative_path = path.relative_to(input_dir)
    fallback_title = path.parent.name if path.stem == "_index" else path.stem
    title = metadata.get("title") or fallback_title.replace("-", " ")
    url = build_url(relative_path)
    for index, (heading_path, text) in enumerate(chunk_body(clean_body(body), title)):
        yield Chunk(
            chunk_id=f"{relative_path.as_posix()}:{index}",
            text=text,
            title=title,
            heading_path=heading_path,
            source_path=path.as_posix(),
            url=url,
        )


def ingest(input_dir: Path, output_path: Path) -> IngestStats:
    """Write chunks in stable source order and return corpus statistics."""
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    paths = sorted(path for path in input_dir.rglob("*.md") if path.is_file())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sizes: list[float] = []
    skipped = 0
    with TemporaryDirectory(dir=output_path.parent) as staging_dir:
        staged = Path(staging_dir) / output_path.name
        with staged.open("w", encoding="utf-8", newline="\n") as output:
            for path in paths:
                previous_count = len(sizes)
                for chunk in _file_chunks(path, input_dir):
                    output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    sizes.append(len(chunk["text"].split()) * TOKENS_PER_WORD)
                skipped += len(sizes) == previous_count
        staged.replace(output_path)

    return IngestStats(
        files=len(paths),
        skipped=skipped,
        chunks=len(sizes),
        average=sum(sizes) / len(sizes) if sizes else 0.0,
        minimum=min(sizes, default=0.0),
        maximum=max(sizes, default=0.0),
    )


def main() -> None:
    """Run ingestion from the command line and print corpus statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to content/en/docs")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSONL file")
    args = parser.parse_args()
    try:
        stats = ingest(args.input, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ingestion failed: {error}\n")

    print(f"Markdown files: {stats.files} ({stats.skipped} skipped)")
    print(f"Chunks: {stats.chunks}")
    print(f"Estimated tokens per chunk (avg/min/max): {stats.average:.1f}/{stats.minimum:.1f}/{stats.maximum:.1f}")


if __name__ == "__main__":
    main()
