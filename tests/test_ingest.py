"""Tests for Hugo Markdown ingestion and chunk metadata."""

import json
from pathlib import Path

import pytest

from src.ingest import build_url, chunk_body, clean_body, ingest, parse_front_matter


def test_parse_yaml_front_matter() -> None:
    document = (
        "\ufeff---\r\n"
        'title: "Pods: overview"\r\n'
        "description: >-\r\n  Run groups of\r\n  containers.\r\n"
        "weight: 10\r\n"
        "---\r\n\r\nBody.\r\n---\r\n"
    )

    assert parse_front_matter(document) == (
        {"title": "Pods: overview", "description": "Run groups of containers."},
        "\nBody.\n---\n",
    )
    assert parse_front_matter("Plain Markdown") == ({}, "Plain Markdown")


def test_clean_shortcodes_and_preserve_their_inner_content() -> None:
    body = (
        "Intro. <!-- overview -->\n"
        '{{< figure\n  src="diagram.png" >}}\n'
        "{{< note >}}Keep this note.{{< /note >}}\n"
        "{{% warning %}}**Keep this warning.**{{% /warning %}}\n"
        '{{% code_sample file="pod.yaml" %}}\n'
        "End.\n"
    )

    assert clean_body(body).split() == (
        "Intro. Keep this note. **Keep this warning.** End.".split()
    )


def test_clean_shortcodes_in_list_prose() -> None:
    body = (
        "1. First item.\n"
        "2. Second item.\n\n"
        "    {{< note >}}\n"
        "    Keep this note.\n"
        "    {{< /note >}}\n\n"
        "       echo '{{< literal >}}'\n"
    )

    cleaned = clean_body(body)
    assert "    Keep this note." in cleaned
    assert "{{< note >}}" not in cleaned
    assert "{{< /note >}}" not in cleaned
    assert "       echo '{{< literal >}}'" in cleaned


def test_split_h2_h3_and_keep_heading_ancestry() -> None:
    body = (
        "Introduction.\n\n## Lifecycle {#lifecycle}\nPod states.\n"
        "### Status\nPending or running.\n#### Details\nMore information.\n"
        "## Restart\n### Policies\nUse a restart policy.\n"
    )

    assert list(chunk_body(body, "Pods")) == [
        ("Pods", "Introduction."),
        ("Pods > Lifecycle", "## Lifecycle {#lifecycle}\nPod states."),
        ("Pods > Lifecycle > Status", "### Status\nPending or running.\n#### Details\nMore information."),
        ("Pods > Restart > Policies", "### Policies\nUse a restart policy."),
    ]


def test_long_prose_uses_word_estimate_and_overlap() -> None:
    words = [f"word{i}" for i in range(800)]
    chunks = [text.split() for _, text in chunk_body(" ".join(words), "Pods")]

    assert chunks[0] == words[:384]
    assert chunks[1] == words[346:730]
    assert chunks[2] == words[692:]


@pytest.mark.parametrize(
    "block",
    [
        '````yaml\n  ## Literal heading\n```\n{{< note >}}\n' + "key: value\n" * 12 + "````",
        '  ~~~sh\n  {{% warning %}}\n' + "  echo word\n" * 15 + "  ~~~",
        "    ## Literal heading\n    {{< note >}}\n" + "    echo word\n" * 15,
        "- ```sh\n  {{< note >}}\n" + "  echo word\n" * 15 + "  ```",
        "> ```sh\n> {{< note >}}\n" + "> echo word\n" * 15 + "> ```",
    ],
)
def test_preserve_complete_code_block_when_it_exceeds_target(block: str) -> None:
    body = f"""## Before
Some prose here.

{block}

## After
More prose here.
"""

    sections = list(chunk_body(clean_body(body), "Pods", max_tokens=20, overlap_tokens=5))

    assert sections == [
        ("Pods > Before", "## Before\nSome prose here."),
        ("Pods > Before", block.rstrip("\n")),
        ("Pods > After", "## After\nMore prose here."),
    ]


@pytest.mark.parametrize(
    ("path", "suffix"),
    [
        ("_index.md", ""),
        ("concepts/workloads/pods/_index.md", "concepts/workloads/pods/"),
        ("concepts/workloads/pods/other-name.md", "concepts/workloads/pods/other-name/"),
    ],
)
def test_build_url(path: str, suffix: str) -> None:
    assert build_url(Path(path)) == f"https://kubernetes.io/docs/{suffix}"


def test_ingest_writes_jsonl_and_skips_empty_pages(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    page = docs / "pods.md"
    page.write_text("---\ntitle: Pods\n---\n## Status\nPods can be pending.", encoding="utf-8")
    (docs / "empty.md").write_text("---\ntitle: Empty\n---\n<!-- comment -->\n{{< toc >}}", encoding="utf-8")
    output = tmp_path / "processed" / "chunks.jsonl"

    stats = ingest(docs, output)
    assert (stats.files, stats.skipped, stats.chunks) == (2, 1, 1)
    assert stats.average == stats.minimum == stats.maximum == pytest.approx(7.8)
    assert [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] == [
        {
            "chunk_id": "pods.md:0",
            "text": "## Status\nPods can be pending.",
            "title": "Pods",
            "heading_path": "Pods > Status",
            "source_path": page.as_posix(),
            "url": "https://kubernetes.io/docs/pods/",
        },
    ]
