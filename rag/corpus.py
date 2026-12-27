"""Read the actual heading hierarchy, including sections with no body of their own."""
from dataclasses import dataclass, field
from pathlib import Path

from lxml import html


@dataclass
class Section:
    id: str
    title: str
    parent: str | None
    text: str = ""
    links: set[str] = field(default_factory=set)


def block_text(node) -> str:
    """Preserve boundaries between list items, table cells and lines of code."""
    if node.tag == "pre":
        return node.text_content().strip()
    if node.tag == "table":
        return "\n".join(" | ".join(block_text(cell) for cell in row.xpath("./th|./td"))
                         for row in node.xpath(".//tr"))
    if node.tag in ("ul", "ol"):
        return "\n".join(block_text(item) for item in node.xpath("./li"))
    return " ".join(node.text_content().split())


def parse_document(path: Path) -> dict[str, Section]:
    """Build the heading tree and collect each section's own text and links."""
    document = html.fromstring(path.read_text(encoding="utf-8"))
    article, = document.xpath('//div[@class="markdown"]')
    sections = {}
    stack = []
    for node in article:
        if node.tag in ("h2", "h3", "h4"):
            level = int(node.tag[1]) - 2
            del stack[level:]
            sid = node.get("id")
            if not sid or sid in sections or len(stack) != level:
                raise ValueError(f"Invalid heading at line {node.sourceline}: {sid}")
            sections[sid] = Section(sid, block_text(node), stack[-1] if stack else None)
            stack.append(sid)
        elif stack:
            section = sections[stack[-1]]
            section.text += block_text(node) + "\n"
            section.links.update(a[1:] for a in node.xpath('.//a/@href') if a.startswith("#"))

    for section in sections.values():
        section.text = section.text.strip()
        # Glossary terms and other inline anchors are not ranked sections.
        section.links.intersection_update(sections)
        section.links.discard(section.id)
    return sections
