"""Turn the Department of Justice's XML into passages that can be searched and cited.

One passage is one subsection (or a whole section when it has no subsections),
because that is the smallest unit people cite: "Bank Act, s. 627.43(1)".
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CORPUS = ROOT / "data" / "corpus.jsonl"

SOURCES = {
    "B-1.01.xml": ("BA", "Bank Act", "https://laws-lois.justice.gc.ca/eng/acts/B-1.01/"),
    "F-11.1.xml": ("FCAC", "Financial Consumer Agency of Canada Act", "https://laws-lois.justice.gc.ca/eng/acts/F-11.1/"),
    "I-15.xml": ("IA", "Interest Act", "https://laws-lois.justice.gc.ca/eng/acts/I-15/"),
    "P-8.6.xml": ("PIPEDA", "Personal Information Protection and Electronic Documents Act", "https://laws-lois.justice.gc.ca/eng/acts/P-8.6/"),
    "SOR-2021-181.xml": ("FCPF", "Financial Consumer Protection Framework Regulations", "https://laws-lois.justice.gc.ca/eng/regulations/SOR-2021-181/"),
}

# Editorial notes and text that is not in force must never be quoted as law.
SKIP = {"HistoricalNote", "Footnote", "MarginalNote", "Label", "AmendedText", "RelatedOrNotInForce"}


@dataclass(frozen=True)
class Passage:
    id: str        # "BA-627.43(1)"
    source: str    # "Bank Act"
    cite: str      # "Bank Act, s. 627.43(1)"
    heading: str   # nearest headings and marginal notes
    text: str
    url: str

    @property
    def searchable(self) -> str:
        return f"{self.source}. {self.heading}. {self.text}"


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([,.;:)])", r"\1", text).strip()


def _own_label(node: ET.Element) -> str:
    return _clean("".join(node.find("Label").itertext())) if node.find("Label") is not None else ""


def _note(node: ET.Element) -> str:
    note = node.find("MarginalNote")
    return _clean("".join(note.itertext())) if note is not None else ""


def _render(node: ET.Element, top: bool = True) -> str:
    """Flatten a provision to text, keeping (a), (i) labels in place."""
    if node.tag in SKIP:
        return ""
    parts = []
    if not top and node.tag in {"Paragraph", "Subparagraph", "Clause", "Subclause", "Subsection"}:
        parts.append(_own_label(node))
    parts.append(node.text or "")
    for child in node:
        parts.append(_render(child, top=False))
        parts.append(child.tail or "")
    # inline markup must not split words, block elements must not join them
    sep = "" if node.tag in {"Text", "DefinedTermEn", "DefinedTermFr", "XRefExternal", "XRefInternal", "Emphasis", "Language"} else " "
    return sep.join(parts)


def parse(path: Path) -> list[Passage]:
    code, name, base = SOURCES[path.name]
    root = ET.parse(path).getroot()
    out: list[Passage] = []
    headings: dict[int, str] = {}

    def add(label: str, notes: list[str], text: str, section: str) -> None:
        text = _clean(text)
        if len(text) < 25 or re.fullmatch(r"\[?Repealed.*", text):
            return
        heads = [headings[k] for k in sorted(headings)]
        trail = " > ".join(dict.fromkeys(x for x in [*heads[-2:], *notes] if x))
        out.append(Passage(f"{code}-{label}", name, f"{name}, s. {label}", trail, text, f"{base}section-{section.lstrip('*')}.html"))

    def walk(node: ET.Element) -> None:
        for child in node:
            if child.tag in SKIP or child.tag == "RecentAmendments":
                continue
            if child.tag == "Heading":
                level = int(child.get("level", "1"))
                for k in [k for k in headings if k >= level]:
                    del headings[k]
                title = child.find("TitleText")
                headings[level] = _clean("".join(title.itertext())) if title is not None else ""
            elif child.tag == "Section":
                section, note = _own_label(child), _note(child)
                subs = child.findall("Subsection")
                if not section:
                    continue
                if not subs:
                    add(section, [note], _render(child), section)
                    continue
                last = note
                for sub in subs:
                    last = _note(sub) or last
                    add(section + _own_label(sub), [note, last], _render(sub), section)
            else:
                walk(child)

    body = root.find("Body")
    walk(body if body is not None else root)
    if code == "PIPEDA":
        out.extend(_pipeda_principles(root, name, base))
    if code == "FCPF":
        out.extend(_debt_collection_rules(root, name, base))
    return out


def _debt_collection_rules(root: ET.Element, name: str, base: str) -> list[Passage]:
    """The banned debt-collection practices sit in a table at the end."""
    out = []
    for row in root.findall("Schedule//tbody/row"):
        cells = [_clean(_render(cell)) for cell in row.findall("entry")]
        if len(cells) == 2 and cells[0].isdigit() and cells[1]:
            out.append(Passage(f"FCPF-Sch-{cells[0]}", name, f"{name}, Schedule, item {cells[0]}",
                               "Prescribed Debt Collection Practices", cells[1], f"{base}"))
    return out


def _pipeda_principles(root: ET.Element, name: str, base: str) -> list[Passage]:
    """PIPEDA's ten privacy principles live in Schedule 1, laid out as loose
    provisions: a group title, then blocks that begin with a number like 4.3.2."""
    schedule = root.find("Schedule/DocumentInternal")
    blocks: dict[str, tuple[str, list[str]]] = {}
    title = label = ""
    for node in schedule if schedule is not None else []:
        text = _clean(_render(node))
        if node.tag == "GroupHeading":
            title = text
            match = re.match(r"4\.\d+", title)
            label = match.group() if match else ""
        else:
            match = re.match(r"(4\.\d+(?:\.\d+)+)\s*(.*)", text)
            if match:
                label, text = match.groups()
            if label and text:
                blocks.setdefault(label, (title, []))[1].append(text)
    return [
        Passage(f"PIPEDA-Sch1-{k}", name, f"{name}, Schedule 1, cl. {k}", t, _clean(" ".join(parts)), f"{base}")
        for k, (t, parts) in blocks.items()
    ]


def build() -> list[Passage]:
    passages = [p for f in SOURCES for p in parse(RAW / f)]
    seen: dict[str, Passage] = {}
    for p in passages:
        seen.setdefault(p.id, p)
    CORPUS.write_text("".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in seen.values()), encoding="utf-8")
    return list(seen.values())


def is_consumer(p: Passage) -> bool:
    """Most of the Bank Act is about shareholders, capital and directors. Its
    consumer rules are all in Part XII.2, which is sections 627.01 onwards."""
    return not p.id.startswith("BA-") or p.id.startswith("BA-627.")


def load(consumer_only: bool = True) -> list[Passage]:
    if not CORPUS.exists():
        build()
    passages = [Passage(**json.loads(line)) for line in CORPUS.read_text(encoding="utf-8").splitlines()]
    return [p for p in passages if is_consumer(p)] if consumer_only else passages


if __name__ == "__main__":
    print(f"{len(build())} passages written to {CORPUS}")
