"""Render the book's D2L Markdown into framework-specific Colab cells."""

import ast
import hashlib
import re
import unicodedata
from collections import Counter
from html import escape
from pathlib import Path
from urllib.parse import quote, quote_plus


FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*(?:\n|$)", re.M | re.S)
TAB = re.compile(r"^[ \t]*(?:%%tab|#@tab|#\s*%%tab)[ \t]+([^\n]+)$", re.M)
LABEL = re.compile(r":(label|eqlabel):`([^`]+)`")
REF = re.compile(r":(?:numref|ref|eqref):`{1,2}([^`]+)`{1,2}")
ANCHOR = re.compile(r'<a id="([^"]+)"></a>')
HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$", re.M)
IMAGE = re.compile(r"^!\[((?:[^\n]|\n(?!\s*\n))*?)\]\((\.\./img/[^\s)]+|https?://[^\s)]+)\)"
                   r"(?:\n:width:`(\d+)px`)?", re.M)
FRAMEWORKS = ("pytorch", "mxnet", "tensorflow", "jax")


def _frameworks(value):
    return set(re.findall(r"\b(?:all|pytorch|mxnet|tensorflow|jax)\b", value))


def _plain_title(title):
    title = title.strip()
    if (title.startswith("[**") and title.endswith("**]") or
            title.startswith("(**") and title.endswith("**)")):
        title = title[1:-1]
    return title.replace("**", "")


def _toc_pages(source, body):
    return [(source.parent / line.strip()).with_suffix(".md")
            for line in body.splitlines() if line.strip() and not line.startswith(":")]


def _section_numbers(root):
    numbers = {}
    contents = root / "index.md"
    for fence in FENCE.finditer(contents.read_text()):
        if fence[1] == "toc" and ":numbered:" in fence[2]:
            for chapter, index in enumerate(_toc_pages(contents, fence[2]), 1):
                numbers[index] = str(chapter)
                for sub in FENCE.finditer(index.read_text()):
                    if sub[1] == "toc":
                        for section, page in enumerate(_toc_pages(index, sub[2]), 1):
                            numbers[page] = f"{chapter}.{section}"
    return numbers


def _selected_prose(source, framework):
    selected = True
    lines = []
    for line in source.splitlines():
        begin = re.fullmatch(r":begin_tab:`([^`]+)`", line.strip())
        if begin:
            selected = bool(_frameworks(begin[1]) & {framework, "all"})
        elif line.strip() == ":end_tab:":
            selected = True
        elif selected:
            lines.append(line)
    return "\n".join(lines)


def _select_branches(code, framework):
    """Inline the selected indented suite while retaining the author's source."""
    lines = code.splitlines()
    guards = []
    result = []
    for i, line in enumerate(lines):
        if not line.strip():
            result.append("")
            continue
        indent = len(line) - len(line.lstrip())
        while guards and indent <= guards[-1][0]:
            guards.pop()
        if re.match(r"^if tab\.selected\(", line.lstrip()):
            condition = line.split(":", 1)[0]
            next_line = next(item for item in lines[i + 1:] if item.strip())
            step = len(next_line) - len(next_line.lstrip()) - indent
            guards.append((indent, step, framework in _frameworks(condition)))
        elif all(enabled for _, _, enabled in guards):
            result.append(line[sum(step for _, step, _ in guards):])
    return "\n".join(result)


def _code(body, framework):
    selector = TAB.search(body)
    if selector and not _frameworks(selector[1]) & {framework, "all"}:
        return ""
    body = TAB.sub("", body)
    body = re.sub(
        r"^(?:%load_ext d2lbook\.tab|tab\.interact_select\([^\n]*|#required_libs\([^\n]*)$",
        "", body, flags=re.M,
    )
    body = re.sub(r"[ \t]*#\s*@save\b[ \t]*$", "", body, flags=re.M)
    if "tab.selected(" in body:
        body = _select_branches(body, framework)
    return body.strip("\n").rstrip()


def _sections(text):
    """Start a text cell at each Markdown heading, respecting fenced examples."""
    lines = []
    fenced = False
    for line in text.splitlines():
        if not fenced and HEADING.fullmatch(line) and lines:
            yield "\n".join(lines)
            lines = []
        if line.startswith("```"):
            fenced = not fenced
        lines.append(line)
    if lines:
        yield "\n".join(lines)


def _raw_cells(source, framework):
    text = _selected_prose(source, framework)
    start = 0
    pending = []
    for fence in FENCE.finditer(text):
        pending.append(text[start:fence.start()])
        start = fence.end()
        if ".python" in fence[1] and ".input" in fence[1]:
            code = _code(fence[2], framework)
            if code:
                for section in _sections("".join(pending)):
                    if section.strip():
                        yield "markdown", section
                pending.clear()
                yield "code", code
        else:
            pending.append(fence[0])
    pending.append(text[start:])
    for section in _sections("".join(pending)):
        if section.strip():
            yield "markdown", section


def _bib_text(value):
    # BibTeX protects capitals with braces and commonly spells accents in TeX.
    value = value.replace("{", "").replace("}", "").replace(r"\i", "i")
    accents = {"'": "\u0301", '"': "\u0308", "`": "\u0300", "~": "\u0303",
               "c": "\u0327", "=": "\u0304"}
    value = re.sub(
        r"""\\(['"`~c=])\s*([a-zA-Z])""",
        lambda m: unicodedata.normalize("NFC", m[2] + accents[m[1]]), value,
    )
    return " ".join(value.replace(r"\&", "&").replace(r"\ ", " ").split())


def _bibliography(path):
    # Fields in this book start on a new line and may span several more.
    entries = {}
    records = re.split(r"^@\w+\{\s*([^,\s]+)\s*,", path.read_text(), flags=re.M)
    for key, record in zip(records[1::2], records[2::2]):
        fields = re.split(r"^\s*(\w+)\s*=\s*", record, flags=re.M)
        data = {name.lower(): _bib_text(value.strip().rstrip("},\n \t"))
                for name, value in zip(fields[1::2], fields[2::2])}
        authors = re.split(r"\s+and\s+", data.get("author") or data.get("editor", ""))
        surnames = [name.split(",")[0] if "," in name else name.split()[-1]
                    for name in authors if name.strip()]
        short = " & ".join(surnames) if len(surnames) < 3 else surnames[0] + " et al."
        title = data.get("title", key)
        url = data.get("url", "")
        if not url.startswith(("https://", "http://")):
            doi = data.get("doi")
            url = ("https://doi.org/" + doi if doi
                   else "https://scholar.google.com/scholar?q=" + quote_plus(title))
        names = [" ".join(reversed(name.split(", ", 1))) for name in authors]
        venue = data.get("journal") or data.get("booktitle") or data.get("publisher", "")
        if data.get("volume"):
            venue += ", " + data["volume"]
        if data.get("pages"):
            venue += ", pp. " + data["pages"].replace("--", "–")
        year = data.get("year", "")
        full = f"{', '.join(names) or key} ({year}). [{title}]({url})."
        if venue:
            full += " " + venue + "."
        entries[key] = (short or key, year, url, full)
    return entries


class Book:
    def __init__(self, root, repo="baixiaokuang/d2l-en", branch="master"):
        self.root = Path(root).resolve()
        self.base = f"https://colab.research.google.com/github/{repo}/blob/{branch}"
        self.github = f"https://github.com/{repo}/blob/{branch}"
        self.raw = f"https://raw.githubusercontent.com/{repo}/{branch}"
        self.titles = {}
        self.labels = {}
        self.sources = {}
        self.numbers = _section_numbers(self.root)
        self.bibliography = _bibliography(self.root / "d2l.bib")
        module = ast.parse((self.root / "d2l/torch.py").read_text())
        self.api = {node.name: node for node in module.body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        for source in sorted(self.root.glob("chapter_*/*.md")):
            text = source.read_text()
            self.sources[source] = text
            title = HEADING.search(text)
            self.titles[source] = _plain_title(title[2]) if title else "References"
            self._index_labels(source, text)

    @staticmethod
    def _id(label):
        return "d2l-" + hashlib.sha256(label.encode()).hexdigest()[:12]

    @classmethod
    def anchor_id(cls, content):
        anchor = ANCHOR.search(content)
        return cls._id(anchor[1]) if anchor else None

    def _path(self, source):
        return (self.root / source).resolve()

    def framework(self, source):
        text = self.sources[self._path(source)]
        tabs = _frameworks(" ".join(TAB.findall(text)))
        if not tabs or "all" in tabs:
            return "pytorch"
        return next(name for name in FRAMEWORKS if name in tabs)

    def _url(self, source):
        return self.base + "/" + quote(source.relative_to(self.root).with_suffix(".ipynb").as_posix())

    def notebook_index(self):
        contents = self.root / "index.md"
        lines = ["# Colab notebooks by chapter", "",
                 "Select a chapter title to open its overview in Google Colab, or select a section to open that lesson."]
        listed = []

        def link(page):
            listed.append(page)
            number = self.numbers.get(page)
            title = self.titles[page]
            label = f"{number}. {title}" if number else title
            return f"[{label}]({self._url(page)})"

        for fence in FENCE.finditer(contents.read_text(encoding="utf-8")):
            if fence[1] != "toc":
                continue
            pages = _toc_pages(contents, fence[2])
            if ":numbered:" not in fence[2]:
                lines.extend(["", "## Back matter" if listed else "## Front matter", ""])
                lines.extend("- " + link(page) for page in pages)
                continue
            for chapter in pages:
                lines.extend(["", "## " + link(chapter)])
                for sub in FENCE.finditer(self.sources[chapter]):
                    if sub[1] == "toc":
                        lines.append("")
                        lines.extend("- " + link(page) for page in _toc_pages(chapter, sub[2]))

        if Counter(listed) != Counter(self.sources.keys()):
            raise ValueError("The book table of contents must list each chapter notebook exactly once.")
        return "\n".join(lines) + "\n"

    def _index_labels(self, source, text):
        counters = Counter()
        for kind, content in _raw_cells(text, self.framework(source)):
            labels = list(LABEL.finditer(content))
            if kind != "markdown" or not labels:
                continue
            first = labels[0][2]
            url = self._url(source) + "#scrollTo=" + self._id(first)
            for match in labels:
                role, label = match.groups()
                previous = re.sub(r":width:`[^`]+`", "", content[:match.start()]).rstrip()
                if role == "eqlabel":
                    category = "Equation"
                elif label.startswith(("tab_", "table_")):
                    category = "Table"
                elif label.startswith("fig_") or re.search(r"\]\((?:\.\./img/|https?://)[^\s)]+\)$", previous):
                    category = "Figure"
                else:
                    category = None
                if category:
                    counters[category] += 1
                    number = ".".join(filter(None, (self.numbers.get(source), str(counters[category]))))
                    caption = f"{category} {number}"
                else:
                    heading = HEADING.search(content)
                    caption = _plain_title(heading[2]) if heading else self.titles[source]
                self.labels[label] = (caption, url)

    def _references(self):
        return "\n".join(f"- {entry[3]}" for entry in self.bibliography.values())

    def _citation(self, match):
        references = []
        for key in match[2].split(","):
            author, year, url, _ = self.bibliography[key.strip()]
            citation = f"{author} ({year})" if match[1] == "citet" else f"{author}, {year}"
            references.append(f"[{citation}]({url})")
        joined = ", ".join(references)
        return joined if match[1] == "citet" else f"({joined})"

    def _link(self, match):
        caption, target = self.labels[match[1]]
        return f"[{caption}]({target})"

    def _api_entry(self, name):
        node = self.api[name]
        source_url = f"{self.github}/d2l/torch.py#L"
        signature = f"({ast.unparse(node.args)})" if isinstance(node, ast.FunctionDef) else ""
        lines = [f"### `{name}{signature}`", "", ast.get_docstring(node) or "",
                 "", f"[Source]({source_url}{node.lineno})"]
        if isinstance(node, ast.ClassDef):
            # The book progressively defines methods. Later definitions are active.
            methods = {m.name: m for m in node.body if isinstance(m, ast.FunctionDef)}
            lines.append("")
            for method, definition in methods.items():
                if method.startswith("_") and method != "__init__":
                    continue
                signature = ast.unparse(definition.args).removeprefix("self, ")
                if signature == "self":
                    signature = ""
                description = " ".join((ast.get_docstring(definition) or "").split())
                lines.append(f"- [`{method}({signature})`]({source_url}{definition.lineno}) {description}".rstrip())
        return "\n".join(lines)

    def _render_fence(self, match, source):
        language, body = match[1].strip(), match[2]
        if language == "toc":
            return "\n".join(f"- [{self.titles[page]}]({self._url(page)})"
                             for page in _toc_pages(source, body))
        if language == "eval_rst":
            if "References" in body:
                return "# References"
            symbols = re.findall(r"^\.\. auto(?:function|class)::\s*(\w+)", body, re.M)
            return "\n\n".join(self._api_entry(name) for name in symbols)
        return match[0]

    def _markdown(self, content, source):
        def figure(match):
            caption, url, width = match.groups()
            if url.startswith("../"):
                url = self.raw + "/" + quote(url[3:])
            # The caption below the image carries its full math and citations.
            alt = " ".join(re.sub(r":[a-z]+:`[^`]+`", "", caption).split())
            if width:
                return f'<img src="{escape(url)}" alt="{escape(alt)}" width="{width}">\n\n{caption}'
            return f"![{alt}]({url})\n\n{caption}"

        def anchor(match):
            label = match[2]
            name = self.labels[label][0]
            marker = f'<a id="{label}"></a>'
            if re.fullmatch(r"(?:Equation|Figure|Table) [\d.]+", name):
                return f"\n\n{marker}*{name}*"
            return marker

        content = FENCE.sub(lambda m: self._render_fence(m, source), content)
        content = IMAGE.sub(figure, content)
        content = LABEL.sub(anchor, content)
        content = REF.sub(self._link, content)
        content = re.sub(r":(cite|citet):`([^`]+)`", self._citation, content)
        content = re.sub(r":width:`[^`]+`", "", content)
        content = re.sub(r":bibliography:`[^`]+`", lambda _: self._references(), content)
        content = re.sub(r"\(\*\*(.+?)\*\*\)", r"**\1**", content, flags=re.S)
        content = re.sub(r"\[\*\*(.+?)\*\*\](?!\()", r"**\1**", content, flags=re.S)
        return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", content).strip()

    def cells(self, source, text=None, framework=None):
        source = self._path(source)
        text = self.sources[source] if text is None else text
        framework = framework or self.framework(source)
        if source.parent.name == "chapter_installation":
            text = text.replace("In order to get up and running,",
                                "**Using Colab?** Open a chapter notebook and run its cells in order. "
                                "The installation steps below set up this book on your own computer.\n\n"
                                "In order to get up and running,", 1)
        if source.parent.name == "chapter_appendix-tools-for-deep-learning" and source.stem == "colab":
            text = re.sub(r"Specifically, if a GPU is needed,\s+Colab will be automatically requested\s+"
                          r"for connecting to a GPU instance\.",
                          "For a lesson that uses CUDA, choose a GPU accelerator in the Colab runtime settings.",
                          text)
            text = text.replace("Colab will be requested to connect to a GPU instance if a GPU is needed "
                                "in any section of this book.",
                                "Select a GPU runtime for sections that require one.")
        cells = []
        for kind, body in _raw_cells(text, framework):
            if kind == "markdown":
                body = self._markdown(body, source)
            if body:
                cells.append((kind, body))
        return cells
