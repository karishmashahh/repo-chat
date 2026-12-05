# ============================================================
# chunk_code.py: split a file into chunks with exact line numbers
#
# Input:  a "doc" dictionary from load_files: {"path", "text", "lines"}
# Output: a list of chunk dictionaries:
#   {"path", "name", "kind", "start_line", "end_line", "text"}
#
# Python files are split by function and class using the ast module.
# Every other file type is split into overlapping blocks of lines.
# Line numbers are 1-based and inclusive, like in an editor.
# ============================================================

import ast
from pathlib import Path
from helpers import LANGUAGE_BY_SUFFIX

# A class longer than this many lines is split into one chunk per method.
# Shorter classes stay whole. This is a guess to tune in Week 5.
CLASS_MAX_LINES = 60

# Chunks longer than this get a printed warning, since huge chunks embed poorly
WARN_LINES = 150

SPLITTER_CHUNK_SIZE = 1500
SPLITTER_OVERLAP = 100


def get_lines(text, start, end):
    """Return the text from line `start` to line `end`, both included.
    Line numbers are 1-based but Python lists start at 0, so the slice
    starts at start - 1. The slice end needs no adjustment: it excludes
    its end, while the line number includes it."""
    lines = text.splitlines()
    return "\n".join(lines[start - 1 : end])


def node_start(node):
    """First line of a function or class, including its decorators.
    node.lineno points at the 'def' or 'class' line, but a decorator such
    as @dataclass sits above it and belongs to the chunk."""
    if node.decorator_list:
        return node.decorator_list[0].lineno
    return node.lineno


def make_chunk(doc, name, kind, start, end):
    """Build one chunk dictionary. The text is cut from the original file
    with get_lines, so the text and the line numbers always agree."""
    return {
        "path": doc["path"],      # relative path, used for citations
        "name": name,             # e.g. "add", "Value.__add__", "<module>"
        "kind": kind,             # "function", "class", "method", "module", "lines"
        "start_line": start,
        "end_line": end,
        "text": get_lines(doc["text"], start, end),
    }


def chunk_by_lines(doc, size=60, overlap=10):
    """Split a file into overlapping blocks of `size` lines.
    Used for every non-Python file, and for Python files that fail to parse."""
    lines = doc["text"].splitlines()
    result = []
    start = 0                              # 0-based position in the list
    while start < len(lines):
        end = min(start + size, len(lines))
        # lines[start:end] covers file lines start+1 through end
        start_line = start + 1
        end_line = end
        result.append({
            "path": doc["path"],
            "name": f"lines {start_line}-{end_line}",
            "kind": "lines",
            "start_line": start_line,
            "end_line": end_line,
            "text": "\n".join(lines[start:end]),
        })
        # Stop once a block reaches the end of the file, so the next block
        # doesn't repeat only lines that are already covered
        if end == len(lines):
            break
        # Blocks advance by size minus overlap, so neighbours share `overlap` lines
        start = start + size - overlap
    return result


def chunk_python(doc):
    """Split a Python file into chunks by function, class and method,
    plus one chunk for the module-level code (imports, constants)."""

    # Some files fail to parse (Python 2 code, templates, broken syntax).
    # Those fall back to line-based chunks.
    try:
        tree = ast.parse(doc["text"])
    except SyntaxError:
        return chunk_by_lines(doc)

    chunks = []
    module_nodes = []   # top-level code that is not a function or class

    # tree.body holds only the top-level statements, in file order.
    # Functions nested in other functions are not visited, so they stay
    # inside their parent's chunk.
    for node in tree.body:

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunks.append(make_chunk(doc, node.name, "function",
                                     node_start(node), node.end_lineno))

        elif isinstance(node, ast.ClassDef):
            start = node_start(node)
            end = node.end_lineno
            size = end - start + 1

            # The functions defined directly inside the class
            methods = [m for m in node.body
                       if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]

            if size <= CLASS_MAX_LINES or not methods:
                # A small class stays whole. A big class with no methods
                # has nothing to split by, so it also stays whole.
                chunks.append(make_chunk(doc, node.name, "class", start, end))
            else:
                # A big class becomes one header chunk plus one chunk per
                # method. The header runs from the class line to just before
                # the first method. It holds the docstring and class-level
                # variables, which often explain what the class is for.
                first_method_start = node_start(methods[0])
                if first_method_start > start:
                    chunks.append(make_chunk(doc, node.name, "class",
                                             start, first_method_start - 1))
                for method in methods:
                    # The name includes the class ("Value.__add__") so the
                    # method keeps its context
                    chunks.append(make_chunk(doc, f"{node.name}.{method.name}",
                                             "method", node_start(method),
                                             method.end_lineno))

        else:
            # Imports, constants, the module docstring, and
            # `if __name__ == "__main__":` blocks
            module_nodes.append(node)

    # The module-level code becomes one chunk, so questions like "which
    # libraries does this use?" have something to match. Its text is the
    # collected pieces joined together. Its line range runs from the first
    # piece to the last, so the range is approximate: the functions in
    # between fall inside it but not inside its text.
    if module_nodes:
        module_text = "\n".join(get_lines(doc["text"], n.lineno, n.end_lineno)
                                for n in module_nodes)
        chunks.append({
            "path": doc["path"],
            "name": "<module>",
            "kind": "module",
            "start_line": module_nodes[0].lineno,
            "end_line": module_nodes[-1].end_lineno,
            "text": module_text,
        })

    for c in chunks:
        length = c["end_line"] - c["start_line"] + 1
        if length > WARN_LINES:
            print(f"warning: {c['path']} {c['name']} is {length} lines")

    # The module chunk was added last, so sort everything into file order
    chunks.sort(key=lambda c: c["start_line"])
    return chunks

def chunk_with_splitter(doc, language_name):
    """Split a file at language-aware boundaries and return chunks with
    exact line numbers."""
    # Imported here so the rest of the file works without the package
    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language[language_name],
        chunk_size=SPLITTER_CHUNK_SIZE,
        chunk_overlap=SPLITTER_OVERLAP,
        add_start_index=True,    # stores each piece's character offset in the metadata
    )
    pieces = splitter.create_documents([doc["text"]])

    chunks = []
    for p in pieces:
        start_index = p.metadata["start_index"]
        if start_index < 0:
            # The offset could not be located, so fall back for the whole file
            return chunk_by_lines(doc)

        # Number of newlines before the offset, plus one, is the 1-based line
        start_line = doc["text"].count("\n", 0, start_index) + 1
        # The piece is whitespace-stripped, so its newlines tell how many lines it spans
        end_line = start_line + p.page_content.count("\n")

        # make_chunk cuts whole lines from the original text with get_lines
        chunks.append(make_chunk(doc, f"lines {start_line}-{end_line}",
                                 "code", start_line, end_line))
    return chunks

def chunk_document(doc):
    suffix = Path(doc["path"]).suffix.lower()
    if suffix == ".py":
        return chunk_python(doc)
    if suffix in LANGUAGE_BY_SUFFIX:
        return chunk_with_splitter(doc, LANGUAGE_BY_SUFFIX[suffix])
    return chunk_by_lines(doc)

def embed_text(chunk):
    return f"File: {chunk['path']}\nName: {chunk['name']}\n{chunk['text']}"

    