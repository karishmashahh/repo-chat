from pathlib import Path
import time

CONFIG={
  "COLLECTION_NAME": "to-do",
  "REPO_PATH": "./repos/to-do",
  "GIT_URL": "https://github.com/dwyl/javascript-todo-list-tutorial"
}

LANGUAGE_BY_SUFFIX = {
    # C / C++
    ".c": "C", ".h": "C",
    ".cpp": "CPP", ".cc": "CPP", ".cxx": "CPP", ".hpp": "CPP", ".hh": "CPP", ".hxx": "CPP",

    # C# / Visual Basic 6
    ".cs": "CSHARP",
    ".bas": "VISUALBASIC6", ".cls": "VISUALBASIC6", ".frm": "VISUALBASIC6", ".vbp": "VISUALBASIC6",

    # JVM Languages
    ".java": "JAVA",
    ".kt": "KOTLIN", ".kts": "KOTLIN",
    ".scala": "SCALA", ".sc": "SCALA",

    # Web / JS / TS / HTML / PHP
    ".js": "JS", ".jsx": "JS", ".mjs": "JS", ".cjs": "JS",
    ".ts": "TS", ".tsx": "TS", ".mts": "TS", ".cts": "TS",
    ".html": "HTML", ".htm": "HTML",
    ".php": "PHP", ".phtml": "PHP",

    # Systems / Functional / Scripting
    ".go": "GO",
    ".rs": "RUST",
    ".swift": "SWIFT",
    ".py": "PYTHON", ".pyw": "PYTHON",
    ".rb": "RUBY", ".rake": "RUBY",
    ".lua": "LUA",
    ".pl": "PERL", ".pm": "PERL",
    ".hs": "HASKELL", ".lhs": "HASKELL",
    ".ex": "ELIXIR", ".exs": "ELIXIR",
    ".r": "R", ".R": "R",
    ".ps1": "POWERSHELL", ".psm1": "POWERSHELL", ".psd1": "POWERSHELL",

    # Data / Docs / Smart Contracts / Legacy
    ".proto": "PROTO",
    ".md": "MARKDOWN", ".markdown": "MARKDOWN",
    ".rst": "RST",
    ".tex": "LATEX", ".ltx": "LATEX",
    ".sol": "SOL",
    ".cob": "COBOL", ".cbl": "COBOL", ".cpy": "COBOL",
}

def count_lines(file):
    return len(file.read_text().splitlines())

def with_retry(fn, *args, retries=6, **kwargs):
    """Call fn(*args, **kwargs), and retry if the server says it is
    rate limited (429) or busy (503). Any other error is raised at once.

    Example: with_retry(embed_texts, texts) runs embed_texts(texts).
    *args and **kwargs pass whatever arguments fn needs straight through.
    """
    # Seconds to wait before the first retry. It doubles after every
    # failure (2, 4, 8, 16), which gives an overloaded server time to recover.
    wait = 2

    for attempt in range(retries):
        try:
            # Success: return the result straight away
            return fn(*args, **kwargs)
        except Exception as e:
            # Detect the error by looking for its status number in the
            # message text, because the exact error class in the SDK may change
            retryable = "429" in str(e) or "503" in str(e)

            # Re-raise if it's a different error (a wrong model name or a
            # bad key should show up immediately), or if this was the last try
            if not retryable or attempt == retries - 1:
                raise

            print(f"busy, retrying in {wait}s...")
            time.sleep(wait)
            wait *= 2   # double the wait for the next attempt