# ============================================================
# load_repo.py: find and read the Python files of a cloned repo
#
# Output: a list of dictionaries, one per file, with the file's relative
# path, its untouched text, and its line count. Later steps chunk this
# text and store the path and line numbers for citations.
# ============================================================

import os
from pathlib import Path
import subprocess

from helpers import CONFIG

# Folders that are not the project's own code
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "build", "dist"}

# File types worth indexing
KEEP_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go",
                   ".cpp", ".c", ".h", ".rs", ".rb", ".php",
                   ".json", ".yaml", ".toml",".html"}

# Huge generated files that are useless for Q&A
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",'package.json'}


def find_code_files(repo_path):
    """Return a list of Path objects for every file worth indexing."""
    result = []
    # os.walk gives each folder's subfolders (dirnames) BEFORE entering them
    for dirpath, dirnames, filenames in os.walk(repo_path):
        # Remove skipped folders from the list IN PLACE (the [:] matters),
        # so os.walk never enters them at all
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]

        for name in filenames:
            # Skip lockfiles and minified files
            if name in SKIP_FILES or name.lower().endswith(".min.js"):
                continue
            file = Path(dirpath) / name
            # Keep only the file types we handle
            if file.suffix.lower() not in KEEP_EXTENSIONS:
                continue
            result.append(file)
    return result


def load_files(repo_path):
    """Read every code file and return a list of dictionaries:
    {"path": ..., "text": ..., "lines": ...}"""
    docs = []
    for file in find_code_files(repo_path):
        # Skip very large files (over about 200 KB). They are usually
        # generated or minified code, which is useless for Q&A and
        # expensive to embed. The limit is a judgment call; adjust it later.
        if file.stat().st_size > 200_000:
            continue

        # Read the file as text. Some files are not valid UTF-8 text.
        # If decoding fails, skip that file instead of crashing the whole run.
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        # Skip empty or whitespace-only files. They add nothing to search.
        if not text.strip():
            continue

        docs.append({
            # Relative path, like "micrograd/engine.py". Answers will cite
            # this, and it stays the same on any computer (unlike
            # /Users/karishma/...).
            "path": str(file.relative_to(repo_path)),

            # The text exactly as read. Don't strip or reformat it,
            # because line numbers will be calculated from it later.
            "text": text,

            # Number of lines, used to cross-check against `wc -l`
            "lines": len(text.splitlines()),
        })
    return docs

def clone_repo(url):
    """Clone a GitHub repo into repos/<name> and return that folder's path.
    If the folder already exists, skip cloning and return it."""

    # First line of defense: only accept GitHub URLs. The trailing slash
    # matters. Without it, "https://github.com.evil.com/x" would pass,
    # because startswith only checks the beginning of the string.
    if not url.startswith("https://github.com/"):
        raise ValueError("Only https://github.com/ URLs are allowed")

    # Get the repo name from the URL, step by step, for
    # "https://github.com/karpathy/micrograd.git":
    #   rstrip("/")         removes a trailing slash, if any
    #   split("/")[-1]      takes the last piece: "micrograd.git"
    #   removesuffix(".git") drops the ending: "micrograd"
    name = url.rstrip("/").split("/")[-1].removesuffix(".git")

    # The repo goes in the repos/ folder. The / operator joins paths.
    dest = Path("repos") / name

    # If we already cloned it, reuse it. This saves time and avoids a git
    # error, because git refuses to clone into a folder that already exists.
    if dest.exists():
        print(f"{name} already cloned")
        return dest

    # Run git. The command is a LIST, so each item reaches git exactly as
    # written and no shell interprets it. If it were one long string built
    # from user input, input like "x; rm -rf ~" could run extra commands.
    #   --depth 1  downloads only the latest version, not the full history
    #   check=True raises an error if git fails (bad URL, private repo, no
    #              internet), instead of carrying on as if it worked
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
    return dest


# This block runs only when you execute this file directly
# (python load_repo.py), not when another file imports it.
if __name__ == "__main__":
    clone_repo(CONFIG['GIT_URL'])
