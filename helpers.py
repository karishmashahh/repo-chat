from pathlib import Path
import re
import time

CONFIG={
  "COLLECTION_NAME": "to-do",
  "REPO_PATH": "./repos/to-do",
  "GIT_URL": "https://github.com/dwyl/javascript-todo-list-tutorial"
}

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

def safe_name(name):
    """Turn a repo name into a valid Chroma collection name.
    I believe Chroma allows letters, digits, underscores and hyphens, 3 to
    63 characters, starting and ending with a letter or digit. Check the
    Chroma docs if it complains."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "-", name)[:60].strip("-_")
    if len(cleaned) < 3:
        cleaned = "repo-" + cleaned
    return cleaned