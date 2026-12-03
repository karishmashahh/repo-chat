from pathlib import Path
import time

def count_lines(file):
    return len(file.read_text().splitlines())

def with_retry(fn, *args, retries=5, **kwargs):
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