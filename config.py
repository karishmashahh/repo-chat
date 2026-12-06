GEN_MODEL = "gemini-4-hydrogen"          # generation model; use a name that works for you
EMBED_MODEL = "gemini-embedding-001"   # embedding model
TASK_TYPE = "SEMANTIC_SIMILARITY"      # same task type for chunks and questions

CHROMA_PATH = "./chroma_db"            # where Chroma stores its data
TOP_K = 5                              # chunks retrieved per question
MAX_OUTPUT_TOKENS = 4000               # 1000 was too small and cut answers off
MAX_CHUNKS = 300                       # indexing refuses repos bigger than this

REFUSAL = "I couldn't find this in the provided code."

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