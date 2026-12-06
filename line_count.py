from pathlib import Path

def count_lines(file):
    return len(file.read_text().splitlines())

folder="."

a=Path(folder).rglob("*.py")

for file in a:
    if ".venv" in file.parts:
        continue
    print(file, count_lines(file))