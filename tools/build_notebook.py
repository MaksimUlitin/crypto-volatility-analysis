"""Собирает ноутбук из файлов tools/nb_part*.py (формат percent: # %% и # %% [markdown])."""
import sys, re
from pathlib import Path
import nbformat

root = Path(__file__).resolve().parent
parts = sorted(root.glob("nb_part*.py"))
if len(sys.argv) > 2:
    parts = [p for p in parts if p.stem in sys.argv[2:]]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root.parent / "crypto_volatility.ipynb"

cells = []
for p in parts:
    text = p.read_text(encoding="utf-8")
    chunks = re.split(r"^# %%(.*)$", text, flags=re.M)
    # chunks: [before, header1, body1, header2, body2, ...]
    for header, body in zip(chunks[1::2], chunks[2::2]):
        body = body.strip("\n")
        if "[markdown]" in header:
            md = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(md))
        elif body.strip():
            cells.append(nbformat.v4.new_code_cell(body))

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, out)
print(f"{out}: {len(cells)} ячеек")
