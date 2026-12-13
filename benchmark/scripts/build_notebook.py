"""Assemble the Kaggle notebook from the cell files in kaggle/cells, in file-name order."""

import json

from vigencia.config import BENCHMARK_DIR, REPO_ROOT

CELLS_DIR = BENCHMARK_DIR / "kaggle" / "cells"
NOTEBOOK = BENCHMARK_DIR / "kaggle" / "vigencia_batch.ipynb"
INTRO = """# Vigencia batch runner (Kaggle, 2x T4)

Runs one batch of model requests for the Vigencia eval with Gemma 4 26B-A4B (Q4_0) served by llama.cpp,
and embeds passages for the vector-RAG baseline. The llama.cpp build runs first, so a build problem
shows within minutes.

Needs: the batch dataset added as an input, **Accelerator: GPU T4 x2**, **Internet: on**.
Outputs: one zip in the Output tab (`vigencia_<batch>_outputs.zip`)."""


def source_lines(text: str) -> list[str]:
    lines = text.rstrip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def main() -> None:
    cells: list[dict[str, object]] = [{"cell_type": "markdown", "metadata": {}, "source": source_lines(INTRO)}]
    for path in sorted(CELLS_DIR.glob("*.py")):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source_lines(path.read_text(encoding="utf-8")),
            }
        )
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {NOTEBOOK.relative_to(REPO_ROOT)} with {len(cells) - 1} code cells")


if __name__ == "__main__":
    main()
