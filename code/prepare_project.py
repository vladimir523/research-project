"""Rebuild project materials locally from saved runs. No full GMM training."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run_script(relative):
    subprocess.run([sys.executable, str(ROOT / relative)], cwd=ROOT, check=True)


def compile_pdf(command, directory):
    result = subprocess.run(command, cwd=ROOT / directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        print(result.stdout)
        raise RuntimeError(f"PDF build failed in {directory}: {command[0]}")
    print(f"Completed {directory}: {command[0]}", flush=True)


def export_slides():
    from pypdf import PdfReader, PdfWriter
    reader = PdfReader(ROOT / "slides/main.pdf")
    names = {1: "one_slide", 2: "problem_slide",
             3: "experiment1_slide", 4: "experiment2_slide", 5: "experiment3_slide", 6: "wine_slide", 7: "summary_slide"}
    if len(reader.pages) != 8:
        raise ValueError("Expected the eight-slide presentation.")
    for page, name in names.items():
        writer = PdfWriter()
        writer.add_page(reader.pages[page])
        directory = "slides" if page == 1 else "slide_sources"
        with (ROOT / directory / f"{name}.pdf").open("wb") as stream:
            writer.write(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also build article and slide PDFs; needs LaTeX")
    args = parser.parse_args()
    if args.pdf:
        missing = [name for name in ["pdflatex", "bibtex", "xelatex"] if not shutil.which(name)]
        if missing:
            parser.error("Missing LaTeX executables: "+", ".join(missing))
    for relative in ["code/make_example.py", "code/prepare_paper.py",
                     "code/wine_figure.py", "slide_sources/make_idea_figure.py", "slide_sources/make_experiment_figures.py"]:
        print("Running "+relative, flush=True)
        run_script(relative)
    if args.pdf:
        options = ["-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "main.tex"]
        for command in [["pdflatex"]+options, ["bibtex", "main"],
                        ["pdflatex"]+options, ["pdflatex"]+options]:
            compile_pdf(command, "paper")
        for _ in range(2):
            compile_pdf(["xelatex"]+options, "slides")
        export_slides()
    print("Project materials rebuilt from saved results. Full GMM training was not run.")


if __name__ == "__main__":
    main()
