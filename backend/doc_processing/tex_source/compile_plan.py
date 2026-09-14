"""Choose bounded TeX build targets before launching any compiler."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import cast

from host_tool_wire.tex import TEX_ENGINES, TexEngine
from doc_processing.latex_utils.syntax.text import mask_latex_comments


@dataclass(frozen=True, slots=True)
class TexCompileTarget:
    source_file: Path
    engines: tuple[TexEngine, ...]


def plan_compile_target(
    source_root: Path, target: Path, compiler: str | None
) -> TexCompileTarget:
    text = (source_root / target).read_text(encoding="utf-8", errors="replace")
    if compiler is None:
        magic = re.search(
            r"(?im)^\s*%\s*!\s*tex\s+(?:TS-)?program\s*=\s*([\w+-]+)", text
        )
        if magic:
            compiler = magic[1].lower()
    if compiler is not None:
        engine = "latex" if compiler == "latex+dvips_ps2pdf" else compiler
        engines = (cast(TexEngine, engine),) if engine in TEX_ENGINES else ()
        return TexCompileTarget(target, engines)
    text = mask_latex_comments(text)
    if re.search(r"\\(?:XeTeX\w+|setromanfont)\b", text):
        engines = ("xelatex",)
    elif re.search(r"\\directlua\b", text):
        engines = ("lualatex",)
    elif re.search(
        r"\\(?:usepackage|RequirePackage)(?:\s*\[[^\]]*\])?\s*\{[^}]*\b(?:fontspec|unicode-math)\b",
        text,
    ):
        engines = ("lualatex", "xelatex")
    else:
        engines = ("pdflatex", "lualatex")
    return TexCompileTarget(target, engines)
