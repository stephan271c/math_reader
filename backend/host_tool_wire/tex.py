"""Fixed TeX command construction shared by local and host execution."""

from pathlib import PurePosixPath
import re
from typing import Literal


TexEngine = Literal["pdflatex", "lualatex", "xelatex", "latex"]
TEX_ENGINES = ("pdflatex", "lualatex", "xelatex", "latex")


def tex_compile_args(
    engine: TexEngine, target_member: str, *, synctex: bool
) -> tuple[str, ...]:
    """Run from the source root, retaining artifacts beside the target file."""

    target = PurePosixPath(target_member)
    args = [engine, "-interaction=nonstopmode", "-file-line-error"]
    if synctex:
        args.append("-synctex=1")
    elif engine in {"pdflatex", "lualatex"}:
        args.append("-draftmode")
    elif engine == "xelatex":
        args.append("-no-pdf")
    args.append("-recorder")
    if target.parent != PurePosixPath("."):
        args.append(f"-output-directory={target.parent.as_posix()}")
    args.extend(("-no-shell-escape", target.as_posix()))
    return tuple(args)


def engine_independent_failure(diagnostic: str) -> bool:
    """Recognize errors for which switching TeX engines cannot supply a fix."""

    if diagnostic == "tex_missing_input":
        return True
    return bool(
        re.search(
            r"File `[^`\n]+\.(?:sty|cls|tex|bib|bbl)' not found|"
            r"I can't find file",
            diagnostic,
        )
    ) and not re.search(
        r"requires.*(?:XeTeX|LuaTeX)|only.*(?:XeTeX|LuaTeX)", diagnostic, re.I
    )


def tex_requests_rerun(diagnostic: str) -> bool:
    """Whether TeX reports that the next pass must consume updated AUX state."""

    return diagnostic == "tex_rerun_needed" or "Rerun to get" in diagnostic
