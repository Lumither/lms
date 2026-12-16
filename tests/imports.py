"""What source files import, read without running them."""

from __future__ import annotations

import ast
from collections.abc import Container, Iterator
from dataclasses import dataclass
from pathlib import Path

from lms.workspace.paths import REPOSITORY


@dataclass(frozen=True)
class Import:
    """One imported module, or name in a module, as a full dotted name."""

    name: str
    types_only: bool = False  # under `if TYPE_CHECKING`
    local: bool = False  # inside a function

    def module(self, known: Container[str]) -> str | None:
        """The known module that is imported, or that the imported name comes from."""
        return next((name for name in (self.name, self.name.rpartition(".")[0]) if name in known), None)


def module_name(path: Path, root: Path = REPOSITORY) -> str:
    return ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")


def imports(path: Path, root: Path = REPOSITORY) -> Iterator[Import]:
    """Every import of a file, relative ones resolved."""
    package = module_name(path, root).split(".")
    if path.name != "__init__.py":
        package.pop()

    def walk(node: ast.AST, types_only: bool, local: bool) -> Iterator[Import]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                yield from (Import(alias.name, types_only, local) for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = package[:len(package) - child.level + 1] if child.level else []
                source = ".".join([*base, *([child.module] if child.module else [])])
                yield from (Import(f"{source}.{alias.name}", types_only, local) for alias in child.names)
            elif isinstance(child, ast.If) and ast.unparse(child.test).endswith("TYPE_CHECKING"):
                yield from walk(child, True, local)
            else:
                yield from walk(child, types_only, local or isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef))

    yield from walk(ast.parse(path.read_text(encoding="utf-8")), False, False)


def library(root: Path = REPOSITORY) -> list[Path]:
    return sorted(path for path in (root / "lms").rglob("*.py") if "__pycache__" not in path.parts)


def part(name: str, inside: str = "lms") -> str | None:
    """The part of a package that a module belongs to: `physics` for lms.physics.cloth.sheets. None outside it, and for the package itself."""
    return name.removeprefix(f"{inside}.").split(".")[0] if name.startswith(f"{inside}.") else None
