from __future__ import annotations

from pathlib import Path
from typing import Optional


class FileStore:
    """Provides read access to files in a cloned repository."""

    def __init__(self, clone_dir: Path) -> None:
        self.clone_dir = clone_dir

    def read(
        self,
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> str:
        """Read a file from the cloned repository.

        Args:
            path: Relative path from repo root.
            start_line: 1-indexed start line (inclusive). None = beginning.
            end_line: 1-indexed end line (inclusive). None = end of file.

        Returns:
            File content (or the specified line range).

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        full_path = self.clone_dir / path
        if not full_path.exists():
            raise FileNotFoundError(f"File not found in repository: {path}")
        if not full_path.is_file():
            raise IsADirectoryError(f"Path is a directory: {path}")

        content = full_path.read_text(errors="replace")

        if start_line is None and end_line is None:
            return content

        lines = content.splitlines()
        sl = (start_line - 1) if start_line else 0
        el = end_line if end_line else len(lines)
        return "\n".join(lines[sl:el])

    def list_dir(self, path: str, depth: int = 2) -> str:
        """List files and subdirectories in tree format.

        Args:
            path: Directory path relative to repo root. Use "." for root.
            depth: Maximum recursion depth.

        Returns:
            A tree-formatted string of directory contents.
        """
        dir_path = self.clone_dir / path
        if not dir_path.exists():
            return f"Directory not found: {path}"
        if not dir_path.is_dir():
            return f"Not a directory: {path}"

        result: list[str] = []
        self._walk(dir_path, self.clone_dir, depth, 0, result)
        return "\n".join(result)

    def _walk(
        self,
        path: Path,
        root: Path,
        max_depth: int,
        current_depth: int,
        result: list[str],
    ) -> None:
        """Recursively build the directory tree."""
        if current_depth > max_depth:
            return

        indent = "  " * current_depth

        if current_depth == 0:
            result.append(f"{path.name}/")
        else:
            result.append(f"{indent}{path.name}/")

        if current_depth < max_depth and path.is_dir():
            try:
                entries = sorted(
                    path.iterdir(),
                    key=lambda p: (p.is_file(), p.name.lower()),
                )
            except PermissionError:
                return

            for child in entries:
                if child.name.startswith(".") or child.name in (
                    "node_modules",
                    "__pycache__",
                    ".git",
                    "vendor",
                    "dist",
                    "build",
                ):
                    continue
                if child.is_dir():
                    self._walk(child, root, max_depth, current_depth + 1, result)
                else:
                    result.append(f"{indent}  {child.name}")

    def exists(self, path: str) -> bool:
        """Check if a path exists in the repository."""
        return (self.clone_dir / path).exists()

    def file_size(self, path: str) -> int:
        """Return the size of a file in bytes."""
        full_path = self.clone_dir / path
        if not full_path.exists():
            return 0
        return full_path.stat().st_size

    def iter_files(self, path: str = ".") -> list[str]:
        """List all file paths under the given directory (relative to repo root)."""
        dir_path = self.clone_dir / path
        if not dir_path.exists():
            return []
        result = []
        for p in dir_path.rglob("*"):
            if p.is_file():
                try:
                    result.append(str(p.relative_to(self.clone_dir)))
                except ValueError:
                    pass
        return sorted(result)
