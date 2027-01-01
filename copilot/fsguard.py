"""Filesystem allowlist. Every file the copilot touches on your Mac goes through here.

Reads are allowed only for:
  - the source resume file and the tracker file you configured,
  - the copilot's own state folder (~/.application-copilot: config, memory, checkpoints, backups),
  - the output folder (~/Downloads/Job Applications) it writes to,
  - the repo's own public data files (data/boards.json, data/resume.md).
Writes are allowed only for:
  - NEW files inside the output folder (existing files are never overwritten), plus the
    copilot's own index/status files there (identified by a marker),
  - the tracker, append-only, after you confirm,
  - the copilot's own state folder.
Paths are resolved (symlinks followed, ".." collapsed) before checking, so a symlink or
"../" cannot escape. Nothing a model writes is ever used as a path: agents have no file tools.
"""

import os
from pathlib import Path

from .config import REPO_ROOT

OWN_MARKER = "generated-by: application-copilot"


class PathNotAllowed(PermissionError):
    pass


def _real(path):
    return Path(os.path.realpath(os.path.expanduser(str(path))))


def _under(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class PathPolicy:
    def __init__(self, settings):
        self.settings = settings
        self.read_files = {_real(settings.resume), _real(settings.tracker)}
        self.home = _real(settings.home)
        self.output = _real(settings.output)
        self.repo_data = _real(REPO_ROOT / "data")
        self.tracker = _real(settings.tracker)

    def describe(self):
        return {
            "reads": [str(self.settings.resume), str(self.settings.tracker), str(self.settings.home), str(self.settings.output)],
            "writes": [str(self.settings.output) + " (new files only)", str(self.settings.tracker) + " (append, after you confirm)",
                       str(self.settings.home)],
        }

    def check_read(self, path):
        real = _real(path)
        if real in self.read_files or _under(real, self.home) or _under(real, self.output) or _under(real, self.repo_data):
            return real
        raise PathNotAllowed(f"Refusing to read {path}: the copilot only reads your resume, your tracker, "
                             f"{self.settings.output} and its own state folder.")

    def check_state_write(self, path):
        real = _real(path)
        if _under(real, self.home):
            return real
        raise PathNotAllowed(f"Refusing to write {path}: outside the copilot's state folder {self.settings.home}.")

    def check_new_output(self, path):
        """A brand-new file or folder inside the output folder."""
        real = _real(path)
        if not _under(real, self.output) or real == self.output:
            raise PathNotAllowed(f"Refusing to write {path}: drafts only go inside {self.settings.output}.")
        if real.exists() or real.is_symlink():
            raise PathNotAllowed(f"Refusing to overwrite {path}: it already exists.")
        return real

    def check_own_output(self, path):
        """Rewriting one of the copilot's own files (index, status) inside the output folder."""
        real = _real(path)
        if not _under(real, self.output):
            raise PathNotAllowed(f"Refusing to write {path}: outside {self.settings.output}.")
        if real.exists() and OWN_MARKER not in real.read_text(encoding="utf-8", errors="replace")[:4000]:
            raise PathNotAllowed(f"Refusing to overwrite {path}: it was not created by the copilot.")
        return real

    def check_tracker_write(self, path):
        real = _real(path)
        if real != self.tracker:
            raise PathNotAllowed(f"Refusing to write {path}: the only existing file the copilot changes is your tracker.")
        return real

    # ---- helpers that do the IO through the checks

    def read_text(self, path):
        return self.check_read(path).read_text(encoding="utf-8")

    def read_bytes(self, path):
        return self.check_read(path).read_bytes()

    def list_output(self):
        """Folders directly inside the output folder (the only directory the copilot lists)."""
        if not self.output.is_dir():
            return []
        return sorted(p for p in self.output.iterdir() if p.is_dir() and not p.is_symlink())

    def make_output_root(self):
        real = self.output
        if real.exists() and not real.is_dir():
            raise PathNotAllowed(f"{self.settings.output} exists and is not a folder.")
        real.mkdir(parents=True, exist_ok=True)
        return real

    def create_dir(self, path):
        real = self.check_new_output(path)
        real.mkdir()
        return real

    def write_new_bytes(self, path, data):
        real = self.check_new_output(path)
        with open(real, "xb") as handle:  # "x": fails if the file appeared meanwhile
            handle.write(data)
        return real

    def write_new_text(self, path, text):
        return self.write_new_bytes(path, text.encode("utf-8"))

    def write_own_text(self, path, text):
        if OWN_MARKER not in text[:4000]:
            raise ValueError("copilot-owned files must carry the marker")
        real = self.check_own_output(path)
        tmp = real.with_name(real.name + ".tmp-copilot")
        self.check_new_output(tmp)
        with open(tmp, "x", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, real)
        return real

    def state_path(self, *parts):
        path = self.settings.home.joinpath(*parts)
        real = self.check_state_write(path)
        real.parent.mkdir(parents=True, exist_ok=True)
        return real
