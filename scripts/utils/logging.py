from __future__ import annotations

from pathlib import Path


class RunLogger:
    def __init__(self, log_path: str | Path | None = None):
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")

    def info(self, message: str) -> None:
        print(message)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(message + "\n")
