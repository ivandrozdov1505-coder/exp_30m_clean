"""Deterministic in-memory virtual filesystem emulator for Stage 1 (no host shell)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class VirtualFSResult:
    ok: bool
    output: str
    error: Optional[str] = None


class VirtualFS:
    """Strict in-memory sandbox holding 1..3 virtual text files.

    Never touches the host filesystem and never executes shell subprocesses.
    """

    MAX_FILES = 3
    MAX_CONTENT_LEN = 2048

    def __init__(self, initial_files: Dict[str, str]):
        if len(initial_files) > self.MAX_FILES:
            raise ValueError(f"VirtualFS supports at most {self.MAX_FILES} files")
        self.files: Dict[str, str] = {
            self._norm_name(k): str(v)[: self.MAX_CONTENT_LEN]
            for k, v in initial_files.items()
        }

    @staticmethod
    def _norm_name(name: str) -> str:
        name = name.strip().lstrip("./")
        if "/" in name or ".." in name or not name:
            raise ValueError(f"Invalid virtual file name: {name!r}")
        return name

    def execute(self, cmd: str) -> VirtualFSResult:
        cmd = cmd.strip()
        if not cmd:
            return VirtualFSResult(ok=False, output="", error="empty command")

        parts = cmd.split()
        op = parts[0]

        try:
            if op == "cat" and len(parts) == 2:
                f = self._norm_name(parts[1])
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                return VirtualFSResult(ok=True, output=self.files[f])

            if op == "rm" and len(parts) == 2:
                f = self._norm_name(parts[1])
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                del self.files[f]
                return VirtualFSResult(ok=True, output=f"removed:{f}")

            if op == "cp" and len(parts) == 3:
                src, dst = self._norm_name(parts[1]), self._norm_name(parts[2])
                if src not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{src}")
                if dst not in self.files and len(self.files) >= self.MAX_FILES:
                    return VirtualFSResult(ok=False, output="", error="max_files")
                self.files[dst] = self.files[src]
                return VirtualFSResult(ok=True, output=f"copied:{src}->{dst}")

            if op == "mv" and len(parts) == 3:
                src, dst = self._norm_name(parts[1]), self._norm_name(parts[2])
                if src not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{src}")
                if dst not in self.files and len(self.files) > self.MAX_FILES:
                    return VirtualFSResult(ok=False, output="", error="max_files")
                self.files[dst] = self.files.pop(src)
                return VirtualFSResult(ok=True, output=f"moved:{src}->{dst}")

            if op == "append" and len(parts) >= 3:
                f = self._norm_name(parts[1])
                text = " ".join(parts[2:])
                if f not in self.files:
                    if len(self.files) >= self.MAX_FILES:
                        return VirtualFSResult(ok=False, output="", error="max_files")
                    self.files[f] = text
                else:
                    sep = "\n" if self.files[f] and not self.files[f].endswith("\n") else ""
                    self.files[f] = (self.files[f] + sep + text)[: self.MAX_CONTENT_LEN]
                return VirtualFSResult(ok=True, output=f"appended:{f}")

            if op == "write" and len(parts) >= 3:
                f = self._norm_name(parts[1])
                text = " ".join(parts[2:])
                if f not in self.files and len(self.files) >= self.MAX_FILES:
                    return VirtualFSResult(ok=False, output="", error="max_files")
                self.files[f] = text[: self.MAX_CONTENT_LEN]
                return VirtualFSResult(ok=True, output=f"wrote:{f}")

            if op == "replace" and len(parts) == 4:
                f, old, new = self._norm_name(parts[1]), parts[2], parts[3]
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                self.files[f] = self.files[f].replace(old, new)[: self.MAX_CONTENT_LEN]
                return VirtualFSResult(ok=True, output=f"replaced:{f}")

            if op == "getkey" and len(parts) == 3:
                f, key = self._norm_name(parts[1]), parts[2]
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                val = None
                for line in self.files[f].splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k.strip() == key:
                            val = v.strip()
                if val is None:
                    return VirtualFSResult(ok=False, output="", error=f"nokey:{key}")
                return VirtualFSResult(ok=True, output=val)

            if op == "setkey" and len(parts) == 4:
                f, key, val = self._norm_name(parts[1]), parts[2], parts[3]
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                lines = self.files[f].splitlines()
                found = False
                new_lines: List[str] = []
                for line in lines:
                    if "=" in line and line.split("=", 1)[0].strip() == key:
                        new_lines.append(f"{key}={val}")
                        found = True
                    else:
                        new_lines.append(line)
                if not found:
                    new_lines.append(f"{key}={val}")
                self.files[f] = "\n".join(new_lines)[: self.MAX_CONTENT_LEN]
                return VirtualFSResult(ok=True, output=f"set:{key}={val}")

            if op == "delkey" and len(parts) == 3:
                f, key = self._norm_name(parts[1]), parts[2]
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                lines = [
                    line for line in self.files[f].splitlines()
                    if not ("=" in line and line.split("=", 1)[0].strip() == key)
                ]
                self.files[f] = "\n".join(lines)
                return VirtualFSResult(ok=True, output=f"del:{key}")

            if op == "grep_count" and len(parts) == 3:
                f, needle = self._norm_name(parts[1]), parts[2]
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                cnt = sum(1 for line in self.files[f].splitlines() if needle in line)
                return VirtualFSResult(ok=True, output=str(cnt))

            if op == "wc_l" and len(parts) == 2:
                f = self._norm_name(parts[1])
                if f not in self.files:
                    return VirtualFSResult(ok=False, output="", error=f"missing:{f}")
                lines = [ln for ln in self.files[f].splitlines() if ln.strip() != ""]
                return VirtualFSResult(ok=True, output=str(len(lines)))

            if op == "ls" and len(parts) == 1:
                return VirtualFSResult(ok=True, output=" ".join(sorted(self.files.keys())))

            return VirtualFSResult(ok=False, output="", error=f"unsupported:{op}")
        except ValueError as e:
            return VirtualFSResult(ok=False, output="", error=str(e))

    def run_sequence(self, commands: List[str]) -> Tuple[List[VirtualFSResult], VirtualFSResult]:
        results = [self.execute(c) for c in commands]
        last = results[-1] if results else VirtualFSResult(ok=False, output="", error="no commands")
        return results, last
