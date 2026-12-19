"""Isolated simulation history. No exchange interface or live journal overrides."""
import os
from pathlib import Path

from kalshi_toolbox.risk import risk_governor
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.records import append_locked, read_records, writer_lock


class ReplayJournal:
    """Archive verified simulated requests once, without rescanning the full history."""

    def __init__(self, workdir: Path):
        self.work = workdir.resolve()
        for runtime in (
            risk_governor.resolve_state_path().parent,
            Path(risk_governor.DEFAULT_STATE_PATH).parent,
            Path("data/runtime"),
        ):
            if self.work.is_relative_to(runtime.resolve()):
                raise ValueError("An account runtime directory cannot be used for replay")
        self.work.mkdir(mode=0o700, parents=True, exist_ok=True)
        allowed = {"TRADING_HALTED", "edge_policy.json"}
        if any(
            p.name not in allowed or p.is_symlink() or not p.is_file() for p in self.work.iterdir()
        ):
            raise ValueError("Choose a fresh replay directory")
        self.history = self.work / "decision_journal.jsonl"
        self.pending = self.work / ".simulation-request.jsonl"
        try:
            # Exactly one simulator may claim a workspace.
            fd = os.open(self.history, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise ValueError("Choose a fresh replay directory") from None
        os.close(fd)
        self.version = self._version()
        self.requests, self.orders = set(), set()

    def _version(self):
        info = self.history.lstat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def archive(self, response: dict) -> None:
        """Check one staging journal. Unknown evidence invalidates the replay."""
        if not self.pending.exists():
            reason = response.get("reason", "")
            if response.get("ok") or reason.startswith("journal_") or reason == "pending_order":
                raise ValueError("Missing simulated receipt")
            return
        with writer_lock(self.pending):
            self._archive_locked(response)

    def _archive_locked(self, response: dict) -> None:
        rows = read_records(self.pending)
        if len(rows) != 1 or rows[0].get("submission_route") != "simulation":
            raise ValueError("Malformed simulated receipt")
        row = rows[0]
        with writer_lock(self.history):
            if self._version() != self.version:
                raise ValueError("Replay history changed during simulation")
            append_locked(self.history, rows)
            self.version = self._version()

        order = row.get("order_id")
        request = identifier(row.get("client_order_id"))
        if (
            not response.get("ok")
            or not response.get("journaled")
            or row.get("status") == "pending"
            or not order
            or order != response.get("order_id")
            or order in self.orders
            or request in self.requests
        ):
            raise ValueError("Unconfirmed simulated receipt")
        self.requests.add(request)
        self.orders.add(order)
        # This staging file was created in our exclusively claimed simulation
        # directory. Only retire it after archiving the receipt and syncing it.
        self.pending.unlink()
