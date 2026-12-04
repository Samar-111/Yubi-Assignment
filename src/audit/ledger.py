"""Cryptographic SHA-256 hash-chained audit ledger with Merkle tree batch roots."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

from src.domain.models import CallAuditResult

_GENESIS_HASH = "0" * 64


def _sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def compute_merkle_root(hashes: list[str]) -> str:
    """Compute binary SHA-256 Merkle root over a list of hex digests."""
    if not hashes:
        return _GENESIS_HASH
    layer = list(hashes)
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        next_layer: list[str] = []
        for i in range(0, len(layer), 2):
            next_layer.append(_sha256_hex(layer[i] + "|" + layer[i + 1]))
        layer = next_layer
    return layer[0]


@dataclass(slots=True, frozen=True)
class AuditEntry:
    """Compact immutable audit log entry linked into the cryptographic hash chain."""

    seq: int
    call_id: str
    agent_version: str
    is_compliant: bool
    overall_action: str
    violation_count: int
    payload_digest: str
    prev_hash: str
    record_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "call_id": self.call_id,
            "agent_version": self.agent_version,
            "is_compliant": self.is_compliant,
            "overall_action": self.overall_action,
            "violation_count": self.violation_count,
            "payload_digest": self.payload_digest,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
        }


class TamperEvidentLedger:
    """Append-only SHA-256 hash-chained ledger for 100k/day compliance verification."""

    def __init__(self, max_retained_details: int = 500) -> None:
        self.entries: list[AuditEntry] = []
        self.flagged_details: list[dict[str, object]] = []
        self._max_retained_details = max_retained_details
        self._head_hash = _GENESIS_HASH
        self._lock = threading.Lock()

    def append(self, result: CallAuditResult) -> AuditEntry:
        """Append a call audit result and advance the cryptographic hash chain."""
        summary = result.to_dict(include_turns=False)
        canonical_payload = json.dumps(summary, sort_keys=True, separators=(",", ":"))
        payload_digest = _sha256_hex(canonical_payload)

        with self._lock:
            seq = len(self.entries)
            prev = self._head_hash
            record_hash = _sha256_hex(
                f"{seq}|{result.call_id}|{result.agent_version}|{int(result.is_compliant)}|"
                f"{result.overall_action.value}|{len(result.violations)}|{payload_digest}|{prev}"
            )
            entry = AuditEntry(
                seq=seq,
                call_id=result.call_id,
                agent_version=result.agent_version,
                is_compliant=result.is_compliant,
                overall_action=result.overall_action.value,
                violation_count=len(result.violations),
                payload_digest=payload_digest,
                prev_hash=prev,
                record_hash=record_hash,
            )
            self.entries.append(entry)
            self._head_hash = record_hash

            if (not result.is_compliant or result.escalated_tier3) and len(self.flagged_details) < self._max_retained_details:
                self.flagged_details.append(result.to_dict(include_turns=True))
            return entry

    def verify_chain(self) -> tuple[bool, int | None]:
        """Verify integrity of every entry in the ledger. Returns (valid, first_bad_seq)."""
        with self._lock:
            expected_prev = _GENESIS_HASH
            for idx, entry in enumerate(self.entries):
                if entry.seq != idx or entry.prev_hash != expected_prev:
                    return False, idx
                recomputed = _sha256_hex(
                    f"{entry.seq}|{entry.call_id}|{entry.agent_version}|{int(entry.is_compliant)}|"
                    f"{entry.overall_action}|{entry.violation_count}|{entry.payload_digest}|{entry.prev_hash}"
                )
                if recomputed != entry.record_hash:
                    return False, idx
                expected_prev = entry.record_hash
            return True, None

    def merkle_root(self) -> str:
        """Compute Merkle root over all chained record hashes."""
        with self._lock:
            return compute_merkle_root([e.record_hash for e in self.entries])

    def export_jsonl(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, out_path.open("w", encoding="utf-8") as f:
            for entry in self.entries:
                f.write(json.dumps(entry.to_dict(), separators=(",", ":")) + "\n")
        return out_path
