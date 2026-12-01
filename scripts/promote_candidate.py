"""Promote a verified candidate, otherwise retain the restored champion."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def promote(candidate_dir: Path, champion_dir: Path, report_path: Path, result_path: Path) -> bool:
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    gate = report.get("gate", {})
    candidate_model = candidate_dir / "model.json"
    candidate_meta = candidate_dir / "metadata.json"
    promoted = False
    reason = "No candidate was produced; existing champion retained."

    if candidate_model.is_file() and candidate_meta.is_file():
        meta = json.loads(candidate_meta.read_text())
        meta_gate = meta.get("gate", {})
        actual_hash = sha256(candidate_model)
        expected_hash = meta.get("model_sha256")
        eligible = (
            gate.get("promote") is True
            and meta_gate.get("promote") is True
            and not gate.get("forced", False)
            and not meta_gate.get("forced", False)
            and expected_hash == actual_hash
        )
        if eligible:
            champion_dir.mkdir(parents=True, exist_ok=True)
            tmp_model = champion_dir / ".model.json.tmp"
            tmp_meta = champion_dir / ".metadata.json.tmp"
            shutil.copy2(candidate_model, tmp_model)
            shutil.copy2(candidate_meta, tmp_meta)
            if sha256(tmp_model) != expected_hash:
                tmp_model.unlink(missing_ok=True)
                tmp_meta.unlink(missing_ok=True)
                raise RuntimeError("Candidate checksum changed during promotion.")
            os.replace(tmp_model, champion_dir / "model.json")
            os.replace(tmp_meta, champion_dir / "metadata.json")
            promoted = True
            reason = "Candidate passed the statistical gate and SHA256 verification."
        else:
            reason = "Candidate rejected: gate failed, forced promotion, or checksum mismatch."
    elif gate.get("promote") is True:
        reason = "Gate passed but candidate files are missing; existing champion retained."

    champion_model = champion_dir / "model.json"
    champion_meta = champion_dir / "metadata.json"
    champion_valid = False
    if champion_model.is_file() and champion_meta.is_file():
        champion_metadata = json.loads(champion_meta.read_text())
        champion_valid = champion_metadata.get("model_sha256") == sha256(champion_model)

    result = {
        "promoted": promoted,
        "reason": reason,
        "champion_available": champion_valid,
        "champion_sha256": sha256(champion_model) if champion_valid else None,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2))
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"promoted={str(promoted).lower()}\n")
            stream.write(f"champion_available={str(champion_valid).lower()}\n")
    print(json.dumps(result, indent=2))
    if not champion_valid:
        raise RuntimeError("No valid champion is available after the promotion decision.")
    return promoted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, default=Path("models/candidate"))
    parser.add_argument("--champion-dir", type=Path, default=Path("models/champion"))
    parser.add_argument("--report", type=Path, default=Path("data/monitoring/training_report.json"))
    parser.add_argument(
        "--result", type=Path, default=Path("data/monitoring/promotion_result.json")
    )
    args = parser.parse_args()
    promoted = promote(args.candidate_dir, args.champion_dir, args.report, args.result)
    status_path = args.result.parent / "pipeline_status.json"
    if status_path.exists():
        from datetime import datetime
        from zoneinfo import ZoneInfo

        now_iso = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
        payload = json.loads(status_path.read_text(encoding="utf-8"))
        payload.setdefault("stages", {})["promotion"] = {
            "status": "success" if promoted else "skipped",
            "updated_at_ist": now_iso,
            "details": json.loads(args.result.read_text(encoding="utf-8")),
        }
        payload["last_updated_ist"] = now_iso
        status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
