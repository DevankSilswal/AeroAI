import hashlib
import json

from scripts.promote_candidate import promote


def _write_model(directory, model_bytes=b"candidate-model", gate=None):
    directory.mkdir(parents=True)
    model = directory / "model.json"
    model.write_bytes(model_bytes)
    metadata = {
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "gate": gate or {"promote": True},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))


def _write_champion(directory, model_bytes=b"old-champion"):
    _write_model(directory, model_bytes, {"promote": True})


def test_failed_gate_retains_existing_champion(tmp_path):
    candidate = tmp_path / "candidate"
    champion = tmp_path / "champion"
    report = tmp_path / "training.json"
    result = tmp_path / "result.json"
    _write_model(candidate)
    _write_champion(champion)
    report.write_text(json.dumps({"gate": {"promote": False}}))

    assert promote(candidate, champion, report, result) is False
    assert (champion / "model.json").read_bytes() == b"old-champion"
    assert json.loads(result.read_text())["champion_available"] is True


def test_passing_gate_promotes_checksum_verified_candidate(tmp_path):
    candidate = tmp_path / "candidate"
    champion = tmp_path / "champion"
    report = tmp_path / "training.json"
    result = tmp_path / "result.json"
    _write_model(candidate)
    _write_champion(champion)
    report.write_text(json.dumps({"gate": {"promote": True, "forced": False}}))

    assert promote(candidate, champion, report, result) is True
    assert (champion / "model.json").read_bytes() == b"candidate-model"
    assert json.loads(result.read_text())["promoted"] is True


def test_checksum_mismatch_never_promotes(tmp_path):
    candidate = tmp_path / "candidate"
    champion = tmp_path / "champion"
    report = tmp_path / "training.json"
    result = tmp_path / "result.json"
    _write_model(candidate)
    _write_champion(champion)
    metadata_path = candidate / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["model_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata))
    report.write_text(json.dumps({"gate": {"promote": True}}))

    assert promote(candidate, champion, report, result) is False
    assert (champion / "model.json").read_bytes() == b"old-champion"
