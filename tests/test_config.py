from pathlib import Path

import aeroai.config as cfgmod


def _fake_install(monkeypatch):
    monkeypatch.setattr(cfgmod, "__file__", "/usr/lib/python3.12/site-packages/aeroai/config.py")


def test_env_var_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("AEROAI_PROJECT_ROOT", str(tmp_path))
    assert cfgmod._find_root() == tmp_path.resolve()


def test_installed_package_falls_back_to_cwd(monkeypatch, tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text("paths: {}\n")
    monkeypatch.delenv("AEROAI_PROJECT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    _fake_install(monkeypatch)
    assert cfgmod._find_root() == tmp_path.resolve()


def test_source_checkout_is_found_without_env(monkeypatch):
    monkeypatch.delenv("AEROAI_PROJECT_ROOT", raising=False)
    root = cfgmod._find_root()
    assert (Path(root) / "configs" / "config.yaml").exists()
