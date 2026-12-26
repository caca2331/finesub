"""yt-dlp follows its newest PyPI release: asked once a day, verified, and never in a run's way."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest

from finesub_bootstrap import pypi_latest, resources
from finesub_bootstrap.models import ResourceSpec
from finesub_bootstrap.paths import AppPaths
from finesub_bootstrap.resources import ResourceManager


def _wheel(directory: Path, version: str) -> tuple[Path, dict]:
    path = directory / f"yt_dlp-{version}-py3-none-any.whl"
    with ZipFile(path, "w") as archive:
        archive.writestr("yt_dlp/__init__.py", version)
    body = path.read_bytes()
    return path, {"url": f"https://files.test/{path.name}", "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def _payload(version: str, asset: dict, *, python: str = ">=3.11", yanked: bool = False) -> dict:
    return {
        "info": {"version": version, "requires_python": python},
        "urls": [{
            "filename": f"yt_dlp-{version}-py3-none-any.whl", "url": asset["url"], "size": asset["size"],
            "digests": {"sha256": asset["sha256"]}, "yanked": yanked,
        }],
    }


@pytest.fixture
def pypi(tmp_path, monkeypatch):
    """A PyPI whose newest release each test sets; `asked` counts the questions."""

    class Pypi:
        asked = 0
        answer: dict | Exception = httpx.ConnectError("offline")
        files: dict[str, Path] = {}

        def release(self, version: str, **kwargs) -> None:
            path, asset = _wheel(tmp_path, version)
            self.files = {**self.files, asset["url"]: path}
            self.answer = _payload(version, asset, **kwargs)

    fake = Pypi()

    def get_json(url):
        fake.asked += 1
        if isinstance(fake.answer, Exception):
            raise fake.answer
        return fake.answer

    def download(asset, destination, progress, *, should_pause=None):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(fake.files[asset.url].read_bytes())
        return destination

    monkeypatch.setattr(pypi_latest, "_get_json", get_json)
    monkeypatch.setattr(resources, "download_asset", download)
    return fake


def _spec(pypi, tmp_path, version: str = "2026.8.19") -> ResourceSpec:
    path, asset = _wheel(tmp_path, version)
    pypi.files = {**pypi.files, asset["url"]: path}
    return ResourceSpec(
        id="yt-dlp", version=version, destination="runtime", directory="yt-dlp", archive_type="zip",
        required_files=["yt_dlp/__init__.py"], asset=asset, follows_pypi="yt-dlp",
    )


def _install(manager: ResourceManager) -> str:
    manager.follow_upstream("yt-dlp")
    manager.install("yt-dlp", lambda progress: None)
    return (manager.active_path("yt-dlp") / "yt_dlp" / "__init__.py").read_text(encoding="utf-8")


def test_the_newest_release_is_installed_and_asked_about_once_a_day(tmp_path, pypi, monkeypatch) -> None:
    paths, spec = AppPaths.for_root(tmp_path / "data"), _spec(pypi, tmp_path)
    clock = [1_800_000_000.0]
    monkeypatch.setattr(pypi_latest.time, "time", lambda: clock[0])
    pypi.release("2026.12.12")

    assert _install(ResourceManager(paths, [spec])) == "2026.12.12"
    pypi.release("2026.12.20")
    # Another process the same day: what is installed is current, not a newer thing to be taken back to the manifest's.
    again = ResourceManager(paths, [spec])
    assert again.status("yt-dlp").state == "ready"
    assert _install(again) == "2026.12.12" and pypi.asked == 1

    clock[0] += 25 * 3600
    assert _install(ResourceManager(paths, [spec])) == "2026.12.20" and pypi.asked == 2


def test_the_version_before_stays_for_a_run_still_using_it(tmp_path, pypi, monkeypatch) -> None:
    paths, spec = AppPaths.for_root(tmp_path / "data"), _spec(pypi, tmp_path)
    clock = [1_800_000_000.0]
    monkeypatch.setattr(pypi_latest.time, "time", lambda: clock[0])
    for version in ("2026.12.12", "2026.12.20", "2026.12.28"):
        pypi.release(version)
        assert _install(ResourceManager(paths, [spec])) == version
        clock[0] += 25 * 3600
        (paths.runtime / "yt-dlp" / f"{version}.staging").mkdir(exist_ok=True)  # left by a killed install

    kept = {entry.name for entry in (paths.runtime / "yt-dlp").iterdir() if entry.is_dir()}
    assert {"2026.12.20", "2026.12.28"} <= kept and "2026.12.12" not in kept


@pytest.mark.parametrize("trouble", ["offline", "too new a Python", "yanked", "older", "nonsense"])
def test_without_a_usable_answer_the_manifests_release_is_used(tmp_path, pypi, trouble) -> None:
    if trouble == "too new a Python":
        pypi.release("2027.1.1", python=">=3.13")
    elif trouble == "yanked":
        pypi.release("2027.1.1", yanked=True)
    elif trouble == "older":
        pypi.release("2026.1.1")
    elif trouble == "nonsense":
        pypi.answer = {"info": None}
    paths, spec = AppPaths.for_root(tmp_path / "data"), _spec(pypi, tmp_path)

    assert _install(ResourceManager(paths, [spec])) == "2026.8.19"
    assert _install(ResourceManager(paths, [spec])) == "2026.8.19" and pypi.asked == 1  # not again today
