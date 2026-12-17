from __future__ import annotations

import pytest
from pydantic import ValidationError

from finesub_bootstrap.asset_resolve import AssetResolutionError, resolve_asset
from finesub_bootstrap.http_client import NetworkRoute
from finesub_bootstrap.models import DownloadAsset, ResolvableAsset, ResourceSpec


DIGEST = "c0e252e6dcb2719907138fe6f01216d895cb442c3197833b1015f14e66f8b4b3"
RELEASE = "https://github.com/BtbN/FFmpeg-Builds/releases/tag/latest"
PATTERN = r"ffmpeg-n9\.\d+-latest-win64-gpl-9\.\d+\.zip"
ASSET_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
    "ffmpeg-n9.1-latest-win64-gpl-9.1.zip"
)


def _ffmpeg() -> ResolvableAsset:
    return ResolvableAsset(
        release=RELEASE, name_pattern=PATTERN, digest_from="github-release-api"
    )


class _Response:
    def __init__(self, payload, *, status_code: int = 200, headers=None) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise AssertionError("raise_for_status should not decide these cases")

    def json(self):
        return self._payload


@pytest.fixture
def api(monkeypatch):
    """Serve one canned API response and record the endpoint that was asked for."""

    calls: list[str] = []

    def install(response: _Response) -> list[str]:
        class Client:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def get(self, endpoint: str):
                calls.append(endpoint)
                return response

        monkeypatch.setattr(
            "finesub_bootstrap.asset_resolve.network_routes",
            lambda: [NetworkRoute("直连", None)],
        )
        monkeypatch.setattr(
            "finesub_bootstrap.asset_resolve.create_client",
            lambda route, *, timeout, headers=None: Client(),
        )
        return calls

    return install


def _entry(
    name: str,
    *,
    digest: str | None = DIGEST,
    size: int | None = 147007158,
    state: str = "uploaded",
):
    entry: dict = {"name": name, "state": state}
    if digest is not None:
        entry["digest"] = f"sha256:{digest}"
    if size is not None:
        entry["size"] = size
    return entry


def _release(*entries: dict):
    return _Response({"assets": [{"name": "unrelated.zip"}, *entries]})


def test_a_pinned_asset_is_returned_untouched_without_asking_anyone(api) -> None:
    # Every resource but one is pinned; resolution must be free for them, not an
    # API call each provisioning run.
    calls = api(_release(_entry("ffmpeg-n9.1-latest-win64-gpl-9.1.zip")))
    pinned = DownloadAsset(url=ASSET_URL, size=10, sha256="a" * 64)

    assert resolve_asset(pinned) is pinned
    assert calls == []


def test_the_file_digest_and_size_come_from_the_release_api(api) -> None:
    # The other major line and the lgpl variant sit under the same tag; only the
    # n9 gpl build matches.
    calls = api(
        _release(
            _entry("ffmpeg-n8.1-latest-win64-gpl-8.1.zip", digest="b" * 64),
            _entry("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip", digest="c" * 64),
            _entry("ffmpeg-n9.1-latest-win64-gpl-9.1.zip"),
            _entry("ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip", digest="d" * 64),
        )
    )

    resolved = resolve_asset(_ffmpeg())

    assert isinstance(resolved, DownloadAsset)
    assert resolved.url == ASSET_URL
    assert resolved.sha256 == DIGEST
    assert resolved.size == 147007158
    # `/releases/tags/latest`, never `/releases/latest`: BtbN's tag is literally
    # named "latest", which is not the same thing as "the newest release".
    assert calls == [
        "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/tags/latest"
    ]


def test_a_new_minor_is_followed_without_a_manifest_change(api) -> None:
    # What the pattern is for: upstream moving 9.1 -> 9.2 deleted the 9.1 file,
    # and a pinned name 404'd every fresh install of a shipped version.
    api(_release(_entry("ffmpeg-n9.2-latest-win64-gpl-9.2.zip")))

    assert resolve_asset(_ffmpeg()).url.endswith("ffmpeg-n9.2-latest-win64-gpl-9.2.zip")


def test_of_two_matching_builds_the_higher_version_wins_numerically(api) -> None:
    # Both exist for the minutes a new line is being uploaded. Compared as
    # numbers, so 9.10 is not taken for older than 9.9.
    api(
        _release(
            _entry("ffmpeg-n9.10-latest-win64-gpl-9.10.zip", digest="e" * 64),
            _entry("ffmpeg-n9.9-latest-win64-gpl-9.9.zip"),
        )
    )

    resolved = resolve_asset(_ffmpeg())

    assert resolved.url.endswith("ffmpeg-n9.10-latest-win64-gpl-9.10.zip")
    assert resolved.sha256 == "e" * 64


@pytest.mark.parametrize(
    "unfinished",
    [{"state": "open", "digest": None}, {"state": "uploaded", "digest": None}],
    ids=["still-uploading", "no-digest-yet"],
)
def test_a_newer_build_that_is_not_ready_loses_to_the_finished_one(
    api, unfinished: dict
) -> None:
    # A new minor is listed while it uploads, before GitHub has a digest for it.
    # Taking it would fail the install; the finished older one is fine.
    api(
        _release(
            _entry("ffmpeg-n9.2-latest-win64-gpl-9.2.zip", **unfinished),
            _entry("ffmpeg-n9.1-latest-win64-gpl-9.1.zip"),
        )
    )

    resolved = resolve_asset(_ffmpeg())

    assert resolved.url == ASSET_URL
    assert resolved.sha256 == DIGEST


def test_a_percent_encoded_tag_is_asked_for_by_its_real_name(api) -> None:
    # Our own CT2 wheel lives under `ct2-4.8.1+finesub0.4.0`, where the `+` is
    # `%2B` in the URLs but must not become `%252B` in the API path.
    calls = api(_release(_entry("ctranslate2.whl")))

    resolved = resolve_asset(
        ResolvableAsset(
            release=(
                "https://github.com/caca2331/finesub/releases/tag/"
                "ct2-4.8.1%2Bfinesub0.4.0"
            ),
            name_pattern=r"ctranslate2\.whl",
            digest_from="github-release-api",
        )
    )

    assert calls == [
        "https://api.github.com/repos/caca2331/finesub/releases/tags/"
        "ct2-4.8.1%2Bfinesub0.4.0"
    ]
    assert resolved.url == (
        "https://github.com/caca2331/finesub/releases/download/"
        "ct2-4.8.1%2Bfinesub0.4.0/ctranslate2.whl"
    )


def test_a_tag_with_no_matching_file_names_the_pattern_in_the_error(api) -> None:
    # The day upstream drops the n9 line altogether: what to change is the major
    # the pattern names.
    api(_release(_entry("ffmpeg-n10.0-latest-win64-gpl-10.0.zip")))

    with pytest.raises(AssetResolutionError, match=r"ffmpeg-n9"):
        resolve_asset(_ffmpeg())


def test_the_pattern_must_match_the_whole_name(api) -> None:
    api(_release(_entry("ffmpeg-n9.1-latest-win64-gpl-9.1.zip.sha256")))

    with pytest.raises(AssetResolutionError):
        resolve_asset(_ffmpeg())


def test_an_asset_without_a_recorded_digest_refuses_rather_than_trusting_it(
    api,
) -> None:
    # GitHub only started recording digests recently, so an old asset can answer
    # without one. There is nothing safe to fall back to.
    api(_release(_entry("ffmpeg-n9.1-latest-win64-gpl-9.1.zip", digest=None)))

    with pytest.raises(AssetResolutionError, match="摘要"):
        resolve_asset(_ffmpeg())


def test_a_spent_rate_limit_reads_as_come_back_later(api) -> None:
    api(
        _Response(
            {"message": "API rate limit exceeded"},
            status_code=403,
            headers={"x-ratelimit-remaining": "0"},
        )
    )

    with pytest.raises(AssetResolutionError, match="速率限制"):
        resolve_asset(_ffmpeg())


@pytest.mark.parametrize(
    "release",
    [
        "https://example.invalid/releases/tag/latest",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/x.zip",
        "https://github.com/BtbN/FFmpeg-Builds/releases/latest",
    ],
)
def test_a_release_that_is_not_a_github_release_page_is_a_manifest_error(
    release: str,
) -> None:
    with pytest.raises(ValidationError, match="releases/tag"):
        ResolvableAsset(
            release=release, name_pattern=PATTERN, digest_from="github-release-api"
        )


def test_a_pattern_that_does_not_compile_is_a_manifest_error() -> None:
    with pytest.raises(ValidationError, match="name_pattern"):
        ResolvableAsset(
            release=RELEASE, name_pattern="ffmpeg-n9(", digest_from="github-release-api"
        )


def test_a_half_filled_asset_entry_is_a_validation_error() -> None:
    # `extra="forbid"` on both shapes is what discriminates them, so a pin with a
    # `digest_from` bolted on -- or a size with no digest -- must not validate as
    # either. Otherwise "which of the two is this" becomes a silent guess.
    def spec(asset: dict) -> dict:
        return {
            "id": "ffmpeg",
            "version": "n9-latest",
            "destination": "runtime",
            "directory": "ffmpeg",
            "archive_type": "zip",
            "required_files": ["bin/ffmpeg.exe"],
            "asset": asset,
        }

    resolvable = {
        "release": RELEASE,
        "name_pattern": PATTERN,
        "digest_from": "github-release-api",
    }
    ResourceSpec.model_validate(spec(resolvable))
    for asset in (
        {"url": ASSET_URL, "size": 1, "digest_from": "github-release-api"},
        {"url": ASSET_URL, "size": 1},
        {"url": ASSET_URL, "sha256": "a" * 64, "digest_from": "github-release-api"},
        {"url": ASSET_URL},
        {**resolvable, "size": 1},
        {**resolvable, "url": ASSET_URL},
        {"release": RELEASE, "digest_from": "github-release-api"},
        {"release": RELEASE, "name_pattern": PATTERN},
    ):
        with pytest.raises(ValidationError):
            ResourceSpec.model_validate(spec(asset))
