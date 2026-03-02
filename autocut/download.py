from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ensure_dir
from .pairs import Pair, pair_raw_dir


@dataclass(slots=True)
class DownloadOptions:
    cookies_from_browser: str | None = None
    cookies_file: str | None = None
    retries: int = 10
    js_runtimes: str | None = "node"
    format_selector: str = "bv*+ba/b"


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _base_cmd(url: str, out_path: Path, opts: DownloadOptions) -> list[str]:
    cmd = [
        "yt-dlp",
        "-f",
        opts.format_selector,
        "--merge-output-format",
        "mp4",
        "--retries",
        str(opts.retries),
        "--fragment-retries",
        str(opts.retries),
        "-o",
        str(out_path),
    ]
    if opts.js_runtimes:
        cmd.extend(["--js-runtimes", opts.js_runtimes])
    if opts.cookies_from_browser:
        cmd.extend(["--cookies-from-browser", opts.cookies_from_browser])
    if opts.cookies_file:
        cmd.extend(["--cookies", opts.cookies_file])
    cmd.append(url)
    return cmd


def _command_variants(url: str, out_path: Path, opts: DownloadOptions) -> list[list[str]]:
    base = _base_cmd(url, out_path, opts)
    variants = [base]

    # YouTube 403 우회용 extractor client fallback.
    variants.append(
        base[:-1]
        + [
            "--extractor-args",
            "youtube:player_client=android,web",
            base[-1],
        ]
    )
    return variants


def download_video(url: str, out_path: Path, opts: DownloadOptions | None = None) -> None:
    ensure_dir(out_path.parent)
    opts = opts or DownloadOptions()

    last_err: subprocess.CalledProcessError | None = None
    for cmd in _command_variants(url=url, out_path=out_path, opts=opts):
        try:
            _run(cmd)
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc

    advice = (
        "Download failed after retries. Try one of:\n"
        "1) pip install -U yt-dlp\n"
        "2) --cookies-from-browser chrome (or safari/firefox)\n"
        "3) --cookies-file /path/to/cookies.txt"
    )
    raise RuntimeError(f"{advice}\nURL: {url}\nOUT: {out_path}") from last_err


def download_pairs(
    pairs: list[Pair],
    raw_root: str | Path,
    force: bool = False,
    opts: DownloadOptions | None = None,
    continue_on_error: bool = True,
) -> dict[str, Any]:
    raw_root = Path(raw_root)
    ensure_dir(raw_root)
    opts = opts or DownloadOptions()
    report: dict[str, Any] = {"pairs": []}

    for pair in pairs:
        pdir = pair_raw_dir(raw_root, pair.id)
        ensure_dir(pdir)

        live_out = pdir / "live.mp4"
        edited_out = pdir / "edited.mp4"

        status = {"pair_id": pair.id, "live": "skipped", "edited": "skipped", "status": "ok"}
        try:
            if force or not live_out.exists():
                download_video(pair.live, live_out, opts=opts)
                status["live"] = "downloaded"
            else:
                status["live"] = "exists"

            if force or not edited_out.exists():
                download_video(pair.edited, edited_out, opts=opts)
                status["edited"] = "downloaded"
            else:
                status["edited"] = "exists"
        except Exception as exc:
            status["status"] = "failed"
            status["error"] = str(exc)
            report["pairs"].append(status)
            if not continue_on_error:
                raise
            continue

        report["pairs"].append(status)

    report["num_failed"] = sum(1 for x in report["pairs"] if x["status"] != "ok")
    report["num_ok"] = sum(1 for x in report["pairs"] if x["status"] == "ok")
    return report
