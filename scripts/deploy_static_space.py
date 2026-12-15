"""Create a public-file-only release of The Talking Page for Static Spaces."""

import argparse
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "dist" / "the-talking-page-space"
ASSETS = ("index.html", "styles.css", "script.js", "runtime.js", "capture-worklet.js", "browser-worker.js")
MARKER = "<!-- the-talking-page-static-release -->"
SPACE_README = f"""---
title: The Talking Page
colorFrom: green
colorTo: green
sdk: static
app_file: index.html
pinned: false
short_description: Live transcription in your browser
models:
  - Xenova/whisper-tiny
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

{MARKER}

# The Talking Page

Open the application in a separate tab to share audio from Chrome. Create a session, select an audio source, and start transcription.

Whisper Tiny ONNX runs locally in the browser. CPU inference through WebAssembly is the default. To use your device's GPU, select **GPU (WebGPU, if available)** under **Transcription Settings**. The application falls back to the CPU when WebGPU is unavailable. The browser downloads the model and runtime on first use and stores session history and audio locally.

Live transcription displays draft text while audio is being captured. After each session, you can search the transcript and jump to timestamps, play the recording, or calculate WER, CER, and MER.

Use desktop Chrome to capture microphone and tab audio. Noise reduction uses the browser's microphone processing. Uploads are supported in formats the browser can decode.
"""


def build() -> list[str]:
    RELEASE.mkdir(parents=True, exist_ok=True)
    for filename in ASSETS:
        (RELEASE / filename).write_bytes((ROOT / "frontend" / filename).read_bytes())
    (RELEASE / "README.md").write_text(SPACE_README, encoding="utf-8")
    files = [*ASSETS, "README.md"]
    archive_path = RELEASE.with_suffix(".zip")
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for filename in files:
            archive.write(RELEASE / filename, filename)
    print(f"Static Space files: {RELEASE}", flush=True)
    print(f"ZIP: {archive_path}", flush=True)
    return files


def verify(api, repo_id: str) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        info = api.space_info(repo_id)
        if info.runtime and info.runtime.stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            raise SystemExit(f"Space status: {info.runtime.stage}. Check the Space logs.")
        if info.host:
            try:
                with urlopen(info.host, timeout=6) as response:
                    html = response.read().decode("utf-8", errors="replace")
                if "<title>The Talking Page</title>" in html:
                    print(f"Verified application: {info.host}", flush=True)
                    return
            except (OSError, URLError):
                pass
        time.sleep(4)
    raise SystemExit(f"Published, but the public app is not ready yet: https://huggingface.co/spaces/{repo_id}")


def publish(files: list[str], repo_id: str | None) -> None:
    from huggingface_hub import HfApi, get_token, hf_hub_download

    if not get_token():
        raise SystemExit("Hugging Face is not signed in. Run hf auth login in your terminal with a Write token.")
    api = HfApi()
    if not repo_id:
        repo_id = f"{api.whoami()['name']}/the-talking-page"
    if api.repo_exists(repo_id, repo_type="space"):
        info = api.space_info(repo_id)
        if info.sdk != "static":
            raise SystemExit(f"{repo_id} is not a Static Space. Choose a different --repo.")
        current_readme = hf_hub_download(repo_id, "README.md", repo_type="space")
        if MARKER not in Path(current_readme).read_text(encoding="utf-8"):
            raise SystemExit(f"{repo_id} already exists and is not managed by this deploy script. Choose a new --repo.")
    else:
        api.create_repo(repo_id, repo_type="space", space_sdk="static", private=False)
    api.upload_folder(
        folder_path=RELEASE,
        repo_id=repo_id,
        repo_type="space",
        allow_patterns=files,
        commit_message="Publish The Talking Page Static Space",
    )
    print(f"Space published: https://huggingface.co/spaces/{repo_id}", flush=True)
    verify(api, repo_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Create or update the public Static Space.")
    parser.add_argument("--repo", help="Space repo ID. Default: <active account>/the-talking-page.")
    args = parser.parse_args()
    release_files = build()
    if args.publish:
        publish(release_files, args.repo)
