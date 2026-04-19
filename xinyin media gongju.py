from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

import imageio_ffmpeg


def zhuan_cheng_wav(input_path: Path, work_dir: Path) -> Path:
    if input_path.suffix.lower() == ".wav":
        return input_path

    out_lujing = work_dir / f"{uuid.uuid4().hex}.wav"
    ffmpeg_lujing = imageio_ffmpeg.get_ffmpeg_exe()

    mingling = [
        ffmpeg_lujing,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "22050",
        "-f",
        "wav",
        str(out_lujing),
    ]

    p = subprocess.run(mingling, capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError("cannot decode this media file")

    if not out_lujing.exists() or out_lujing.stat().st_size == 0:
        raise ValueError("ffmpeg output is empty")

    return out_lujing


convert_to_wav = zhuan_cheng_wav
