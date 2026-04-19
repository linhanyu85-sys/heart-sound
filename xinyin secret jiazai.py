from __future__ import annotations

import os
from pathlib import Path


def duqu_mimi_wenjian(base_dir: Path) -> Path:
    moren = str(base_dir / ".heart_secrets")
    mimi_lujing = Path(os.getenv("HEART_SECRETS_FILE", moren)).resolve()

    if not mimi_lujing.exists():
        return mimi_lujing

    for yuanhang in mimi_lujing.read_text(encoding="utf-8").splitlines():
        hang = yuanhang.strip()
        if not hang or hang.startswith("#") or "=" not in hang:
            continue

        key, val = hang.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")

        if key and val and not os.getenv(key):
            os.environ[key] = val

    return mimi_lujing


load_secrets_file = duqu_mimi_wenjian
