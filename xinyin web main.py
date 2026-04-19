from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


def jiazai_mokuai(jiemu_mulu: Path, wenjian_ming: str, mokuai_biaoshi: str):
    mokuai_lujing = jiemu_mulu / wenjian_ming
    guige = importlib.util.spec_from_file_location(mokuai_biaoshi, mokuai_lujing)
    if guige is None or guige.loader is None:
        raise RuntimeError(f"jiazai mokuai shibai: {mokuai_lujing}")
    mokuai = importlib.util.module_from_spec(guige)
    sys.modules[mokuai_biaoshi] = mokuai
    guige.loader.exec_module(mokuai)
    return mokuai


xiangmu_mulu = Path(__file__).resolve().parent
ai_mokuai = jiazai_mokuai(xiangmu_mulu, "xinyin ai fenxi.py", "xinyin_ai_fenxi")
meiti_mokuai = jiazai_mokuai(xiangmu_mulu, "xinyin media gongju.py", "xinyin_media_gongju")
mimi_mokuai = jiazai_mokuai(xiangmu_mulu, "xinyin secret jiazai.py", "xinyin_secret_jiazai")
pinpu_mokuai = jiazai_mokuai(xiangmu_mulu, "xinyin spectrogram tu.py", "xinyin_spectrogram_tu")

XinYinFenXiFuWu = ai_mokuai.XinYinFenXiFuWu
zhuan_cheng_wav = meiti_mokuai.zhuan_cheng_wav
duqu_mimi_wenjian = mimi_mokuai.duqu_mimi_wenjian
shengcheng_pinpu_tu = pinpu_mokuai.shengcheng_pinpu_tu

mimi_lujing = duqu_mimi_wenjian(xiangmu_mulu)
jingtai_mulu = xiangmu_mulu / "static"

if os.getenv("VERCEL") == "1":
    moren_shengcheng_mulu = "/tmp/heart_generated"
else:
    moren_shengcheng_mulu = str(jingtai_mulu / "generated")

shengcheng_raw = os.getenv("HEART_GENERATED_DIR", moren_shengcheng_mulu)
shengcheng_mulu = Path(shengcheng_raw)
if not shengcheng_mulu.is_absolute():
    shengcheng_mulu = xiangmu_mulu / shengcheng_mulu

moxing_raw = os.getenv("HEART_MODEL_DIR", "models")
moxing_mulu = Path(moxing_raw)
if not moxing_mulu.is_absolute():
    moxing_mulu = xiangmu_mulu / moxing_mulu

app = FastAPI(title="Heart Sound Helper", version="1.1-pinyin")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(jingtai_mulu)), name="static")

fenxi_fuwu = XinYinFenXiFuWu(moxing_mulu=moxing_mulu)
shengcheng_mulu.mkdir(parents=True, exist_ok=True)


class DuihuaQingqiu(BaseModel):
    message: str
    context: str | None = ""


@app.get("/")
def zhuye() -> FileResponse:
    return FileResponse(
        jingtai_mulu / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/manifest.webmanifest")
def qingdan() -> FileResponse:
    return FileResponse(
        jingtai_mulu / "manifest.webmanifest",
        media_type="application/manifest+json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/service-worker.js")
def fuwu_worker() -> FileResponse:
    return FileResponse(
        jingtai_mulu / "service-worker.js",
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-cache",
            "Service-Worker-Allowed": "/",
        },
    )


@app.get("/offline.html")
def lixian_ye() -> FileResponse:
    return FileResponse(
        jingtai_mulu / "offline.html",
        media_type="text/html",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/favicon.svg")
def tubiao() -> FileResponse:
    return FileResponse(
        jingtai_mulu / "icon-heart.svg",
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/generated/{file_name}")
def qu_shengcheng_wenjian(file_name: str) -> FileResponse:
    anquan_name = Path(file_name).name
    if anquan_name != file_name:
        raise HTTPException(status_code=400, detail="file name invalid")

    lujing = shengcheng_mulu / anquan_name
    if not lujing.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(lujing)


@app.get("/api/health")
def jiankang() -> dict[str, Any]:
    return {
        "ok": True,
        "status": "ready",
        "app_name": "heart-sound-helper",
        "version": app.version,
        "ai_ready": bool(fenxi_fuwu.bailian_miyao) and fenxi_fuwu.yuancheng_llm_kaiqi,
        "secrets_file": str(mimi_lujing),
    }


@app.post("/api/assistant/chat")
def zhuli_duihua(req: DuihuaQingqiu) -> dict[str, Any]:
    wenzi = (req.message or "").strip()
    if not wenzi:
        raise HTTPException(status_code=400, detail="message empty")
    return fenxi_fuwu.shengcheng_chat_huida(message=wenzi, context=req.context or "")


@app.post("/api/analyze")
async def fenxi(audio: UploadFile = File(...), mode: str = Form("normal")) -> dict[str, Any]:
    houzhui = Path(audio.filename or "input.wav").suffix or ".wav"
    linshi_lujing: Path | None = None
    wav_lujing: Path | None = None

    try:
        with NamedTemporaryFile(delete=False, suffix=houzhui) as linshi_file:
            shuju = await audio.read()
            if not shuju:
                raise HTTPException(status_code=400, detail="uploaded file empty")
            linshi_file.write(shuju)
            linshi_lujing = Path(linshi_file.name)

        wav_lujing = zhuan_cheng_wav(linshi_lujing, shengcheng_mulu)
        jieguo = fenxi_fuwu.cong_wenjian_yuce(wav_lujing, include_ai_summary=False, mode=mode)

        tupian_name = f"{uuid.uuid4().hex}.png"
        tupian_lujing = shengcheng_mulu / tupian_name
        shengcheng_pinpu_tu(wav_lujing, tupian_lujing)

        jieguo["ai_summary"] = fenxi_fuwu.shengcheng_ai_zongjie(jieguo)
        jieguo["llm_assist"] = fenxi_fuwu.shengcheng_llm_fuzhu(jieguo)
        jieguo = fenxi_fuwu.yingyong_llm_ronghe(jieguo, jieguo["llm_assist"])
        jieguo["spectrogram_url"] = f"/generated/{tupian_name}"
        return jieguo
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"analysis failed: {e}") from e
    finally:
        if linshi_lujing and linshi_lujing.exists():
            linshi_lujing.unlink(missing_ok=True)
        if wav_lujing and linshi_lujing and wav_lujing != linshi_lujing and wav_lujing.exists():
            wav_lujing.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    duankou = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=duankou)
