from __future__ import annotations

import importlib.util
import json
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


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
tezheng_mokuai = jiazai_mokuai(xiangmu_mulu, "xinyin audio tezheng.py", "xinyin_audio_tezheng")
runtime_mokuai = jiazai_mokuai(xiangmu_mulu, "xinyin model runtime.py", "xinyin_model_runtime")

qu_74_tezheng = tezheng_mokuai.extract_74_features
qu_cnn_ru = tezheng_mokuai.extract_cnn_inference_input

dajian_sanlu_moxing = runtime_mokuai.build_three_channel_model
tuiduan_state_guige = runtime_mokuai.infer_state_dict_spec
yunxing_ke_yong = runtime_mokuai.runtime_available
yunxing_buke_yong_yuanyin = runtime_mokuai.runtime_unavailable_reason


class XinYinFenXiFuWu:
    def __init__(self, moxing_mulu: Path) -> None:
        self.moxing_mulu = Path(moxing_mulu)

        self.guiyihua_qi = None
        self.guiyi_yijiazai = False

        self.houtai_moshi = "heuristic"
        self.torch_ke_yong = False
        self.torch_moxing_men: list[Any] = []
        self.torch_jiazai_cuowu = ""
        self.torch_moxing_laiyuan = ""

        self.fenlei_ming = ["N", "MVP", "MS", "MR", "AS"]
        self.cnn_changdu = 8000
        self.caiyanglv = 2000
        self.cv_huancun: dict[str, Any] = {}

        self.bailian_miyao = ""
        self.bailian_model = "qwen-plus"
        self.bailian_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.bailian_timeout = 20.0
        self.yuancheng_llm_kaiqi = False
        self.llm_ronghe_kaiqi = True

        self.llm_api_key = ""
        self.llm_remote_enabled = False

        self.chushihua_ziyuan()

    def tongbu_alias(self) -> None:
        self.llm_api_key = self.bailian_miyao
        self.llm_remote_enabled = self.yuancheng_llm_kaiqi

    def chushihua_ziyuan(self) -> None:
        scaler_lujing = self.moxing_mulu / "scaler.pkl"
        if scaler_lujing.exists():
            try:
                with open(scaler_lujing, "rb") as f:
                    self.guiyihua_qi = pickle.load(f)
                self.guiyi_yijiazai = True
            except Exception:
                self.guiyihua_qi = None
                self.guiyi_yijiazai = False

        self.bailian_miyao = os.getenv("BAILIAN_API_KEY", "").strip()
        if os.getenv("BAILIAN_MODEL"):
            self.bailian_model = os.getenv("BAILIAN_MODEL", "qwen-plus").strip() or "qwen-plus"
        if os.getenv("BAILIAN_BASE_URL"):
            self.bailian_url = os.getenv("BAILIAN_BASE_URL", "").strip().rstrip("/")
        if os.getenv("BAILIAN_TIMEOUT_SEC"):
            try:
                self.bailian_timeout = float(os.getenv("BAILIAN_TIMEOUT_SEC", "20"))
            except Exception:
                self.bailian_timeout = 20.0

        if self.bailian_miyao.startswith("sk-sp-") and not os.getenv("BAILIAN_BASE_URL"):
            self.bailian_url = "https://coding.dashscope.aliyuncs.com/v1"
            if not os.getenv("BAILIAN_MODEL"):
                self.bailian_model = "qwen3.5-plus"

        llm_kaiguan = os.getenv("BAILIAN_ENABLE_REMOTE", "").strip()
        if llm_kaiguan == "":
            self.yuancheng_llm_kaiqi = bool(self.bailian_miyao)
        else:
            self.yuancheng_llm_kaiqi = llm_kaiguan == "1"

        self.llm_ronghe_kaiqi = os.getenv("HEART_ENABLE_LLM_FUSION", "1").strip() == "1"

        if os.getenv("HEART_CLASS_NAMES"):
            mingdan = [x.strip() for x in os.getenv("HEART_CLASS_NAMES", "").split(",") if x.strip()]
            if mingdan:
                self.fenlei_ming = mingdan

        if os.getenv("HEART_CNN_INPUT_LENGTH"):
            try:
                self.cnn_changdu = max(1024, int(os.getenv("HEART_CNN_INPUT_LENGTH", "8000")))
            except Exception:
                self.cnn_changdu = 8000

        if os.getenv("HEART_MODEL_SAMPLE_RATE"):
            try:
                self.caiyanglv = max(500, int(os.getenv("HEART_MODEL_SAMPLE_RATE", "2000")))
            except Exception:
                self.caiyanglv = 2000

        self.cv_huancun = self.duqu_cv_jieguo()
        self.jiazai_torch_moxing()
        self.tongbu_alias()

    def duqu_cv_jieguo(self) -> dict[str, Any]:
        huic: dict[str, Any] = {}
        cv_lujing = self.moxing_mulu / "cross_validation_results.csv"
        if not cv_lujing.exists():
            return huic

        try:
            biao = pd.read_csv(cv_lujing)
            if "accuracy" in biao.columns:
                huic["cv_accuracy_mean"] = round(float(biao["accuracy"].mean()), 4)
            if "auc" in biao.columns:
                huic["cv_auc_mean"] = round(float(biao["auc"].mean()), 4)
            if "f1" in biao.columns:
                huic["cv_f1_mean"] = round(float(biao["f1"].mean()), 4)
        except Exception:
            return {}

        return huic

    def moren_input_dim(self) -> int:
        if self.guiyihua_qi is not None and hasattr(self.guiyihua_qi, "n_features_in_"):
            try:
                return int(self.guiyihua_qi.n_features_in_)
            except Exception:
                return 74
        return 74

    def zhao_moxing_lujing(self) -> list[Path]:
        huanjing_lujing = os.getenv("HEART_MODEL_FILE", "").strip()
        if huanjing_lujing:
            p = Path(huanjing_lujing)
            if not p.is_absolute():
                p = self.moxing_mulu / p
            self.torch_moxing_laiyuan = "explicit"
            return [p]

        houxuan = ["best_model_final.pth", "final_model.pth", "model_final.pth", "best_model.pth"]
        for ming in houxuan:
            p = self.moxing_mulu / ming
            if p.exists():
                self.torch_moxing_laiyuan = "final"
                return [p]

        fold_men = sorted(self.moxing_mulu.glob("best_model_fold*.pth"))
        if fold_men:
            if os.getenv("HEART_USE_CV_MODELS", "1").strip() == "0":
                self.torch_moxing_laiyuan = "cv_single"
                return [fold_men[0]]
            self.torch_moxing_laiyuan = "cv_ensemble_auto"
            return fold_men

        self.torch_moxing_laiyuan = ""
        return []

    def qingli_state_dict(self, duixiang: Any) -> dict[str, Any] | None:
        if not isinstance(duixiang, dict):
            return None

        nengyong = duixiang
        for k in ("state_dict", "model_state_dict", "ema", "model"):
            if k in duixiang and isinstance(duixiang[k], dict):
                nengyong = duixiang[k]
                break

        if not isinstance(nengyong, dict):
            return None

        xin_dict: dict[str, Any] = {}
        for k, v in nengyong.items():
            if not hasattr(v, "shape"):
                continue
            ming = str(k)
            if ming.startswith("module."):
                ming = ming[len("module.") :]
            if ming.startswith("model."):
                ming = ming[len("model.") :]
            xin_dict[ming] = v

        if not xin_dict:
            return None
        return xin_dict

    def jiazai_dange_moxing(self, torch_mod: Any, lujing: Path) -> tuple[Any | None, str]:
        try:
            jit_moxing = torch_mod.jit.load(str(lujing), map_location="cpu")
            jit_moxing.eval()
            return jit_moxing, ""
        except Exception:
            pass

        try:
            duixiang = torch_mod.load(str(lujing), map_location="cpu")
        except Exception as e:
            return None, f"{lujing.name}: {e}"

        if hasattr(duixiang, "eval"):
            try:
                duixiang.eval()
                return duixiang, ""
            except Exception:
                pass

        state_dict = self.qingli_state_dict(duixiang)
        if state_dict is None:
            return None, f"{lujing.name}: unsupported_payload"

        if not yunxing_ke_yong():
            yuanyin = yunxing_buke_yong_yuanyin() or "runtime_missing_dependency"
            return None, f"{lujing.name}: {yuanyin}"

        try:
            guige = tuiduan_state_guige(
                state_dict=state_dict,
                fallback_input_dim=self.moren_input_dim(),
                fallback_num_classes=len(self.fenlei_ming),
            )
            moxing = dajian_sanlu_moxing(
                transformer_input_dim=guige.transformer_input_dim,
                cnn_input_length=self.cnn_changdu,
                sample_rate=self.caiyanglv,
                num_classes=guige.num_classes,
            )
            moxing.load_state_dict(state_dict, strict=False)
            moxing.eval()
            return moxing, ""
        except Exception as e:
            return None, f"{lujing.name}: rebuild_failed: {e}"

    def jiazai_torch_moxing(self) -> None:
        mubiao_lujing = self.zhao_moxing_lujing()
        if not mubiao_lujing:
            return

        self.houtai_moshi = "trained_model_unavailable"

        if importlib.util.find_spec("torch") is None:
            self.torch_jiazai_cuowu = "torch_not_installed"
            return

        try:
            import torch
        except Exception as e:
            self.torch_jiazai_cuowu = str(e)
            return

        self.torch_ke_yong = True
        chenggong_moxing: list[Any] = []
        cuowu_men: list[str] = []

        for lu in mubiao_lujing:
            moxing, cuowu = self.jiazai_dange_moxing(torch_mod=torch, lujing=lu)
            if moxing is not None:
                chenggong_moxing.append(moxing)
            elif cuowu:
                cuowu_men.append(cuowu)

        self.torch_moxing_men = chenggong_moxing
        if self.torch_moxing_men:
            self.houtai_moshi = "trained_model"
            self.torch_jiazai_cuowu = ""
        else:
            self.torch_jiazai_cuowu = " | ".join(cuowu_men) if cuowu_men else "cannot_load_model"

    def suan_softmax(self, arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float32)
        a = a - np.max(a, axis=1, keepdims=True)
        ex = np.exp(a)
        return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-10)

    def torch_yuce(self, tezheng_hang: np.ndarray, cnn_hang: np.ndarray | None = None) -> dict[str, float] | None:
        if not self.torch_moxing_men or not self.torch_ke_yong:
            return None

        import torch

        x_tezheng = torch.tensor(tezheng_hang.astype(np.float32), dtype=torch.float32)
        x_cnn = torch.tensor(cnn_hang.astype(np.float32), dtype=torch.float32) if cnn_hang is not None else None
        gailv_men: list[np.ndarray] = []

        for yi_ge in self.torch_moxing_men:
            try:
                with torch.no_grad():
                    if x_cnn is None:
                        shuchu = yi_ge(x_tezheng)
                    else:
                        try:
                            shuchu = yi_ge(x_tezheng, x_cnn)
                        except TypeError:
                            shuchu = yi_ge(x_tezheng)
            except Exception:
                continue

            if isinstance(shuchu, (list, tuple)):
                shuchu = shuchu[0]

            if hasattr(shuchu, "detach"):
                arr = shuchu.detach().cpu().numpy()
            else:
                arr = np.asarray(shuchu)

            arr = np.asarray(arr, dtype=np.float32).reshape(1, -1)
            if arr.shape[1] < 2:
                continue

            n_cls = min(arr.shape[1], len(self.fenlei_ming))
            arr = arr[:, :n_cls]

            if np.all(arr >= 0) and np.allclose(np.sum(arr, axis=1), 1.0, atol=1e-2):
                gailv = arr[0]
            else:
                gailv = self.suan_softmax(arr)[0]

            gailv_men.append(gailv.astype(np.float32))

        if not gailv_men:
            return None

        pingjun = np.mean(np.vstack(gailv_men), axis=0)
        pingjun = pingjun / (np.sum(pingjun) + 1e-10)
        mingzi = self.fenlei_ming[: pingjun.shape[0]]
        return {k: round(float(v), 4) for k, v in zip(mingzi, pingjun)}

    def qifa_gailv(self, zhibiao: dict[str, Any], mode: str = "normal") -> dict[str, float]:
        xinlv = float(zhibiao.get("bpm_estimate", 72.0))
        zhiliang = float(zhibiao.get("quality_score", 0.5))
        guize = float(zhibiao.get("rhythm_regular_score", 0.5))
        zhu_freq = float(zhibiao.get("dominant_freq_hz", 0.0))
        mid_bi = float(zhibiao.get("mid_band_ratio", 0.0))
        high_bi = float(zhibiao.get("high_band_ratio", 0.0))

        chaofan = 0.0
        if xinlv < 55:
            chaofan = min(1.0, (55 - xinlv) / 25.0)
        elif xinlv > 105:
            chaofan = min(1.0, (xinlv - 105) / 35.0)

        bu_guize = 1.0 - guize
        zhiliang_chufa = 1.0 - zhiliang
        pinpu_fengxian = float(np.clip(0.5 * mid_bi + 0.3 * high_bi + 0.2 * (1.0 if zhu_freq >= 160 else 0.0), 0.0, 1.0))

        if mode == "sensitive":
            fengxian = float(np.clip(0.5 * pinpu_fengxian + 0.25 * bu_guize + 0.15 * chaofan + 0.1 * zhiliang_chufa, 0.0, 0.97))
        else:
            fengxian = float(np.clip(0.35 * pinpu_fengxian + 0.35 * bu_guize + 0.2 * chaofan + 0.1 * zhiliang_chufa, 0.0, 0.95))

        zhengchang = float(np.clip(1.0 - fengxian, 0.05, 0.95))
        yichang = 1.0 - zhengchang

        return {
            "N": round(zhengchang, 4),
            "MVP": round(yichang * 0.45, 4),
            "MS": round(yichang * 0.22, 4),
            "MR": round(yichang * 0.18, 4),
            "AS": round(yichang * 0.15, 4),
        }

    def qingli_wenben(self, text: str, max_len: int = 520) -> str:
        t = (text or "").strip()
        t = t.replace("\r\n", "\n").replace("\r", "\n")
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
        t = re.sub(r"`([^`]*)`", r"\1", t)
        t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)
        t = re.sub(r"__(.*?)__", r"\1", t)
        t = re.sub(r"(?m)^\s*[#>\-*]+\s*", "", t)
        t = re.sub(r"(?m)^\s*\d+\s*[\.)\-、]\s*", "", t)
        t = re.sub(r"\|", " ", t)
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        t = re.sub(r"[ \t]{2,}", " ", t)
        t = t.strip()
        if len(t) > max_len:
            t = t[:max_len].strip()
        return t

    def llm_url(self) -> str:
        return self.bailian_url.rstrip("/") + "/chat/completions"

    def yuancheng_duihua(self, messages: list[dict[str, str]], wendu: float, max_tokens: int) -> tuple[bool, str]:
        if not self.yuancheng_llm_kaiqi or not self.bailian_miyao:
            return False, ""

        payload: dict[str, Any] = {
            "model": self.bailian_model,
            "messages": messages,
            "temperature": wendu,
            "max_tokens": max_tokens,
        }
        if "coding.dashscope.aliyuncs.com" in self.bailian_url:
            payload["enable_thinking"] = False

        try:
            res = requests.post(
                self.llm_url(),
                headers={
                    "Authorization": f"Bearer {self.bailian_miyao}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.bailian_timeout,
            )
            if res.status_code != 200:
                return False, ""
            data = res.json()
            neirong = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            neirong = (neirong or "").strip()
            if not neirong:
                return False, ""
            return True, neirong
        except Exception:
            return False, ""

    def chou_json(self, text: str) -> dict[str, Any] | None:
        if not text.strip():
            return None

        yuan = text.strip()
        if yuan.startswith("```"):
            yuan = re.sub(r"^```[a-zA-Z]*\s*", "", yuan)
            yuan = re.sub(r"\s*```$", "", yuan)

        changshi = [yuan]
        m = re.search(r"\{[\s\S]*\}", yuan)
        if m:
            changshi.append(m.group(0))

        for ge in changshi:
            for trial in (ge, ge.replace("'", '"')):
                try:
                    obj = json.loads(trial)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
        return None

    def bendi_zongjie(self, jieguo: dict[str, Any]) -> str:
        biaoqian = str(jieguo.get("class_label", "N")).upper()
        xinxin = float(jieguo.get("confidence", 0.0)) * 100.0
        zhibiao = jieguo.get("metrics", {})
        biaoqian_zh = {
            "N": "结果相对平稳",
            "MVP": "提示二尖瓣脱垂风险信号",
            "MS": "提示瓣口狭窄风险信号",
            "MR": "提示返流相关风险信号",
            "AS": "提示主动脉瓣风险信号",
            "UNCERTAIN": "结果不确定，建议复测",
        }
        biaoqian_text = biaoqian_zh.get(biaoqian, biaoqian)
        return (
            f"本次结论：{biaoqian_text}，置信度 {xinxin:.1f}%。"
            f"心率 {zhibiao.get('bpm_estimate', '--')} BPM，"
            f"节律规整度 {zhibiao.get('rhythm_regular_score', '--')}，"
            f"信号质量 {zhibiao.get('quality_score', '--')}。"
            "以上仅用于筛查参考，不构成临床诊断。"
        )

    def shi_jiegou_huida(self, text: str) -> bool:
        t = (text or "").strip().lower()
        if not t:
            return False
        if "suggested_label" in t and "risk_level" in t:
            return True
        if t.startswith("{") and ("reason" in t or "advice" in t):
            return True
        return False

    def qingli_fuzhu_ziduan(self, yuan_ziduan: Any, moren_ziduan: str, max_len: int = 240) -> str:
        if isinstance(yuan_ziduan, (dict, list)):
            try:
                yuan_ziduan = json.dumps(yuan_ziduan, ensure_ascii=False)
            except Exception:
                yuan_ziduan = str(yuan_ziduan)
        jingli = self.qingli_wenben(str(yuan_ziduan or ""), max_len=max_len)
        return jingli or moren_ziduan

    def yingwen_zhanbi_gao(self, text: str, menxian: float = 0.45) -> bool:
        t = (text or "").strip()
        if not t:
            return False
        zimu_shu = len(re.findall(r"[A-Za-z]", t))
        zhongwen_shu = len(re.findall(r"[\u4e00-\u9fff]", t))
        if zimu_shu == 0:
            return False
        if zhongwen_shu == 0 and zimu_shu >= 12:
            return True
        return (zimu_shu / max(1, zimu_shu + zhongwen_shu)) >= menxian

    def zhongwen_youxian_wenben(self, text: str, moren: str, max_len: int = 520) -> str:
        qingli = self.qingli_wenben(text, max_len=max_len)
        if not qingli:
            return moren
        if self.shi_jiegou_huida(qingli):
            return moren
        if self.yingwen_zhanbi_gao(qingli):
            return moren
        return qingli

    def shengcheng_ai_zongjie(self, jieguo: dict[str, Any]) -> str:
        """生成 AI 总结：远程 LLM 优先 → JSON 解析 → 原始文本清理 → 本地回退。"""
        # ── 第一级：远程 LLM 未启用，直接回退本地 ──
        if not self.yuancheng_llm_kaiqi or not self.bailian_miyao:
            return self.bendi_zongjie(jieguo)

        payload = {
            "status_label": jieguo.get("status_label", ""),
            "class_label": jieguo.get("class_label", ""),
            "confidence": jieguo.get("confidence", 0),
            "class_probs": jieguo.get("class_probs", {}),
            "metrics": jieguo.get("metrics", {}),
            "findings": jieguo.get("findings", []),
        }
        payload_json = json.dumps(payload, ensure_ascii=False, default=str)
        xiaoxi = [
            {
                "role": "system",
                "content": "你是一位谨慎的心音筛查助手。请只返回 JSON，字段必须为 overall、rhythm、spectrum、advice，字段值必须是中文简短描述，不要返回英文段落。",
            },
            {"role": "user", "content": f"输入数据(JSON)：{payload_json}"},
        ]

        # ── 第二级：远程请求异常保护 ──
        try:
            ok, neirong = self.yuancheng_duihua(messages=xiaoxi, wendu=0.25, max_tokens=240)
        except Exception:
            return self.bendi_zongjie(jieguo)

        if not ok or not neirong:
            return self.bendi_zongjie(jieguo)

        # ── 第三级 A：尝试解析 JSON 结构化输出 ──
        obj = self.chou_json(neirong)
        if obj is not None:
            duanluo: list[str] = []
            for k in ("overall", "rhythm", "spectrum", "advice"):
                val = obj.get(k)
                if val:
                    wen = self.qingli_wenben(str(val), max_len=160)
                    if wen and (not self.shi_jiegou_huida(wen)) and (not self.yingwen_zhanbi_gao(wen)):
                        duanluo.append(wen)
            if duanluo:
                return "\n".join([x for x in duanluo if x]).strip()

        # ── 第三级 B：JSON 解析失败，降级使用清理后的原始文本 ──
        qingli = self.zhongwen_youxian_wenben(neirong, "", max_len=560)
        if qingli:
            return qingli

        # ── 最终兜底：本地总结 ──
        return self.bendi_zongjie(jieguo)

    def shengcheng_llm_fuzhu(self, jieguo: dict[str, Any]) -> dict[str, Any]:
        """生成 LLM 辅助信息：远程不可用时安全降级，JSON 异常安全兜底。"""
        # ── 远程 LLM 未启用 → 返回禁用状态 ──
        if not self.yuancheng_llm_kaiqi or not self.bailian_miyao:
            return {
                "enabled": False,
                "used_remote": False,
                "suggested_label": "",
                "risk_level": "",
                "reason": "\u8fdc\u7a0b LLM \u672a\u542f\u7528\u3002",
                "advice": "",
                "applied": False,
            }

        payload = {
            "class_label": jieguo.get("class_label", ""),
            "confidence": jieguo.get("confidence", 0),
            "class_probs": jieguo.get("class_probs", {}),
            "metrics": jieguo.get("metrics", {}),
        }
        payload_json = json.dumps(payload, ensure_ascii=False, default=str)
        xiaoxi = [
            {
                "role": "system",
                "content": "请只返回 JSON，字段为 suggested_label、risk_level、reason、advice。reason 和 advice 必须使用中文，不要输出英文段落。",
            },
            {
                "role": "user",
                "content": (
                    "标签必须是 N/MVP/MS/MR/AS/UNCERTAIN 之一，"
                    "风险等级必须是 low/medium/high 之一。"
                    f"输入数据(JSON)：{payload_json}"
                ),
            },
        ]

        # ── 远程请求异常保护 ──
        try:
            ok, neirong = self.yuancheng_duihua(messages=xiaoxi, wendu=0.1, max_tokens=180)
        except Exception:
            return {
                "enabled": True,
                "used_remote": False,
                "suggested_label": "UNCERTAIN",
                "risk_level": "medium",
                "reason": "\u8fdc\u7a0b LLM \u8bf7\u6c42\u5f02\u5e38\uff0c\u4fdd\u7559\u672c\u5730\u7ed3\u679c\u3002",
                "advice": "\u8bf7\u5728\u5b89\u9759\u73af\u5883\u4e0b\u91cd\u65b0\u5f55\u5236\u540e\u590d\u6d4b\u3002",
                "applied": False,
            }

        # ── 远程请求失败 → 安全降级，统一返回 UNCERTAIN ──
        if not ok or not neirong:
            return {
                "enabled": True,
                "used_remote": False,
                "suggested_label": "UNCERTAIN",
                "risk_level": "medium",
                "reason": "\u8fdc\u7a0b LLM \u8bf7\u6c42\u5931\u8d25\uff0c\u4fdd\u7559\u672c\u5730\u7ed3\u679c\u3002",
                "advice": "\u8bf7\u5728\u5b89\u9759\u73af\u5883\u4e0b\u91cd\u65b0\u5f55\u5236\u540e\u590d\u6d4b\u3002",
                "applied": False,
            }

        # ── JSON 解析兆底 ──
        obj = self.chou_json(neirong)
        if obj is None:
            return {
                "enabled": True,
                "used_remote": False,
                "suggested_label": "UNCERTAIN",
                "risk_level": "medium",
                "reason": "LLM \u8f93\u51fa\u683c\u5f0f\u5f02\u5e38\uff0c\u4fdd\u7559\u672c\u5730\u7ed3\u679c\u3002",
                "advice": "\u5f55\u97f3\u8d28\u91cf\u53ef\u80fd\u4e0d\u8db3\uff0c\u8bf7\u91cd\u65b0\u5f55\u5236\u540e\u590d\u6d4b\u3002",
                "applied": False,
            }

        # ── JSON 解析成功，提取并校验字段 ──
        biaoqian = str(obj.get("suggested_label", "UNCERTAIN")).upper().strip()
        if biaoqian not in {"N", "MVP", "MS", "MR", "AS", "UNCERTAIN"}:
            biaoqian = "UNCERTAIN"

        fengxian = str(obj.get("risk_level", "medium")).lower().strip()
        if fengxian not in {"low", "medium", "high"}:
            fengxian = "medium"

        liyou = self.qingli_fuzhu_ziduan(
            obj.get("reason", ""),
            moren_ziduan="需结合临床进一步确认。",
            max_len=240,
        )
        jianyi = self.qingli_fuzhu_ziduan(
            obj.get("advice", ""),
            moren_ziduan="请重新录制并结合临床症状综合判断。",
            max_len=240,
        )
        if self.yingwen_zhanbi_gao(liyou):
            liyou = "远程模型返回英文占比过高，已保留本地结果。"
        if self.yingwen_zhanbi_gao(jianyi):
            jianyi = "建议在安静环境下复测，并结合线下医生意见。"

        return {
            "enabled": True,
            "used_remote": True,
            "suggested_label": biaoqian,
            "risk_level": fengxian,
            "reason": liyou,
            "advice": jianyi,
            "applied": False,
        }

    def yingyong_llm_ronghe(self, jieguo: dict[str, Any], fuzhu: dict[str, Any]) -> dict[str, Any]:
        """LLM 融合：仅在严格条件触发，不随意覆盖主分类结果。"""
        if not self.llm_ronghe_kaiqi:
            return jieguo
        if not fuzhu.get("enabled"):
            return jieguo
        if not fuzhu.get("used_remote"):
            return jieguo

        tuijian_biaoqian = fuzhu.get("suggested_label", "")
        # UNCERTAIN 或空标签不触发融合
        if tuijian_biaoqian in {"", "UNCERTAIN"}:
            return jieguo
        if tuijian_biaoqian not in set(self.fenlei_ming):
            return jieguo

        # LLM 风险等级不高时不触发融合
        fengxian = fuzhu.get("risk_level", "")
        if fengxian not in {"medium", "high"}:
            return jieguo

        ben_di_biaoqian = jieguo.get("class_label", "")
        ben_di_xinxin = float(jieguo.get("confidence", 0.0))

        # 仅当本地判为 N、LLM 判为异常、且本地置信度较低时才触发
        if ben_di_biaoqian == "N" and tuijian_biaoqian != "N" and ben_di_xinxin < 0.70:
            # 检查 LLM 建议标签在本地概率中是否有一定支撑
            gailv = jieguo.get("class_probs", {})
            jianyi_gailv = float(gailv.get(tuijian_biaoqian, 0.0))
            if jianyi_gailv < 0.10:
                return jieguo

            jieguo = dict(jieguo)  # 浅拷贝，避免修改原始字典
            jieguo["primary_class_label"] = ben_di_biaoqian
            jieguo["primary_status_label"] = jieguo.get("status_label")
            jieguo["class_label"] = tuijian_biaoqian
            jieguo["status_label"] = "need_recheck"
            jieguo["fusion_note"] = (
                f"LLM \u5efa\u8bae {tuijian_biaoqian}\uff08\u98ce\u9669={fengxian}\uff0c"
                f"\u672c\u5730 N \u7f6e\u4fe1\u5ea6={ben_di_xinxin:.2f}\uff09\u3002\u5efa\u8bae\u8c28\u614e\u590d\u6d4b\u3002"
            )
            fuzhu["applied"] = True

        return jieguo

    def shengcheng_jianyi(self, biaoqian: str, zhibiao: dict[str, Any]) -> list[str]:
        jianyi: list[str] = []
        if biaoqian == "N":
            jianyi.append("\u672c\u6b21\u7ed3\u679c\u76f8\u5bf9\u5e73\u7a33\uff0c\u5efa\u8bae\u5b9a\u671f\u590d\u67e5\u3002")
        else:
            jianyi.append("\u8bf7\u643a\u5e26\u672c\u6b21\u5f55\u97f3\u54a8\u8be2\u5fc3\u5185\u79d1\u4e13\u4e1a\u533b\u751f\u3002")

        xinlv = float(zhibiao.get("bpm_estimate", 72.0))
        if xinlv < 55 or xinlv > 105:
            jianyi.append("\u5fc3\u7387\u8d85\u51fa\u5e38\u89c1\u9759\u606f\u8303\u56f4\uff0c\u8bf7\u5728\u4f11\u606f\u540e\u91cd\u65b0\u5f55\u5236\u3002")

        if float(zhibiao.get("quality_score", 0.0)) < 0.55:
            jianyi.append("\u4fe1\u53f7\u8d28\u91cf\u504f\u4f4e\uff0c\u8bf7\u5728\u66f4\u5b89\u9759\u7684\u73af\u5883\u4e0b\u91cd\u65b0\u5f55\u5236\u3002")

        if not jianyi:
            jianyi.append("\u4fdd\u6301\u5065\u5eb7\u4f5c\u606f\u548c\u89c4\u5f8b\u8fd0\u52a8\u3002")

        return jianyi

    def bendi_chat_huida(self, message: str, context: str = "") -> str:
        bufen: list[str] = []
        if context.strip():
            try:
                shangxiawen = self.qingli_wenben(context, max_len=220)
            except Exception:
                shangxiawen = (context or "").strip()[:220]
            if shangxiawen:
                bufen.append(f"当前上下文：{shangxiawen}")

        try:
            wenti = self.qingli_wenben(message, max_len=120)
        except Exception:
            wenti = (message or "").strip()[:120]
        if wenti:
            bufen.append(f"问题：{wenti}")

        bufen.append("远程助手暂不可用，请稍后再试。")
        bufen.append("如症状持续，请咨询心内科专业医生。")
        return " ".join(bufen)

    def shengcheng_chat_huida(self, message: str, context: str = "") -> dict[str, Any]:
        """生成聊天回答：远程不可用时提供本地有限回复，异常可控。"""
        wen = (message or "").strip()
        if not wen:
            return {"ok": False, "reply": "请输入您的问题。", "used_remote": False}

        # ── 远程 LLM 未启用 → 本地有限回复（附带上下文） ──
        if not self.yuancheng_llm_kaiqi or not self.bailian_miyao:
            return {"ok": True, "reply": self.bendi_chat_huida(wen, context), "used_remote": False}

        xiaoxi = [
            {"role": "system", "content": "你是一位谨慎的心音筛查助手。请用中文回答，简洁明了，不使用 Markdown 格式。"}
        ]
        if context.strip():
            xiaoxi.append({"role": "user", "content": f"上下文：{context[:900]}"})
        xiaoxi.append({"role": "user", "content": wen})

        # ── 远程请求异常保护 ──
        try:
            ok, neirong = self.yuancheng_duihua(messages=xiaoxi, wendu=0.35, max_tokens=420)
        except Exception:
            return {"ok": True, "reply": self.bendi_chat_huida(wen, context), "used_remote": False}

        if not ok or not neirong:
            return {"ok": True, "reply": self.bendi_chat_huida(wen, context), "used_remote": False}

        # ── 文本清理异常保护 ──
        try:
            qingli = self.qingli_wenben(neirong, max_len=1200)
        except Exception:
            qingli = ""

        if not qingli:
            return {"ok": True, "reply": self.bendi_chat_huida(wen, context), "used_remote": False}
        if self.shi_jiegou_huida(qingli):
            return {"ok": True, "reply": self.bendi_chat_huida(wen, context), "used_remote": False}
        if self.yingwen_zhanbi_gao(qingli):
            return {"ok": True, "reply": self.bendi_chat_huida(wen, context), "used_remote": False}

        hang = [x.strip() for x in qingli.splitlines() if x.strip()]
        if len(hang) > 6:
            qingli = "\n".join(hang[:6])

        return {"ok": True, "reply": qingli, "used_remote": True}

    def cong_wenjian_yuce(self, yinpin_lujing: Path, include_ai_summary: bool = True, mode: str = "normal") -> dict[str, Any]:
        tezheng74, zhibiao = qu_74_tezheng(audio_path=yinpin_lujing)
        tezheng_hang = tezheng74.reshape(1, -1).astype(np.float32)

        if self.guiyihua_qi is not None:
            try:
                tezheng_hang = self.guiyihua_qi.transform(tezheng_hang)
            except Exception:
                pass

        cnn_hang: np.ndarray | None = None
        if self.torch_moxing_men and self.torch_ke_yong:
            try:
                cnn_xin = qu_cnn_ru(audio_path=yinpin_lujing, target_sr=self.caiyanglv, target_length=self.cnn_changdu)
                cnn_hang = cnn_xin.reshape(1, -1).astype(np.float32)
            except Exception as e:
                if not self.torch_jiazai_cuowu:
                    self.torch_jiazai_cuowu = f"cnn_prepare_failed: {e}"

        gailv = self.torch_yuce(tezheng_hang, cnn_hang=cnn_hang)
        if gailv is None:
            gailv = self.qifa_gailv(zhibiao, mode=mode)
            if self.houtai_moshi != "trained_model":
                self.houtai_moshi = "heuristic_fallback"

        fenlei_list = list(gailv.keys())
        zuijia = max(fenlei_list, key=lambda x: gailv[x])
        xinxin = float(gailv[zuijia])
        zhuangtai = "normal" if zuijia == "N" else "need_recheck"

        faxian = [
            {
                "name": "rhythm_regular",
                "value": "good" if float(zhibiao.get("rhythm_regular_score", 0)) >= 0.65 else "watch",
                "ok": float(zhibiao.get("rhythm_regular_score", 0)) >= 0.65,
            },
            {
                "name": "signal_quality",
                "value": "high" if float(zhibiao.get("quality_score", 0)) >= 0.7 else "medium",
                "ok": float(zhibiao.get("quality_score", 0)) >= 0.6,
            },
            {
                "name": "bpm_estimate",
                "value": f"{zhibiao.get('bpm_estimate', '--')} BPM",
                "ok": 55 <= float(zhibiao.get("bpm_estimate", 72)) <= 105,
            },
            {
                "name": "dominant_freq",
                "value": f"{zhibiao.get('dominant_freq_hz', '--')} Hz",
                "ok": float(zhibiao.get("dominant_freq_hz", 0.0)) <= 180.0,
            },
            {
                "name": "band_ratio",
                "value": f"{zhibiao.get('low_band_ratio', 0)}/{zhibiao.get('mid_band_ratio', 0)}/{zhibiao.get('high_band_ratio', 0)}",
                "ok": float(zhibiao.get("high_band_ratio", 1.0)) <= 0.45,
            },
        ]

        jieguo: dict[str, Any] = {
            "status_label": zhuangtai,
            "class_label": zuijia,
            "confidence": round(xinxin, 4),
            "class_probs": gailv,
            "metrics": zhibiao,
            "findings": faxian,
            "recommendations": self.shengcheng_jianyi(zuijia, zhibiao),
            "model_profile": {
                "backend_mode": self.houtai_moshi,
                "scaler_loaded": self.guiyi_yijiazai,
                "model_dir": str(self.moxing_mulu),
                "torch_available": self.torch_ke_yong,
                "torch_models_loaded": len(self.torch_moxing_men),
                "torch_model_source": self.torch_moxing_laiyuan,
                "torch_load_error": self.torch_jiazai_cuowu,
                "cnn_input_length": self.cnn_changdu,
                "model_sample_rate": self.caiyanglv,
                **self.cv_huancun,
            },
        }

        if include_ai_summary:
            jieguo["ai_summary"] = self.shengcheng_ai_zongjie(jieguo)

        return jieguo
