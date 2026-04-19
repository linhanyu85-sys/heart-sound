"""轻薄入口：定位项目根目录、动态加载 xinyin web main.py，并暴露 app。"""
from pathlib import Path
import importlib.util
import sys

_rukou_ming = "xinyin web main.py"
_mokuai_ming = "xinyin_web_main"

# 定位项目根目录并放入 sys.path，供主模块导入同级文件
_dangqian_api_mulu = Path(__file__).resolve().parent
ROOT = _dangqian_api_mulu.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_rukou_lujing = ROOT / _rukou_ming
if not _rukou_lujing.exists():
    raise FileNotFoundError(
        f"入口文件不存在：{_rukou_lujing}\n"
        f"请确认项目目录完整，当前根目录：{ROOT}"
    )
if not _rukou_lujing.is_file():
    raise FileNotFoundError(
        f"入口路径不是文件：{_rukou_lujing}\n"
        f"请确认 {_rukou_ming} 没被同名目录占用"
    )
if _rukou_lujing.stat().st_size == 0:
    raise ValueError(
        f"入口文件为空（0字节）：{_rukou_lujing}\n"
        f"请检查 {_rukou_ming} 是否被误清空"
    )

_guige = importlib.util.spec_from_file_location(_mokuai_ming, _rukou_lujing)
if _guige is None or _guige.loader is None:
    raise RuntimeError(
        f"无法创建模块规格：{_rukou_lujing}\n"
        f"可能原因：文件编码异常或语法错误，请检查 {_rukou_ming}"
    )

_mokuai = importlib.util.module_from_spec(_guige)
sys.modules[_mokuai_ming] = _mokuai
try:
    _guige.loader.exec_module(_mokuai)
except Exception as _e:
    # 失败时移除半加载模块，避免后续 import 命中残缺对象
    sys.modules.pop(_mokuai_ming, None)
    raise ImportError(
        f"加载 {_rukou_ming} 失败：{_e}\n"
        f"文件路径：{_rukou_lujing}\n"
        f"请检查依赖是否完整（pip install -r requirements.txt）"
    ) from _e

if not hasattr(_mokuai, "app"):
    raise AttributeError(
        f"{_rukou_ming} 中未找到 app 对象\n"
        f"请确认该文件定义了 FastAPI 实例：app = FastAPI(...)"
    )
app = _mokuai.app
if not callable(app):
    raise TypeError(
        f"{_rukou_ming} 中的 app 不可调用，当前类型：{type(app).__name__}\n"
        f"请确认 app 是 FastAPI/ASGI 实例"
    )

__all__ = ["app", "ROOT"]
