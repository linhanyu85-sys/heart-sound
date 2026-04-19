const yeMap = {
  shouye: document.getElementById("homeView"),
  cailu: document.getElementById("recordView"),
  fenxi: document.getElementById("analyzingView"),
  jieguo: document.getElementById("resultView"),
  duihua: document.getElementById("chatView"),
};

const zhuangtai = {
  meiti_luqi: null,
  dangqian_liu: null,
  kuai_men: [],
  yixuan_blob: null,
  yixuan_ming: "heart-sound.webm",
  yulan_url: "",
  dangqian_jieguo: null,
  liaotian_fasong_zhong: false,
  yixuan_shebei_id: "",
  luyin_kaishi_shijian: 0,
  luyin_jishi_id: 0,
  fuwu_ke_yong: false,
};

const yuanjian = {
  hero_zhaiyao: document.getElementById("heroSummary"),
  zuijin_jieguo: document.getElementById("lastResultLabel"),
  btn_kaishi_cailu: document.getElementById("startDetectBtn"),
  btn_kaishi_duihua: document.getElementById("startChatBtn"),

  nav_shouye: document.getElementById("navHome"),
  nav_cailu: document.getElementById("navRecord"),
  nav_duihua: document.getElementById("navChat"),

  shebei_xuanze: document.getElementById("micSelect"),
  btn_shuaxin_shebei: document.getElementById("refreshDevicesBtn"),
  shebei_ming: document.getElementById("selectedMicLabel"),
  otg_zhuangtai: document.getElementById("otgState"),
  shebei_tishi: document.getElementById("micHelpText"),
  minan_kaiguan: document.getElementById("sensitiveToggle"),

  btn_luyin_kaishi: document.getElementById("recordBtn"),
  btn_luyin_jieshu: document.getElementById("stopBtn"),
  luyin_huan: document.getElementById("recorderRing"),
  luyin_jishi: document.getElementById("recordingTimer"),

  wenjian_input: document.getElementById("fileInput"),
  yixuan_wenjian_text: document.getElementById("selectedMediaLabel"),
  btn_qingchu_wenjian: document.getElementById("clearSelectedBtn"),
  yuyin_yulan: document.getElementById("audioPreview"),
  btn_kaishi_fenxi: document.getElementById("analyzeBtn"),

  jindu_text: document.getElementById("progressText"),

  jieguo_title: document.getElementById("resultTitle"),
  jieguo_xinxin: document.getElementById("resultConfidence"),
  jieguo_laiyuan: document.getElementById("resultSourceSummary"),
  zhibiao_bpm: document.getElementById("metricBpm"),
  zhibiao_shichang: document.getElementById("metricDuration"),
  zhibiao_zhiliang: document.getElementById("metricQuality"),

  ai_zongjie: document.getElementById("aiSummary"),
  ronghe_tishi: document.getElementById("fusionNote"),
  llm_biaoqian: document.getElementById("llmAssistLabel"),
  llm_liyou: document.getElementById("llmAssistReason"),
  llm_jianyi: document.getElementById("llmAssistAdvice"),

  btn_fangda_pinpu: document.getElementById("openSpectrogramBtn"),
  pinpu_img: document.getElementById("spectrogramImg"),

  faxian_liebiao: document.getElementById("findingsList"),
  jianyi_liebiao: document.getElementById("recommendationList"),

  btn_jieguo_qu_duihua: document.getElementById("resultGoChatBtn"),
  btn_jieguo_xincailu: document.getElementById("newCheckBtn"),

  duihua_liebiao: document.getElementById("chatMessages"),
  duihua_input: document.getElementById("chatInput"),
  btn_duihua_send: document.getElementById("chatSendBtn"),

  btn_fudong_gou: document.getElementById("dogAssistantBtn"),
  img_dialog: document.getElementById("imageDialog"),
  img_dialog_img: document.getElementById("dialogImage"),
};

const llm_biaoqian_map = {
  N: "结果相对平稳",
  MVP: "建议关注二尖瓣相关杂音",
  MS: "建议关注瓣口狭窄风险",
  MR: "建议关注返流相关信号",
  AS: "建议关注主动脉瓣信号",
  UNCERTAIN: "建议复测确认",
};

const _moren_liyou = "建议结合本次结果，在安静环境下再复测一次。";
const _moren_jianyi = "请将外接麦克风放在 M 点附近，连续录制 5 到 10 秒后再分析。";
const _llm_guanjianzi_xianding = /(suggested_label|risk_level|"reason"|"advice")/i;
const _moren_fuwu_bukeyong = "当前服务不可用，请稍后再试。";
const _moren_fenxi_shibai = "分析失败，请重试";
const _moren_duihua_shibai = "发送失败，请重试";
const _moren_liaotian_lianjie_shibai = "暂时无法连接心音助手，请稍后再试。";

// ── 后端英文字段 → 中文映射 ──
const _zhuangtai_map = {
  normal: "结果相对平稳",
  need_recheck: "建议复测确认",
};
const _faxian_ming_map = {
  rhythm_regular: "节律规整度",
  signal_quality: "信号质量",
  bpm_estimate: "心率",
  dominant_freq: "主频率",
  band_ratio: "频段比（低/中/高）",
};
const _faxian_zhi_map = {
  good: "良好", watch: "关注", high: "高", medium: "中", low: "低",
};
const _jianyi_zhongwen_map = {
  "Bring this recording and consult a cardiology professional.": "请携带本次录音咨询心内科专业医生。",
  "Heart rate is out of common resting range, retest after rest.": "心率超出常见静息范围，请休息后复测。",
  "Signal quality is low, record again in a quieter environment.": "信号质量偏低，请在更安静环境下重新录制。",
  "Keep healthy routine and regular exercise.": "建议保持规律作息与适度运动。",
};

function zhongwen_zhuangtai(zhi) { return _zhuangtai_map[zhi] || zhi; }
function zhongwen_faxian_ming(ming) { return _faxian_ming_map[ming] || ming; }
function zhongwen_faxian_zhi(zhi) { return _faxian_zhi_map[zhi] || zhi; }

function yingwen_bili_gao(wenzi) {
  const t = qingli_wenben(wenzi || "");
  if (!t) return false;
  const zimu = (t.match(/[A-Za-z]/g) || []).length;
  const zhongwen = (t.match(/[\u4e00-\u9fff]/g) || []).length;
  if (!zimu) return false;
  if (!zhongwen && zimu >= 12) return true;
  return zimu / Math.max(1, zimu + zhongwen) >= 0.45;
}

function zhongwen_youxian(wenzi, moren = "") {
  const qingli = qingli_wenben(wenzi || "");
  if (!qingli) return moren;
  if (changshi_json(qingli)) return moren;
  if (yingwen_bili_gao(qingli)) return _jianyi_zhongwen_map[qingli] || moren;
  return qingli;
}

function jia_zhongzhuan_tou(tou = {}) {
  if (!window.location.hostname.endsWith(".loca.lt")) return tou;
  return {
    ...tou,
    "bypass-tunnel-reminder": "true",
  };
}

function xianshi_ye(ming) {
  Object.entries(yeMap).forEach(([k, jie]) => {
    jie.classList.toggle("hidden", k !== ming);
  });

  yuanjian.nav_shouye.classList.toggle("active", ming === "shouye");
  yuanjian.nav_cailu.classList.toggle("active", ming === "cailu" || ming === "fenxi" || ming === "jieguo");
  yuanjian.nav_duihua.classList.toggle("active", ming === "duihua");
  yuanjian.btn_fudong_gou.classList.toggle("is-hidden", ming === "duihua");

  window.scrollTo({ top: 0, behavior: "smooth" });
}

function qingli_wenben(neirong) {
  if (neirong == null) return "";

  return String(neirong)
    .replace(/```[a-zA-Z]*\s*/g, "")
    .replace(/```/g, "")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/__(.*?)__/g, "$1")
    .replace(/^\s*[#>*-]+\s*/gm, "")
    .replace(/^\s*\d+\s*[\.)\-、]\s*/gm, "")
    .replace(/\|/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

function changshi_json(neirong) {
  if (neirong == null) return null;

  const yuan = String(neirong).trim();
  if (!yuan) return null;

  const changshi_men = [yuan];
  const kuaikuai = yuan.match(/\{[\s\S]*\}/);
  if (kuaikuai && kuaikuai[0]) changshi_men.push(kuaikuai[0]);

  if (/(suggested_label|risk_level|reason|advice)/i.test(yuan) && !yuan.includes("{") && !yuan.includes("}")) {
    changshi_men.push(`{${yuan.replace(/^[,\s]+|[,\s]+$/g, "")}}`);
  }

  for (const yi_duan of changshi_men) {
    for (const yi_ci of [yi_duan, yi_duan.replace(/'/g, '"')]) {
      try {
        const obj = JSON.parse(yi_ci);
        if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
      } catch (_) {
        // 忽略解析失败
      }
    }
  }

  return null;
}

function zhengli_llm_fuzhu(fuzhu) {
  let biaoqian = String(fuzhu?.suggested_label || "").trim().toUpperCase();
  let liyou = qingli_wenben(fuzhu?.reason || "");
  let jianyi = qingli_wenben(fuzhu?.advice || "");

  // 尝试从 reason+advice 拼接中解析出结构化 JSON
  const pinjie = `${fuzhu?.reason || ""}\n${fuzhu?.advice || ""}`;
  const chulai = changshi_json(pinjie);

  if (chulai) {
    if (chulai.suggested_label) biaoqian = String(chulai.suggested_label).trim().toUpperCase();
    if (chulai.reason) liyou = qingli_wenben(chulai.reason);
    if (chulai.advice) jianyi = qingli_wenben(chulai.advice);
  }

  if (!biaoqian) biaoqian = "UNCERTAIN";

  if (!liyou || _llm_guanjianzi_xianding.test(liyou)) {
    liyou = _moren_liyou;
  }

  if (!jianyi || _llm_guanjianzi_xianding.test(jianyi)) {
    jianyi = _moren_jianyi;
  }

  return { biaoqian, liyou, jianyi };
}

async function anquan_du_json(res) {
  const wenben = await res.text().catch(() => "");
  if (!wenben) return {};

  try {
    const obj = JSON.parse(wenben);
    if (obj && typeof obj === "object") return obj;
    return {};
  } catch (_) {
    return { detail: qingli_wenben(wenben) };
  }
}

function qu_cuowu_tishi(data, moren) {
  const houxuan = [data?.detail, data?.message, data?.error, data?.msg];
  for (const yi_tiao of houxuan) {
    const wenzi = qingli_wenben(yi_tiao);
    if (wenzi) return wenzi;
  }
  return moren;
}

function fuzhu_biaoqian_text(biaoqian) {
  return llm_biaoqian_map[String(biaoqian || "").trim().toUpperCase()] || "建议复测确认";
}

function zhiliang_text(fenshu) {
  if (fenshu >= 0.75) return "高";
  if (fenshu >= 0.55) return "中";
  return "低";
}

function qu_lishi() {
  const yuan = localStorage.getItem("heart_history") || "[]";
  try {
    return JSON.parse(yuan);
  } catch (_) {
    return [];
  }
}

function shua_lishi_jianjie() {
  const liebiao = qu_lishi();
  if (!liebiao.length) {
    yuanjian.zuijin_jieguo.textContent = "暂无结果";
    return;
  }

  const zuihou = liebiao[0];
  const xinxin = `${(Number(zuihou.confidence || 0) * 100).toFixed(0)}%`;
  yuanjian.zuijin_jieguo.textContent = `${zhongwen_zhuangtai(qingli_wenben(zuihou.status_label || "分析完成"))} ${xinxin}`;
}

function cun_lishi(yi_tiao) {
  const liebiao = qu_lishi();
  liebiao.unshift(yi_tiao);
  localStorage.setItem("heart_history", JSON.stringify(liebiao.slice(0, 30)));
  shua_lishi_jianjie();
}

function shifang_yulan_url() {
  if (!zhuangtai.yulan_url) return;
  URL.revokeObjectURL(zhuangtai.yulan_url);
  zhuangtai.yulan_url = "";
}

function shezhi_blob_yulan(blob, wenjian_ming) {
  zhuangtai.yixuan_blob = blob;
  zhuangtai.yixuan_ming = wenjian_ming;

  shifang_yulan_url();
  zhuangtai.yulan_url = URL.createObjectURL(blob);

  yuanjian.yuyin_yulan.src = zhuangtai.yulan_url;
  yuanjian.yuyin_yulan.classList.remove("hidden");

  yuanjian.yixuan_wenjian_text.textContent = wenjian_ming;
  yuanjian.btn_kaishi_fenxi.disabled = false;
}

function qingkong_yixuan() {
  zhuangtai.yixuan_blob = null;
  zhuangtai.yixuan_ming = "heart-sound.webm";

  yuanjian.wenjian_input.value = "";
  yuanjian.yuyin_yulan.pause();
  shifang_yulan_url();

  yuanjian.yuyin_yulan.removeAttribute("src");
  yuanjian.yuyin_yulan.load();
  yuanjian.yuyin_yulan.classList.add("hidden");

  yuanjian.yixuan_wenjian_text.textContent = "暂无";
  yuanjian.btn_kaishi_fenxi.disabled = true;
}

function tingzhi_dangqian_liu() {
  if (!zhuangtai.dangqian_liu) return;
  zhuangtai.dangqian_liu.getTracks().forEach((gui) => gui.stop());
  zhuangtai.dangqian_liu = null;
}

function geshi_jishi(ms) {
  const zongmiao = Math.max(0, Math.floor(ms / 1000));
  const fen = String(Math.floor(zongmiao / 60)).padStart(2, "0");
  const miao = String(zongmiao % 60).padStart(2, "0");
  return `${fen}:${miao}`;
}

function kaishi_luyin_jishi() {
  zhuangtai.luyin_kaishi_shijian = Date.now();
  yuanjian.luyin_jishi.textContent = "00:00";

  window.clearInterval(zhuangtai.luyin_jishi_id);
  zhuangtai.luyin_jishi_id = window.setInterval(() => {
    yuanjian.luyin_jishi.textContent = geshi_jishi(Date.now() - zhuangtai.luyin_kaishi_shijian);
  }, 500);
}

function tingzhi_luyin_jishi() {
  window.clearInterval(zhuangtai.luyin_jishi_id);
  zhuangtai.luyin_jishi_id = 0;
}

function gengxin_luyin_ui(shifou_luyin) {
  yuanjian.btn_luyin_kaishi.classList.toggle("hidden", shifou_luyin);
  yuanjian.btn_luyin_jieshu.classList.toggle("hidden", !shifou_luyin);
  yuanjian.luyin_huan.classList.toggle("is-recording", shifou_luyin);

  if (!shifou_luyin) {
    yuanjian.luyin_jishi.textContent = "00:00";
  }
}

function shi_waijie_maike(biaoqian) {
  return /(usb|otg|external|wired|headset|type-c|microphone|mic|adapter)/i.test(biaoqian || "");
}

function shengyin_yueshu(shebei_id) {
  const audio = {
    channelCount: { ideal: 1 },
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  };

  if (shebei_id) {
    audio.deviceId = { exact: shebei_id };
  }

  return { audio };
}

function xuan_mime() {
  const houxuan = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];

  return houxuan.find((lei) => window.MediaRecorder?.isTypeSupported?.(lei)) || "";
}

function gengxin_shebei_jianjie(shuru_men, xuan_id) {
  const xuan_zhong = shuru_men.find((yi_ge) => yi_ge.deviceId === xuan_id) || shuru_men[0] || null;

  const biaoqian = xuan_zhong?.label || "未检测到设备";
  yuanjian.shebei_ming.textContent = biaoqian;
  zhuangtai.yixuan_shebei_id = xuan_zhong?.deviceId || "";

  if (!xuan_zhong) {
    yuanjian.otg_zhuangtai.textContent = "未检测到";
    yuanjian.shebei_tishi.textContent = "没有读到音频输入设备，请检查外接连接和麦克风权限。";
    return;
  }

  if (shi_waijie_maike(biaoqian)) {
    yuanjian.otg_zhuangtai.textContent = "已识别外接麦";
    yuanjian.shebei_tishi.textContent = "当前看起来是外接麦克风，可以直接开始录音。";
  } else {
    yuanjian.otg_zhuangtai.textContent = "当前为系统输入";
    yuanjian.shebei_tishi.textContent = "如果你已经接入外接麦，请重新插拔后再刷新一次。";
  }
}

async function shuaxin_shebei(shifou_shenqing_quanxian = false) {
  if (!navigator.mediaDevices?.enumerateDevices) {
    yuanjian.shebei_xuanze.innerHTML = '<option value="">当前设备不支持读取输入列表</option>';
    yuanjian.shebei_ming.textContent = "不可用";
    yuanjian.otg_zhuangtai.textContent = "不可用";
    yuanjian.shebei_tishi.textContent = "当前设备不支持读取音频输入设备列表。";
    return;
  }

  let nuanji_liu = null;
  try {
    if (shifou_shenqing_quanxian && navigator.mediaDevices.getUserMedia) {
      nuanji_liu = await navigator.mediaDevices.getUserMedia(shengyin_yueshu());
    }
  } catch (e) {
    yuanjian.shebei_tishi.textContent = `麦克风权限未开启：${e.message || "请先允许麦克风访问"}`;
  } finally {
    nuanji_liu?.getTracks().forEach((gui) => gui.stop());
  }

  const shebei_men = await navigator.mediaDevices.enumerateDevices();
  const shuru_men = shebei_men.filter((yi_ge) => yi_ge.kind === "audioinput");
  const shangci_id = zhuangtai.yixuan_shebei_id;

  yuanjian.shebei_xuanze.innerHTML = "";

  if (!shuru_men.length) {
    yuanjian.shebei_xuanze.innerHTML = '<option value="">未读取到可用麦克风</option>';
    gengxin_shebei_jianjie([], "");
    return;
  }

  let xuan_id = shangci_id && shuru_men.some((yi_ge) => yi_ge.deviceId === shangci_id) ? shangci_id : "";
  if (!xuan_id) {
    const waijie = shuru_men.find((yi_ge) => shi_waijie_maike(yi_ge.label)) || shuru_men[0];
    xuan_id = waijie?.deviceId || "";
  }

  shuru_men.forEach((yi_ge, xuhao) => {
    const option = document.createElement("option");
    option.value = yi_ge.deviceId;
    option.textContent = yi_ge.label || `音频输入 ${xuhao + 1}`;
    yuanjian.shebei_xuanze.appendChild(option);
  });

  yuanjian.shebei_xuanze.value = xuan_id;
  gengxin_shebei_jianjie(shuru_men, xuan_id);
}

async function jiazaijiankang() {
  try {
    const res = await fetch("/api/health", {
      cache: "no-store",
      headers: jia_zhongzhuan_tou(),
    });

    const data = await anquan_du_json(res);
    if (!res.ok) throw new Error(qu_cuowu_tishi(data, _moren_fuwu_bukeyong));
    zhuangtai.fuwu_ke_yong = Boolean(data.ok);

    yuanjian.hero_zhaiyao.textContent = zhuangtai.fuwu_ke_yong
      ? "服务已连接，开始采集或上传文件即可分析。"
      : _moren_fuwu_bukeyong;
  } catch (e) {
    zhuangtai.fuwu_ke_yong = false;
    yuanjian.hero_zhaiyao.textContent = qingli_wenben(e?.message) || _moren_fuwu_bukeyong;
  }
}

async function queren_fuwu_ke_yong() {
  if (zhuangtai.fuwu_ke_yong) return true;
  await jiazaijiankang();
  return zhuangtai.fuwu_ke_yong;
}

function xuanran_faxian(liebiao) {
  yuanjian.faxian_liebiao.innerHTML = "";

  if (!liebiao?.length) {
    yuanjian.faxian_liebiao.innerHTML = '<div class="finding-row"><span>暂无指标</span><span class="tag warn">待补充</span></div>';
    return;
  }

  liebiao.forEach((yi_tiao) => {
    const hang = document.createElement("div");
    hang.className = "finding-row";
    hang.innerHTML = `
      <span>${zhongwen_faxian_ming(qingli_wenben(yi_tiao.name || "-"))}</span>
      <span class="tag ${yi_tiao.ok ? "ok" : "warn"}">${zhongwen_faxian_zhi(qingli_wenben(yi_tiao.value || "-"))}</span>
    `;
    yuanjian.faxian_liebiao.appendChild(hang);
  });
}

function xuanran_jianyi(liebiao) {
  yuanjian.jianyi_liebiao.innerHTML = "";

  if (!liebiao?.length) {
    const p = document.createElement("p");
    p.textContent = "暂无额外建议。";
    yuanjian.jianyi_liebiao.appendChild(p);
    return;
  }

  liebiao.forEach((wenzi) => {
    const p = document.createElement("p");
    p.textContent = zhongwen_youxian(wenzi, "建议结合复测结果与临床表现综合判断。");
    yuanjian.jianyi_liebiao.appendChild(p);
  });
}

function xuanran_jieguo(data) {
  zhuangtai.dangqian_jieguo = data;

  const xinxin = (Number(data.confidence || 0) * 100).toFixed(1);
  const laiyuan = zhuangtai.yixuan_shebei_id
    ? `采集来源：${yuanjian.shebei_ming.textContent}`
    : "采集来源：上传文件或默认麦克风";

  yuanjian.jieguo_title.textContent = zhongwen_zhuangtai(data.status_label) || "分析完成";
  yuanjian.jieguo_xinxin.textContent = `置信度 ${xinxin}%`;
  yuanjian.jieguo_laiyuan.textContent = laiyuan;

  yuanjian.zhibiao_bpm.textContent = String(data.metrics?.bpm_estimate ?? "--");
  yuanjian.zhibiao_shichang.textContent = `${data.metrics?.duration_sec ?? "--"}s`;
  yuanjian.zhibiao_zhiliang.textContent = zhiliang_text(Number(data.metrics?.quality_score ?? 0));

  if (data.spectrogram_url) {
    yuanjian.pinpu_img.src = `${data.spectrogram_url}?t=${Date.now()}`;
  } else {
    yuanjian.pinpu_img.removeAttribute("src");
  }

  yuanjian.ai_zongjie.textContent = zhongwen_youxian(data.ai_summary, "本次分析已完成，建议结合复测判断。");
  yuanjian.ronghe_tishi.textContent = zhongwen_youxian(data.fusion_note, "");

  const llm_view = zhengli_llm_fuzhu(data.llm_assist || {});
  yuanjian.llm_biaoqian.textContent = fuzhu_biaoqian_text(llm_view.biaoqian);
  yuanjian.llm_liyou.textContent = llm_view.liyou;
  yuanjian.llm_jianyi.textContent = llm_view.jianyi;

  xuanran_faxian(data.findings || []);
  xuanran_jianyi(data.recommendations || []);
}

async function kaishi_fenxi(blob) {
  if (!(blob instanceof Blob) || blob.size <= 0) {
    alert("音频文件为空，请重新录音或上传。");
    xianshi_ye("cailu");
    return;
  }

  const ok = await queren_fuwu_ke_yong();
  if (!ok) {
    alert("服务暂时不可用，请稍后再试。");
    xianshi_ye("shouye");
    return;
  }

  yuanjian.btn_kaishi_fenxi.disabled = true;
  xianshi_ye("fenxi");

  let jindu = 6;
  yuanjian.jindu_text.textContent = `${jindu}%`;

  const jishi = window.setInterval(() => {
    jindu = Math.min(95, jindu + 5);
    yuanjian.jindu_text.textContent = `${jindu}%`;
  }, 180);

  try {
    const biaodan = new FormData();
    biaodan.append("audio", blob, zhuangtai.yixuan_ming);
    biaodan.append("mode", yuanjian.minan_kaiguan.checked ? "sensitive" : "normal");

    const res = await fetch("/api/analyze", {
      method: "POST",
      body: biaodan,
      headers: jia_zhongzhuan_tou(),
    });

    if (!res.ok) {
      const err = await anquan_du_json(res);
      throw new Error(qu_cuowu_tishi(err, _moren_fenxi_shibai));
    }

    const data = await anquan_du_json(res);
    if (!data || typeof data !== "object") {
      throw new Error(_moren_fenxi_shibai);
    }

    yuanjian.jindu_text.textContent = "100%";

    xuanran_jieguo(data);
    cun_lishi({ ...data, time: Date.now() });
    xianshi_ye("jieguo");
  } catch (e) {
    alert(qingli_wenben(e?.message) || _moren_fenxi_shibai);
    xianshi_ye("cailu");
  } finally {
    window.clearInterval(jishi);
    yuanjian.btn_kaishi_fenxi.disabled = !zhuangtai.yixuan_blob;
  }
}

function liaotian_zhuijia(jiaose, wenzi) {
  const hang = document.createElement("div");
  hang.className = `bubble-row ${jiaose}`;

  const paopao = document.createElement("div");
  paopao.className = `bubble ${jiaose === "user" ? "user" : "assistant"}`;
  paopao.textContent = qingli_wenben(wenzi);

  hang.appendChild(paopao);
  yuanjian.duihua_liebiao.appendChild(hang);
  yuanjian.duihua_liebiao.scrollTop = yuanjian.duihua_liebiao.scrollHeight;
}

function liaotian_zhengzai_huida_kaishi() {
  const hang = document.createElement("div");
  hang.id = "typingRow";
  hang.className = "bubble-row";
  hang.innerHTML = `
    <div class="bubble assistant">
      <div class="typing-dots"><span></span><span></span><span></span></div>
    </div>
  `;

  yuanjian.duihua_liebiao.appendChild(hang);
  yuanjian.duihua_liebiao.scrollTop = yuanjian.duihua_liebiao.scrollHeight;
}

function liaotian_zhengzai_huida_jieshu() {
  document.getElementById("typingRow")?.remove();
}

function liaotian_chushi_tishi() {
  if (yuanjian.duihua_liebiao.childElementCount) return;

  liaotian_zhuijia(
    "assistant",
    "你好，我是心音助手。开始前请先把麦克风放在图中 M 点附近。你可以问我采集方式、结果解读和复测建议。"
  );
}

async function fasong_duihua() {
  const wenti = yuanjian.duihua_input.value.trim();
  if (!wenti || zhuangtai.liaotian_fasong_zhong) return;

  zhuangtai.liaotian_fasong_zhong = true;
  yuanjian.btn_duihua_send.disabled = true;
  yuanjian.duihua_input.disabled = true;
  yuanjian.duihua_input.value = "";

  liaotian_zhuijia("user", wenti);
  liaotian_zhengzai_huida_kaishi();

  try {
    const ok = await queren_fuwu_ke_yong();
    if (!ok) throw new Error("服务暂时不可用");

    const shangxiawen = zhuangtai.dangqian_jieguo
      ? JSON.stringify({
          status_label: zhuangtai.dangqian_jieguo.status_label,
          class_label: zhuangtai.dangqian_jieguo.class_label,
          confidence: zhuangtai.dangqian_jieguo.confidence,
          metrics: zhuangtai.dangqian_jieguo.metrics,
        })
      : "";

    const res = await fetch("/api/assistant/chat", {
      method: "POST",
      headers: jia_zhongzhuan_tou({ "Content-Type": "application/json" }),
      body: JSON.stringify({ message: wenti, context: shangxiawen }),
    });

    if (!res.ok) {
      const err = await anquan_du_json(res);
      throw new Error(qu_cuowu_tishi(err, _moren_duihua_shibai));
    }

    const data = await anquan_du_json(res);
    liaotian_zhengzai_huida_jieshu();
    const huida = qingli_wenben(data.reply || data.answer || data.detail || "");
    liaotian_zhuijia("assistant", huida || "暂时无法回答，请稍后再试。");
  } catch (e) {
    liaotian_zhengzai_huida_jieshu();
    liaotian_zhuijia("assistant", qingli_wenben(e?.message) || _moren_liaotian_lianjie_shibai);
  } finally {
    zhuangtai.liaotian_fasong_zhong = false;
    yuanjian.btn_duihua_send.disabled = false;
    yuanjian.duihua_input.disabled = false;
    yuanjian.duihua_input.focus();
  }
}

async function kaishi_luyin() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    alert("当前设备不支持直接录音，请改用文件上传。");
    return;
  }

  try {
    await shuaxin_shebei(true);

    tingzhi_dangqian_liu();
    const liu = await navigator.mediaDevices.getUserMedia(shengyin_yueshu(zhuangtai.yixuan_shebei_id));
    if (!liu.getAudioTracks().length) {
      throw new Error("未检测到可用音频轨道");
    }
    zhuangtai.dangqian_liu = liu;

    const mime = xuan_mime();
    zhuangtai.kuai_men = [];

    zhuangtai.meiti_luqi = mime ? new MediaRecorder(liu, { mimeType: mime }) : new MediaRecorder(liu);
    zhuangtai.meiti_luqi.onerror = (e) => {
      const wenti = e?.error?.message || "录音过程中出现错误，请重试。";
      alert(qingli_wenben(wenti));
    };

    zhuangtai.meiti_luqi.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) {
        zhuangtai.kuai_men.push(e.data);
      }
    };

    zhuangtai.meiti_luqi.onstop = () => {
      const leixing = zhuangtai.meiti_luqi?.mimeType || zhuangtai.kuai_men[0]?.type || "audio/webm";
      const houzhui = leixing.includes("ogg") ? "ogg" : leixing.includes("mp4") ? "mp4" : "webm";

      if (!zhuangtai.kuai_men.length) {
        alert("录音数据为空，请重试。");
      } else {
        const blob = new Blob(zhuangtai.kuai_men, { type: leixing });
        shezhi_blob_yulan(blob, `heart-sound-${Date.now()}.${houzhui}`);
      }

      tingzhi_dangqian_liu();
      tingzhi_luyin_jishi();
      gengxin_luyin_ui(false);
      zhuangtai.meiti_luqi = null;
    };

    zhuangtai.meiti_luqi.start(250);
    kaishi_luyin_jishi();
    gengxin_luyin_ui(true);
  } catch (e) {
    tingzhi_dangqian_liu();
    gengxin_luyin_ui(false);
    alert(`无法开始录音：${e.message || "请检查麦克风权限"}`);
  }
}

function jieshu_luyin() {
  if (!zhuangtai.meiti_luqi) return;
  if (zhuangtai.meiti_luqi.state === "inactive") return;
  zhuangtai.meiti_luqi.stop();
}

async function zhuce_sw() {
  if (!("serviceWorker" in navigator)) return;
  try {
    await navigator.serviceWorker.register("/service-worker.js");
  } catch (_) {
    // ignore
  }
}

function dakai_duihua_ye() {
  xianshi_ye("duihua");
  liaotian_chushi_tishi();
}

function bangding_shijian() {
  yuanjian.btn_kaishi_cailu.addEventListener("click", () => xianshi_ye("cailu"));
  yuanjian.btn_kaishi_duihua.addEventListener("click", dakai_duihua_ye);

  yuanjian.nav_shouye.addEventListener("click", () => xianshi_ye("shouye"));
  yuanjian.nav_cailu.addEventListener("click", () => xianshi_ye("cailu"));
  yuanjian.nav_duihua.addEventListener("click", dakai_duihua_ye);

  yuanjian.btn_shuaxin_shebei.addEventListener("click", () => shuaxin_shebei(true));

  yuanjian.btn_qingchu_wenjian.addEventListener("click", qingkong_yixuan);

  yuanjian.wenjian_input.addEventListener("change", () => {
    const wenjian = yuanjian.wenjian_input.files?.[0];
    if (!wenjian) return;
    shezhi_blob_yulan(wenjian, wenjian.name || "upload.bin");
  });

  yuanjian.shebei_xuanze.addEventListener("change", async () => {
    zhuangtai.yixuan_shebei_id = yuanjian.shebei_xuanze.value;
    await shuaxin_shebei(false);
  });

  yuanjian.btn_luyin_kaishi.addEventListener("click", kaishi_luyin);
  yuanjian.btn_luyin_jieshu.addEventListener("click", jieshu_luyin);

  yuanjian.btn_kaishi_fenxi.addEventListener("click", () => {
    if (!zhuangtai.yixuan_blob) {
      alert("请先录音或上传文件。");
      return;
    }
    kaishi_fenxi(zhuangtai.yixuan_blob);
  });

  yuanjian.btn_jieguo_qu_duihua.addEventListener("click", dakai_duihua_ye);
  yuanjian.btn_jieguo_xincailu.addEventListener("click", () => xianshi_ye("cailu"));

  yuanjian.btn_fangda_pinpu.addEventListener("click", () => {
    const src = yuanjian.pinpu_img.getAttribute("src");
    if (!src) return;
    yuanjian.img_dialog_img.src = src;
    yuanjian.img_dialog.showModal();
  });

  yuanjian.img_dialog.addEventListener("click", () => yuanjian.img_dialog.close());

  yuanjian.btn_duihua_send.addEventListener("click", fasong_duihua);
  yuanjian.duihua_input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") fasong_duihua();
  });

  yuanjian.btn_fudong_gou.addEventListener("click", dakai_duihua_ye);

  // ── 小狗 gif 加载失败时回退到 icon-heart.svg ──
  const _gou_img = yuanjian.btn_fudong_gou.querySelector(".dog-icon");
  if (_gou_img) {
    const huigui_tubiao = () => {
      if (_gou_img.src.endsWith("/static/icon-heart.svg")) return;
      _gou_img.src = "/static/icon-heart.svg";
    };
    _gou_img.onerror = huigui_tubiao;
    _gou_img.onload = () => {
      if (!_gou_img.naturalWidth) huigui_tubiao();
    };
    window.setTimeout(() => {
      if (!_gou_img.complete || !_gou_img.naturalWidth) huigui_tubiao();
    }, 2200);
  }

  // ── 启动后校正小狗按钮可见性（防止初始状态异常） ──
  requestAnimationFrame(() => {
    const _dangqian_ye = Object.entries(yeMap).find(([, jie]) => !jie.classList.contains("hidden"));
    if (_dangqian_ye && _dangqian_ye[0] !== "duihua") {
      yuanjian.btn_fudong_gou.classList.remove("is-hidden");
    }
  });

  document.querySelectorAll(".quick-question").forEach((anniu) => {
    anniu.addEventListener("click", () => {
      yuanjian.duihua_input.value = anniu.textContent.trim();
      fasong_duihua();
    });
  });

  window.addEventListener("offline", () => {
    zhuangtai.fuwu_ke_yong = false;
    yuanjian.hero_zhaiyao.textContent = "网络已断开，恢复网络后可继续使用。";
  });

  window.addEventListener("online", jiazaijiankang);
}

async function qidong() {
  bangding_shijian();
  shua_lishi_jianjie();
  qingkong_yixuan();
  liaotian_chushi_tishi();

  await Promise.all([jiazaijiankang(), shuaxin_shebei(false), zhuce_sw()]);
  xianshi_ye("shouye");
}

qidong();
