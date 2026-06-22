// PatchForge 控制台 · 原生 JS
// 依赖：无。调用后端 /health /categories /inspect/{category_id}

(() => {
  const $ = (id) => document.getElementById(id);

  const els = {
    health: $("health"),
    category: $("category"),
    reloadCats: $("reloadCats"),
    file: $("file"),
    run: $("run"),
    orig: $("orig"),
    origSize: $("origSize"),
    heat: $("heatmap"),
    heatSize: $("heatSize"),
    score: $("score"),
    thr: $("thr"),
    verdict: $("verdict"),
    latency: $("latency"),
    catShown: $("catShown"),
    scoreBar: $("scoreBar"),
    thrMark: $("thrMark"),
    error: $("error"),
    errorMsg: $("errorMsg"),
    thrCurrent: $("thrCurrent"),
    thrSource: $("thrSource"),
    thrRange: $("thrRange"),
    thrInput: $("thrInput"),
    thrApply: $("thrApply"),
    thrReset: $("thrReset"),
    thrStats: $("thrStats"),
  };

  let currentFile = null;       // File object
  let currentObjURL = null;     // 原图 blob URL
  let lastScore = null;         // 用于 bar 归一化
  let lastThreshold = null;

  // -------------------- 错误显示 --------------------
  function showError(status, body) {
    els.error.hidden = false;
    const head = body && body.detail ? body.detail : (typeof body === "string" ? body : JSON.stringify(body));
    els.errorMsg.textContent = `[HTTP ${status}] ${head}`;
  }
  function clearError() {
    els.error.hidden = true;
    els.errorMsg.textContent = "";
  }

  // -------------------- 健康检查 --------------------
  async function checkHealth() {
    try {
      const r = await fetch("/health");
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const j = await r.json();
      els.health.classList.remove("ng", "warn");
      els.health.classList.add("ok");
      els.health.querySelector(".text").textContent =
        `ok · ${j.device} · ${j.num_categories} cats · ${j.num_stations} stations · v${j.version}`;
      // store threshold config for the input range
      window.__thrCfg = {
        min: j.threshold_min, max: j.threshold_max,
        k: j.threshold_quantile,
      };
      els.thrRange.textContent =
        `允许范围 ${j.threshold_min.toFixed(3)} ~ ${j.threshold_max.toFixed(3)} · 自动系数 k=${j.threshold_quantile}`;
      els.thrInput.min = j.threshold_min;
      els.thrInput.max = j.threshold_max;
    } catch (e) {
      els.health.classList.remove("ok", "warn");
      els.health.classList.add("ng");
      els.health.querySelector(".text").textContent = "服务不可达";
    }
  }

  // -------------------- 品类加载 --------------------
  // Cached per-category threshold info: { [id]: { threshold, source } }
const catMeta = new Map();

async function loadCategories() {
    try {
      const r = await fetch("/categories");
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const j = await r.json();
      const cats = j.categories || [];
      catMeta.clear();
      els.category.innerHTML = "";
      if (cats.length === 0) {
        const opt = document.createElement("option");
        opt.value = ""; opt.textContent = "（暂无已注册品类）";
        els.category.appendChild(opt);
      } else {
        for (const c of cats) {
          catMeta.set(c.category_id, {
            threshold: c.threshold, source: c.threshold_source || "manual",
          });
          const opt = document.createElement("option");
          opt.value = c.category_id;
          opt.textContent =
            `${c.category_id}  ·  thr=${c.threshold.toFixed(3)}  ·  ${c.threshold_source || "manual"}  ·  n=${c.num_samples}`;
          els.category.appendChild(opt);
        }
        const sep = document.createElement("option");
        sep.disabled = true; sep.textContent = "──────────";
        els.category.appendChild(sep);
        const custom = document.createElement("option");
        custom.value = "__custom__"; custom.textContent = "自定义…";
        els.category.appendChild(custom);
      }
      updateRunEnabled();
      refreshThresholdPanel();
    } catch (e) {
      showError(0, `加载品类失败：${e.message}`);
    }
  }

  // -------------------- 文件选择 --------------------
  els.file.addEventListener("change", () => {
    const f = els.file.files && els.file.files[0];
    if (!f) {
      currentFile = null;
      els.orig.removeAttribute("src");
      els.origSize.textContent = "";
      updateRunEnabled();
      return;
    }
    currentFile = f;
    if (currentObjURL) URL.revokeObjectURL(currentObjURL);
    currentObjURL = URL.createObjectURL(f);
    els.orig.src = currentObjURL;
    els.origSize.textContent = `${f.name}  ·  ${(f.size / 1024).toFixed(1)} KB`;

    // 重置右侧热力图与分数面板
    els.heat.removeAttribute("src");
    els.heatSize.textContent = "";
    resetScoreboard();
    clearError();
    updateRunEnabled();
  });

  // -------------------- 品类选择 --------------------
  els.category.addEventListener("change", () => {
    if (els.category.value === "__custom__") {
      const v = prompt("输入自定义 category_id（例如 cable / capsule / metal_nut）：");
      if (v && v.trim()) {
        // 插入并选中
        const opt = document.createElement("option");
        opt.value = v.trim(); opt.textContent = `${v.trim()}  ·  (自定义)`;
        // 放在分隔符前
        const sep = els.category.querySelector('option[disabled]');
        if (sep) els.category.insertBefore(opt, sep); else els.category.appendChild(opt);
        els.category.value = v.trim();
      } else {
        // 取消则回到第一个真实项
        const first = Array.from(els.category.options).find(o => o.value && o.value !== "__custom__");
        els.category.value = first ? first.value : "";
      }
    }
    updateRunEnabled();
    refreshThresholdPanel();
  });

  els.reloadCats.addEventListener("click", () => {
    loadCategories();
    checkHealth();
  });

  // -------------------- 运行检测 --------------------
  els.run.addEventListener("click", runInspect);

  async function runInspect() {
    const cat = (els.category.value || "").trim();
    if (!cat || cat === "__custom__") { showError(400, "请先选择或输入品类"); return; }
    if (!currentFile) { showError(400, "请先选择一张图片"); return; }

    clearError();
    setRunning(true);

    const fd = new FormData();
    fd.append("file", currentFile);
    fd.append("return_heatmap", "true");

    try {
      const r = await fetch(`/inspect/${encodeURIComponent(cat)}`, { method: "POST", body: fd });
      const txt = await r.text();
      let body;
      try { body = JSON.parse(txt); } catch { body = txt; }
      if (!r.ok) { showError(r.status, body); setRunning(false); return; }
      renderResult(body);
    } catch (e) {
      showError(0, `网络错误：${e.message}`);
    } finally {
      setRunning(false);
    }
  }

  // -------------------- 结果渲染 --------------------
  function renderResult(j) {
    // 图片
    if (j.heatmap_png_b64) {
      els.heat.src = `data:image/png;base64,${j.heatmap_png_b64}`;
      const kb = Math.round((j.heatmap_png_b64.length * 3) / 4 / 1024);
      els.heatSize.textContent = `PNG · ${kb} KB`;
    }
    // 数字
    lastScore = Number(j.score);
    lastThreshold = Number(j.threshold);
    els.score.textContent = lastScore.toFixed(4);
    els.thr.textContent = lastThreshold.toFixed(4);
    els.latency.textContent = Number(j.latency_ms).toFixed(1);
    els.catShown.textContent = j.category_id || "–";
    // 状态徽章
    els.verdict.classList.remove("ok", "ng", "spin");
    if (j.is_anomaly) {
      els.verdict.classList.add("ng");
      els.verdict.textContent = "NG · 异常";
    } else {
      els.verdict.classList.add("ok");
      els.verdict.textContent = "OK · 合格";
    }
    // bar: 取 score 和 threshold 中较大者作为 100%
    const max = Math.max(lastScore, lastThreshold, 1e-6) * 1.2;
    const pctScore = Math.min(100, (lastScore / max) * 100);
    const pctThr   = Math.min(100, (lastThreshold / max) * 100);
    els.scoreBar.style.width = pctScore + "%";
    els.scoreBar.classList.toggle("ng", !!j.is_anomaly);
    els.thrMark.style.left = pctThr + "%";
    // 同步阈值面板
    catMeta.set(j.category_id, { threshold: lastThreshold, source: "manual" });
    refreshThresholdPanel();
  }

  function resetScoreboard() {
    lastScore = null; lastThreshold = null;
    els.score.textContent = "–";
    els.thr.textContent = "–";
    els.latency.textContent = "–";
    els.catShown.textContent = "–";
    els.verdict.textContent = "–";
    els.verdict.classList.remove("ok", "ng");
    els.scoreBar.style.width = "0%";
    els.scoreBar.classList.remove("ng");
    els.thrMark.style.left = "0%";
  }

  // -------------------- 阈值面板 --------------------
  function refreshThresholdPanel() {
    const cat = (els.category.value || "").trim();
    if (!cat || cat === "__custom__") {
      els.thrCurrent.textContent = "–";
      els.thrSource.textContent = "–";
      els.thrSource.classList.remove("auto", "manual", "default");
      els.thrStats.textContent = "请先选择已注册品类";
      els.thrInput.value = "";
      els.thrInput.disabled = true;
      els.thrApply.disabled = true;
      els.thrReset.disabled = true;
      return;
    }
    const meta = catMeta.get(cat);
    if (!meta) {
      els.thrCurrent.textContent = "–";
      els.thrSource.textContent = "–";
      els.thrStats.textContent = "(未缓存，请重新加载品类)";
      els.thrInput.disabled = true;
      els.thrApply.disabled = true;
      els.thrReset.disabled = true;
      return;
    }
    els.thrCurrent.textContent = meta.threshold.toFixed(4);
    els.thrSource.textContent = meta.source;
    els.thrSource.classList.remove("auto", "manual", "default");
    els.thrSource.classList.add(meta.source);
    els.thrInput.value = meta.threshold.toFixed(4);
    els.thrInput.disabled = false;
    els.thrApply.disabled = false;
    els.thrReset.disabled = false;

    // fetch detail for calibration stats
    fetch(`/categories/${encodeURIComponent(cat)}`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (!d) { els.thrStats.textContent = ""; return; }
        const s = d.threshold_auto_stats || {};
        const lines = [];
        if (d.threshold_source === "auto" && s.n_scores) {
          lines.push(
            `auto: n=${s.n_scores}  max=${(+s.max).toExponential(2)}  ` +
            `mean=${(+s.mean).toExponential(2)}  min=${(+s.min).toExponential(2)}`);
          lines.push(
            `clamp(raw=${(+s.raw).toExponential(2)} × ${s.k} → [${(+els.thrInput.min).toFixed(3)}, ${(+els.thrInput.max).toFixed(3)}] = ${(+s.clamped).toFixed(4)})`);
        } else if (d.threshold_source === "manual") {
          lines.push("manual: 由用户设置");
        } else {
          lines.push("default: 占位阈值，建议重新注册品类以自动校准");
        }
        if (d.has_memory_bank) lines.push(`memory bank: ${d.memory_size} patches`);
        els.thrStats.textContent = lines.join("\n");
      })
      .catch(() => {});
  }

  els.thrApply.addEventListener("click", async () => {
    const cat = (els.category.value || "").trim();
    const v = parseFloat(els.thrInput.value);
    if (!cat || !isFinite(v)) return;
    try {
      const r = await fetch(`/categories/${encodeURIComponent(cat)}/threshold`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ threshold: v }),
      });
      if (!r.ok) {
        const t = await r.text();
        showError(r.status, `设置阈值失败：${t}`);
        return;
      }
      const j = await r.json();
      catMeta.set(cat, { threshold: j.threshold, source: j.threshold_source });
      refreshThresholdPanel();
      clearError();
      // 同步到 scoreboard 当前显示
      lastThreshold = j.threshold;
      els.thr.textContent = j.threshold.toFixed(4);
      // 重算 bar
      const max = Math.max(lastScore || 0, lastThreshold, 1e-6) * 1.2;
      const pctThr = Math.min(100, (lastThreshold / max) * 100);
      els.thrMark.style.left = pctThr + "%";
    } catch (e) {
      showError(0, `网络错误：${e.message}`);
    }
  });

  els.thrReset.addEventListener("click", () => {
    // "自动" 按钮仅作为提示：自动校准只在注册时发生；跳转到 curl 帮助
    alert(
      "自动阈值校准只在注册品类时执行。\n" +
      "要重新校准，请用 curl/脚本重新调用 /categories/register：\n\n" +
      `curl -X POST http://<host>:8000/categories/register \\\n` +
      `  -F "category_id=<id>" -F "files=@<normal_img>.png" ...`
    );
  });

// -------------------- 状态：运行中 --------------------
  function setRunning(running) {
    if (running) {
      els.run.disabled = true;
      els.run.textContent = "检测中…";
      els.verdict.classList.remove("ok", "ng");
      els.verdict.classList.add("spin");
      els.verdict.textContent = "…";
    } else {
      els.run.disabled = !currentFile || !els.category.value || els.category.value === "__custom__";
      els.run.textContent = "运行检测";
    }
    updateRunEnabled();
  }

  function updateRunEnabled() {
    if (els.run.disabled && els.run.textContent !== "检测中…") {
      // run 已被禁用是合理的（如果文件/品类缺失）
    }
    const ok = !!currentFile && !!els.category.value && els.category.value !== "__custom__";
    if (els.run.textContent !== "检测中…") els.run.disabled = !ok;
  }

  // -------------------- 初始化 --------------------
  checkHealth();
  loadCategories();
  setInterval(checkHealth, 15000);  // 周期性刷新健康状态
})();