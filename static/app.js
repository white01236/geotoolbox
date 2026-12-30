/* GeoPipe 前端工具编排工作台 */
(function () {
  const $ = (id) => document.getElementById(id);
  const state = { tools: [], samples: [], uploads: [], sequence: [], native: null };

  async function api(path, payload) {
    const opts = payload === undefined
      ? { method: 'GET' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) };
    const resp = await fetch(path, opts);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`);
    return data;
  }

  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove('show'), 3200);
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function readFileAsDataURL(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(new Error('读取文件失败'));
      r.readAsDataURL(file);
    });
  }

  function selectedSpec(id) {
    const val = $(id).value;
    if (!val) return null;
    if (val.startsWith('sample:')) return { sample: val.slice(7) };
    if (val.startsWith('upload:')) return { image_id: val.slice(7) };
    return null;
  }

  function renderSelectors() {
    const sampleOpts = state.samples.map((s) => `<option value="sample:${esc(s.id)}">${esc(s.title)}</option>`).join('');
    const uploadOpts = state.uploads.map((u) => `<option value="upload:${esc(u.image_id)}">${esc(u.title)}</option>`).join('');
    const html = `<optgroup label="内置示例影像">${sampleOpts}</optgroup>` +
      (uploadOpts ? `<optgroup label="已上传影像">${uploadOpts}</optgroup>` : '');
    const p = $('primarySel').value;
    const s = $('secondarySel').value;
    $('primarySel').innerHTML = html;
    $('secondarySel').innerHTML = '<option value="">（不使用第二影像）</option>' + html;
    $('primarySel').value = p && [...$('primarySel').options].some((o) => o.value === p) ? p : 'sample:scene-rgb.png';
    $('secondarySel').value = s && [...$('secondarySel').options].some((o) => o.value === s) ? s : 'sample:scene-red.png';
    renderPreview();
  }

  function renderPreview() {
    const spec = selectedSpec('primarySel');
    const list = spec && spec.sample ? state.samples : state.uploads;
    const key = spec && (spec.sample || spec.image_id);
    const item = list.find((x) => (x.id || x.image_id) === key);
    $('imgPreview').innerHTML = item ? `<img src="${item.preview}" alt="主影像预览">` : '<span class="muted">无预览</span>';
  }

  function renderTools() {
    const groups = {};
    state.tools.forEach((t) => { (groups[t.category] ||= []).push(t); });
    $('toolList').innerHTML = Object.entries(groups).map(([cat, items]) =>
      `<div class="cat-label">${esc(cat)}</div>` + items.map((t) => `
        <div class="tool-item" title="${esc(t.description)}">
          <div><div class="name">${esc(t.label)}${t.native && state.native && state.native.available ? ' <span class="badge native" style="padding:1px 6px;font-size:10px">C++</span>' : ''}</div><div class="desc">${esc(t.name)}</div></div>
          <button class="add-btn" data-tool="${esc(t.name)}">＋</button>
        </div>`).join('')
    ).join('');
    $('toolList').querySelectorAll('.add-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tool = state.tools.find((t) => t.name === btn.dataset.tool);
        const params = {};
        (tool.params || []).forEach((p) => { if ('default' in p) params[p.name] = p.default; });
        state.sequence.push({ tool: tool.name, params });
        renderSequence();
        toast(`已加入序列：${tool.label}`);
      });
    });
  }

  function renderSequence() {
    $('seqCount').textContent = String(state.sequence.length);
    $('sequenceBar').innerHTML = state.sequence.length
      ? '<span class="muted">手动序列：</span>' + state.sequence.map((s, i) => {
          const t = state.tools.find((x) => x.name === s.tool);
          return `<span class="seq-chip">${i + 1}. ${esc(t ? t.label : s.tool)}<button data-idx="${i}">×</button></span>`;
        }).join('') + '<span class="muted">（执行时优先使用此序列）</span>'
      : '<span class="muted">当前由智能体根据自然语言自动规划</span>';
    $('sequenceBar').querySelectorAll('button').forEach((b) => {
      b.addEventListener('click', () => { state.sequence.splice(Number(b.dataset.idx), 1); renderSequence(); });
    });
  }

  function renderPlan(r) {
    $('planBox').innerHTML = `
      <div class="card">
        <div class="card-title"><h3>执行计划</h3><span class="badge subtle">${esc(r.source)}</span></div>
        ${r.steps && r.steps.length
          ? r.steps.map((s, i) => `<div class="plan-item"><span>${i + 1}. <b>${esc(s.tool)}</b> — ${esc(s.reason || '')}</span><span class="param-line">${esc(JSON.stringify(s.params || {}))}</span></div>`).join('')
          : `<p class="muted">${esc(r.message || '未生成工具步骤')}</p>`}
      </div>`;
    return r;
  }

  function renderResult(r) {
    $('traceBody').innerHTML = r.trace && r.trace.length
      ? r.trace.map((t) => `<div class="trace-item">${esc(t)}</div>`).join('')
      : '<p class="muted">无调用轨迹</p>';
    $('result').innerHTML = r.steps && r.steps.length
      ? r.steps.map((s) => {
          const metricHtml = Object.entries(s.metrics || {}).filter(([k, v]) => !Array.isArray(v) && typeof v !== 'object')
            .map(([k, v]) => `<span class="metric">${esc(k)} <b>${esc(v)}</b></span>`).join('');
          return `
            <div class="card ${s.status === 'error' ? 'error-card' : ''}">
              <div class="step-head">
                <span class="step-no">${s.step}</span>
                <h3>${esc(s.label || s.tool)}</h3>
                <span class="badge subtle">${esc(s.tool)}</span>
                <span class="badge ${s.backend === 'cpp' ? 'native' : 'subtle'}">${s.backend === 'cpp' ? 'C++ 内核' : 'NumPy'}</span>
                <span class="muted">${s.elapsed_ms} ms</span>
                <span class="badge ${s.status === 'error' ? '' : 'subtle'}">${s.status === 'error' ? '失败' : '成功'}</span>
              </div>
              <div class="step-body">
                ${s.preview ? `<img src="${s.preview}" alt="步骤输出">` : ''}
                <div class="step-info">
                  <div>${esc(s.message)}</div>
                  <div class="param-line" style="margin-top:6px">params: ${esc(JSON.stringify(s.params || {}))}</div>
                  ${metricHtml ? `<div class="metrics">${metricHtml}</div>` : ''}
                  ${s.output ? `<div class="muted" style="margin-top:6px">数据流输出：${esc(s.output.name)} · ${s.output.width}×${s.output.height} · ${s.output.bands} 波段</div>` : ''}
                </div>
              </div>
            </div>`;
        }).join('') +
        (r.final_preview
          ? `<div class="card"><div class="card-title"><h3>最终结果</h3><button class="secondary-btn" id="downloadBtn">下载 PNG</button></div>
             <img class="preview-img" src="${r.final_preview}" alt="最终结果" style="max-width:100%;max-height:320px;border-radius:8px"></div>`
          : '')
      : `<div class="card">${esc(r.message || '无执行结果')}</div>`;
    const dl = $('downloadBtn');
    if (dl) dl.addEventListener('click', () => {
      const a = document.createElement('a');
      a.href = r.final_preview;
      a.download = 'geopipe-result.png';
      a.click();
    });
  }

  async function loadHistory() {
    const h = await api('/api/history');
    $('historyBody').innerHTML = h.history.length
      ? h.history.slice(0, 12).map((x) => `<div class="trace-item">${esc(x.query || x.tools.join(' → '))}<br><span style="opacity:.7">${esc(x.tools.join(' → '))} · ${x.elapsed_ms}ms</span></div>`).join('')
      : '<p class="muted">暂无历史</p>';
  }

  async function refreshAll() {
    const [health, toolsData, sampleData, imageData, history] = await Promise.all([
      api('/api/health'), api('/api/tools'), api('/api/samples'), api('/api/images'), api('/api/history'),
    ]);
    state.tools = toolsData.tools;
    state.samples = sampleData.samples;
    state.uploads = imageData.images;
    state.native = health.native || null;
    const nb = $('nativeBadge');
    nb.textContent = state.native && state.native.available
      ? `C++ 加速 · ${state.native.version || 'ready'}` : 'C++ 未启用（NumPy 降级）';
    nb.classList.toggle('off', !state.native || !state.native.available);
    $('statsBadge').textContent = `${health.tools} 工具 · ${health.samples} 示例 · ${health.uploads} 上传`;
    $('modeBadge').textContent = health.capabilities.llm_planner ? 'LLM 规划' : '规则规划';
    renderSelectors();
    renderTools();
    renderSequence();
    $('historyBody').innerHTML = history.history.length
      ? history.history.slice(0, 12).map((x) => `<div class="trace-item">${esc(x.query || x.tools.join(' → '))}<br><span style="opacity:.7">${esc(x.tools.join(' → '))} · ${x.elapsed_ms}ms</span></div>`).join('')
      : '<p class="muted">暂无历史</p>';
  }

  function buildPayload() {
    const payload = {
      query: $('queryInput').value.trim(),
      primary: selectedSpec('primarySel'),
      secondary: selectedSpec('secondarySel'),
    };
    if (state.sequence.length) payload.steps = state.sequence;
    return payload;
  }

  function bindEvents() {
    $('themeBtn').addEventListener('click', () => {
      document.documentElement.dataset.theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    });
    $('primarySel').addEventListener('change', renderPreview);
    $('quickRow').addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (chip) { $('queryInput').value = chip.dataset.q; $('runForm').requestSubmit(); }
    });
    $('clearSeqBtn').addEventListener('click', () => { state.sequence = []; renderSequence(); toast('已恢复自动规划'); });
    $('benchBtn').addEventListener('click', async () => {
      $('benchBox').innerHTML = '<div class="card"><p class="muted">正在用 512×512 合成影像对比 C++ 与 NumPy 算子…</p></div>';
      try {
        const b = await api('/api/bench', { size: 512, repeats: 3 });
        if (!b.available) {
          $('benchBox').innerHTML = `<div class="card"><p class="muted">C++ 内核不可用：${esc(b.native && b.native.error || '未检测到编译器')}</p></div>`;
          return;
        }
        const rows = b.results.map((r) => `<tr>
          <td>${esc(r.label)}</td><td class="num">${esc(r.tool)}</td>
          <td class="num">${r.numpy_ms} ms</td><td class="num">${r.cpp_ms} ms</td>
          <td class="num speedup">${r.speedup}×</td>
          <td class="num">${r.max_pixel_diff} / ${r.metrics_match ? '一致' : '差异'}</td>
        </tr>`).join('');
        $('benchBox').innerHTML = `<div class="card">
          <div class="card-title"><h3>C++ 性能基准（${b.size}×${b.size}，各取 ${b.repeats} 次最快）</h3>
          <span class="badge native">${esc(b.native.compiler || 'C++')}</span></div>
          <table class="bench-table"><thead><tr><th>算子</th><th>工具名</th><th>NumPy</th><th>C++</th><th>加速比</th><th>最大像素差 / 指标</th></tr></thead>
          <tbody>${rows}</tbody></table></div>`;
      } catch (err) { $('benchBox').innerHTML = `<div class="card error-card">${esc(err.message)}</div>`; }
    });
    $('planOnlyBtn').addEventListener('click', async () => {
      try {
        const payload = buildPayload();
        const r = await api('/api/plan', { query: payload.query, steps: payload.steps });
        renderPlan(r);
      } catch (err) { toast(err.message); }
    });
    $('runForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const payload = buildPayload();
      if (!payload.query && !payload.steps) { toast('请输入编排指令或加入工具'); return; }
      $('result').innerHTML = '<p class="muted">规划并执行中…</p>';
      try {
        const plan = await api('/api/plan', { query: payload.query, steps: payload.steps });
        renderPlan(plan);
        const r = await api('/api/run', payload);
        renderResult(r);
        await loadHistory();
      } catch (err) { $('result').innerHTML = `<div class="card error-card">${esc(err.message)}</div>`; }
    });
    $('uploadBtn').addEventListener('click', async () => {
      const file = $('uploadFile').files[0];
      if (!file) { toast('请先选择影像文件'); return; }
      try {
        const r = await api('/api/images', { name: file.name, data: await readFileAsDataURL(file) });
        toast('影像已入库');
        await refreshAll();
        $('primarySel').value = 'upload:' + r.image_id;
        renderPreview();
      } catch (err) { toast(err.message); }
    });
  }

  async function init() {
    bindEvents();
    try {
      await refreshAll();
      // 默认演示一次 NDVI + 植被提取
      $('queryInput').value = '计算 NDVI 并提取植被区域';
      $('primarySel').value = 'sample:scene-nir.png';
      $('secondarySel').value = 'sample:scene-red.png';
      renderPreview();
      $('runForm').requestSubmit();
    } catch (err) { toast(err.message); }
  }
  init();
})();
