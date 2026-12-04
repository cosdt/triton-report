/* Feature dashboard — hash-routed single page, static JSON only.
 * Routes:
 *   #/{project}/{range}                     overview
 *   #/{project}/{range}/features            feature list (filters)
 *   #/{project}/{range}/features/{id}       feature detail
 *   #/{project}/{range}/commits/{sha}       commit detail
 * All dynamic text is HTML-escaped and templates are parsed into an inert
 * document (DOMParser) and stripped of scripts / event handlers before being
 * adopted into the page, because commit titles are third-party content.
 */
(function () {
  'use strict';

  const REPOS = { triton: 'triton-lang/triton', 'triton-ascend': 'triton-lang/triton-ascend' };
  const IMPACT_ORDER = { high: 0, medium: 1, low: 2, none: 3, unanalyzed: 4 };
  const IMPACT_COLOR = { high: '#c0392b', medium: '#e67e22', low: '#1f9d55', none: '#8a94a6', unanalyzed: '#b8c0cc' };
  const KIND_COLOR = { new_feature: '#059669', improvement: '#2563eb', perf: '#7c3aed', refactor: '#0891b2',
    breaking_change: '#c0392b', hardware_specific: '#ea580c', infra_docs_tests: '#8a94a6' };
  const app = document.getElementById('app');
  const cache = new Map();
  let BASE = null;
  let manifest = null;
  let state = null;
  let filters = { q: '', impact: '', kind: '', area: '', sort: 'impact' };

  // ---------------------------------------------------------------- helpers
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const ghCommit = (p, sha) => `https://github.com/${REPOS[p] || 'triton-lang/triton'}/commit/${sha}`;
  const ghPR = (p, n) => (n ? `https://github.com/${REPOS[p] || 'triton-lang/triton'}/pull/${n}` : null);
  const pct = (a, b) => (b ? Math.round((100 * a) / b) + '%' : '0%');

  /** Parse a template into an inert document, strip anything executable, adopt into `node`. */
  function setHTML(node, html) {
    const doc = new DOMParser().parseFromString(html, 'text/html');
    doc.querySelectorAll('script, iframe, object, embed, link[rel="stylesheet"], meta').forEach((e) => e.remove());
    doc.body.querySelectorAll('*').forEach((el) => {
      [...el.attributes].forEach((a) => {
        const name = a.name.toLowerCase();
        if (name.startsWith('on') || ((name === 'href' || name === 'src') && /^\s*javascript:/i.test(a.value))) el.removeAttribute(a.name);
      });
    });
    node.replaceChildren(...doc.body.childNodes);
  }

  async function fetchJSON(path) {
    if (cache.has(path)) return cache.get(path);
    if (BASE === null) {
      for (const cand of ['data/', '../data/', '/triton-report/data/']) {
        try { const r = await fetch(cand + 'views/manifest.json', { cache: 'no-cache' }); if (r.ok) { BASE = cand; break; } } catch (e) { /* next */ }
      }
      if (BASE === null) BASE = 'data/';
    }
    const res = await fetch(BASE + path, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`${res.status} ${path}`);
    const data = await res.json();
    cache.set(path, data);
    return data;
  }

  function parseHash() {
    const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
    const [project, range, view, id] = parts;
    return { project: project || null, range: range || null, view: view || 'overview', id: id || null };
  }
  function nav(project, range, view, id) {
    const parts = [project, range];
    if (view && view !== 'overview') parts.push(view);
    if (id) parts.push(id);
    location.hash = '#/' + parts.join('/');
  }
  const impBadge = (lvl) => `<span class="imp ${esc(lvl || 'unanalyzed')}">${esc(lvl === 'unanalyzed' || !lvl ? '未分析' : lvl)}</span>`;
  const effBadge = (e) => (e ? `<span class="eff ${esc(e)}">${esc(e)}</span>` : '<span class="muted">-</span>');
  const kindBadge = (k) => `<span class="kind ${esc(k)}">${esc((k || '').replace(/_/g, ' '))}</span>`;
  const roleTag = (r) => `<span class="role ${esc(r)}">${r === 'core' ? '核心' : '配套'}</span>`;
  const featLink = (v, f, cls) => `<a href="#/${esc(v.project)}/${esc(v.range)}/features/${esc(f.id)}" class="${cls || ''}">${esc(f.name)}</a>`;

  // ---------------------------------------------------------------- top bar
  function renderTopbar() {
    setHTML(document.getElementById('project-tabs'), Object.entries(manifest.projects).map(([name, p]) =>
      `<button data-project="${esc(name)}" class="${name === state.project ? 'active' : ''}">${esc(p.label)}</button>`).join(''));
    document.querySelectorAll('#project-tabs button').forEach((b) => { b.onclick = () => {
      const p = manifest.projects[b.dataset.project];
      nav(b.dataset.project, p.default_range || p.ranges[0].label);
    }; });
    const sel = document.getElementById('range-select');
    const proj = manifest.projects[state.project] || { ranges: [] };
    setHTML(sel, proj.ranges.map((r) =>
      `<option value="${esc(r.label)}" ${r.label === state.range ? 'selected' : ''}>${esc(r.label)} · ${r.features} 个特性 · ${esc(r.from_date || '?')} ~ ${esc(r.to_date || 'now')}</option>`).join(''));
    sel.onchange = () => nav(state.project, sel.value);
    document.querySelectorAll('.view-tabs a').forEach((a) => {
      a.classList.toggle('active', a.dataset.view === state.view);
      a.href = `#/${state.project}/${state.range}${a.dataset.view === 'features' ? '/features' : ''}`;
    });
  }
  function setBadge(open, frozen) {
    const b = document.getElementById('range-badge');
    b.textContent = open ? '进行中 · 每日更新' : frozen ? '已封板' : '闭区间 · 未封板';
    b.className = 'badge ' + (open ? 'open' : 'frozen');
  }
  function setFooter(view) {
    document.getElementById('footer-meta').textContent =
      `数据生成于 ${view.generated_at || '?'} · 图：${view.stats?.communities ?? '-'} 个社区 → ${view.stats?.clusters ?? '-'} 个候选簇`;
  }

  // ---------------------------------------------------------------- overview
  function renderOverview(view, index) {
    const k = view.kpi, triton = view.project === 'triton';
    setBadge(view.range.endsWith('HEAD'), view.frozen);
    const impactChips = Object.entries(k.impact || {}).sort((a, b) => (IMPACT_ORDER[a[0]] ?? 9) - (IMPACT_ORDER[b[0]] ?? 9))
      .map(([l, n]) => `<span class="chip"><span class="dot" style="background:${IMPACT_COLOR[l] || '#999'}"></span>${esc(l === 'unanalyzed' ? '未分析' : l)} <b>${n}</b></span>`).join('');
    const effortChips = Object.entries(k.effort || {}).map(([e, n]) => `<span class="chip"><span class="eff ${esc(e)}">${esc(e)}</span> <b>${n}</b></span>`).join('');
    const kindChips = Object.entries(k.kinds || {}).sort((a, b) => b[1] - a[1]).map(([kk, n]) => `<span class="chip">${kindBadge(kk)} <b>${n}</b></span>`).join('');
    const hot = (view.hot_areas || []).slice(0, 10);
    const maxHot = hot[0]?.[1] || 1;
    const highList = index.features.filter((f) => ['high', 'medium'].includes(f.impact_level))
      .sort((a, b) => (IMPACT_ORDER[a.impact_level] - IMPACT_ORDER[b.impact_level]) || (b.commit_count - a.commit_count));
    const others = view.other_commits || [];
    const otherByArea = Object.entries(index.other_bucket?.by_area || {}).sort((a, b) => b[1] - a[1]);
    // features re-clustered but not re-analysed yet: say so instead of leaving the columns blank
    const unanalyzed = triton && k.features > 0 && (k.impact?.unanalyzed || 0) === k.features;

    setHTML(app, `
      <div class="page-head"><h1>总览</h1><span class="muted">${esc(view.project)} · ${esc(view.range)} · ${esc(view.from_date || '?')} ~ ${esc(view.to_date || 'now')}${triton && view.context_note ? ' · ' + esc(view.context_note) : ''}</span></div>
      ${unanalyzed ? '<div class="notice">聚类评估中：本区间的特性来自最近一次聚类，昇腾影响与适配方案尚未按当前特性重新分析，聚类稳定后统一更新。</div>' : ''}
      <div class="kpi-grid">
        <div class="kpi"><div class="label">特性</div><div class="value">${k.features}</div><div class="sub">单 commit 特性 ${k.single_commit_features} · 平均置信度 ${k.mean_confidence}</div></div>
        <div class="kpi"><div class="label">commit 总数</div><div class="value">${k.total_commits}</div><div class="sub">归属特性 ${k.feature_commits} · 其他变更 ${k.other_commits}（${pct(k.other_commits, k.total_commits)}）</div></div>
        ${triton ? `<div class="kpi"><div class="label">昇腾影响</div><div class="chips" style="margin-top:6px">${impactChips || '<span class="muted">未分析</span>'}</div><div class="sub" style="margin-top:8px">工作量 ${effortChips || '-'}</div></div>` : ''}
        <div class="kpi"><div class="label">类别</div><div class="chips" style="margin-top:6px">${kindChips}</div></div>
      </div>
      <div class="panel"><h2>特性时间线 <span class="muted" style="font-weight:400">（点击进入特性）</span></h2>${timelineSVG(view)}${legend(view)}</div>
      <div class="panel"><h2>热点区域 <span class="muted" style="font-weight:400">（按 commit 数）</span></h2>
        <div class="bars">${hot.map(([a, n]) => `<div class="bar-row"><span>${esc(a)}</span><div class="bar-track"><div class="bar-fill" style="width:${(100 * n) / maxHot}%"></div></div><span class="muted">${n}</span></div>`).join('') || '<span class="muted">无</span>'}</div></div>
      ${triton && highList.length ? `<div class="panel"><h2>需要关注的特性 <span class="muted" style="font-weight:400">（影响 high / medium）</span></h2>
        <table class="grid"><tr><th>特性</th><th>影响</th><th>工作量</th><th>commits</th><th>区间</th></tr>
        ${highList.map((f) => `<tr><td>${featLink(view, f, 'feat-name')}<div class="muted" style="font-size:12px;max-width:560px">${esc(f.summary || '')}</div></td>
          <td>${impBadge(f.impact_level)}</td><td>${effBadge(f.effort)}</td><td class="num">${f.commit_count}</td><td class="muted">${esc(f.first_seen)} ~ ${esc(f.last_seen)}</td></tr>`).join('')}</table></div>` : ''}
      <div class="panel"><h2>其他变更 <span class="muted" style="font-weight:400">（${others.length} 个未归入特性的 commit）</span></h2>
        <div class="chips">${otherByArea.map(([a, n]) => `<span class="chip">${esc(a)} <b>${n}</b></span>`).join('')}</div>
        <details style="margin-top:8px"><summary>查看全部 commit</summary>
          <ul class="other-list">${others.map((c) => `<li><span class="muted">${esc(c.date)}</span> <a href="#/${esc(view.project)}/${esc(view.range)}/commits/${esc(c.sha)}">${esc(c.title)}</a> <span class="muted">[${esc(c.area || '-')}]</span></li>`).join('')}</ul></details></div>`);
    document.querySelectorAll('.tl-bar').forEach((el) => { el.onclick = () => nav(view.project, view.range, 'features', el.dataset.id); });
    setFooter(view);
  }

  function timelineSVG(view) {
    const items = (view.timeline || []).filter((t) => t.first_seen);
    if (!items.length) return '<div class="muted">无</div>';
    const W = 1180, labelW = 240, rowH = 18, top = 24, H = top + items.length * rowH + 6;
    const d = (s) => new Date(s + 'T00:00:00Z').getTime();
    const t0 = d(view.from_date || items[0].first_seen) - 3 * 86400000;
    const t1 = d(view.to_date || items[items.length - 1].last_seen) + 3 * 86400000;
    const x = (s) => labelW + ((d(s) - t0) / (t1 - t0)) * (W - labelW - 10);
    let svg = `<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let i = 0; i <= 4; i++) {
      const tt = t0 + ((t1 - t0) * i) / 4, xx = labelW + ((W - labelW - 10) * i) / 4;
      svg += `<line x1="${xx}" y1="${top - 6}" x2="${xx}" y2="${H - 4}" stroke="#e5e7eb"/>` +
        `<text class="tl-axis" x="${xx}" y="12" text-anchor="middle">${new Date(tt).toISOString().slice(0, 10)}</text>`;
    }
    items.forEach((t, i) => {
      const y = top + i * rowH;
      const color = view.project === 'triton' ? (IMPACT_COLOR[t.impact_level || 'unanalyzed'] || '#999') : (KIND_COLOR[t.kind] || '#999');
      const x1 = x(t.first_seen), x2 = Math.max(x(t.last_seen), x1 + 3);
      const name = t.name.length > 34 ? t.name.slice(0, 33) + '…' : t.name;
      svg += `<text class="tl-label" x="${labelW - 8}" y="${y + 12}" text-anchor="end">${esc(name)}</text>` +
        `<rect class="tl-bar" data-id="${esc(t.id)}" x="${x1}" y="${y + 3}" width="${x2 - x1}" height="${rowH - 7}" fill="${color}"/>`;
    });
    return `<div class="timeline">${svg}</svg></div>`;
  }
  function legend(view) {
    const m = view.project === 'triton' ? IMPACT_COLOR : KIND_COLOR;
    return `<div class="legend">${Object.entries(m).map(([k, c]) => `<span><span class="dot" style="background:${c}"></span>${esc(k)}</span>`).join('')}</div>`;
  }

  // ---------------------------------------------------------------- list
  function renderList(view, index) {
    setBadge(view.range.endsWith('HEAD'), view.frozen);
    const triton = view.project === 'triton';
    const areas = [...new Set(index.features.flatMap((f) => f.areas || []))].sort();
    const kinds = [...new Set(index.features.map((f) => f.kind))].sort();
    const rows = filterSort(index.features);
    const opt = (list, current, labelAll) => `<option value="">${labelAll}</option>` + list.map((v) => `<option ${current === v ? 'selected' : ''}>${esc(v)}</option>`).join('');
    setHTML(app, `
      <div class="page-head"><h1>特性列表</h1><span class="muted">${rows.length} / ${index.features.length} 个特性 · <a href="#/${esc(view.project)}/${esc(view.range)}">← 总览</a></span></div>
      <div class="filters">
        <input type="text" id="f-q" placeholder="搜索名称 / 摘要" value="${esc(filters.q)}">
        ${triton ? `<select id="f-impact">${opt(['high', 'medium', 'low', 'none'], filters.impact, '影响：全部')}</select>` : ''}
        <select id="f-kind">${opt(kinds, filters.kind, '类别：全部')}</select>
        <select id="f-area">${opt(areas, filters.area, '区域：全部')}</select>
        <select id="f-sort">${['impact:影响', 'commits:commit 数', 'date:时间', 'name:名称'].map((s) => { const [v, l] = s.split(':'); return `<option value="${v}" ${filters.sort === v ? 'selected' : ''}>排序：${l}</option>`; }).join('')}</select>
      </div>
      <div class="panel" style="padding:0 12px">
      <table class="grid"><tr><th>特性</th>${triton ? '<th>影响</th><th>工作量</th>' : ''}<th>类别</th><th>commits</th><th>区间</th><th>置信</th></tr>
      ${rows.map((f) => `<tr><td>${featLink(view, f, 'feat-name')}${f.provisional ? ' <span class="muted">(provisional)</span>' : ''}
          <div class="muted" style="font-size:12px;max-width:520px">${esc((f.summary || '').slice(0, 140))}</div></td>
          ${triton ? `<td>${impBadge(f.impact_level)}</td><td>${effBadge(f.effort)}</td>` : ''}
          <td>${kindBadge(f.kind)}</td><td class="num">${f.commit_count} <span class="muted">(${f.core_count} 核心)</span></td>
          <td class="muted" style="white-space:nowrap">${esc(f.first_seen)} ~ ${esc(f.last_seen)}</td><td class="num">${f.confidence}</td></tr>`).join('') || '<tr><td colspan="7" class="muted">没有匹配的特性</td></tr>'}
      </table></div>`);
    const bind = (id, key) => { const el = document.getElementById(id); if (el) { el.oninput = el.onchange = () => { filters[key] = el.value; renderList(view, index); }; } };
    bind('f-q', 'q'); bind('f-impact', 'impact'); bind('f-kind', 'kind'); bind('f-area', 'area'); bind('f-sort', 'sort');
    const q = document.getElementById('f-q'); if (q) { q.focus(); q.setSelectionRange(q.value.length, q.value.length); }
    setFooter(view);
  }
  function filterSort(feats) {
    const q = filters.q.trim().toLowerCase();
    const rows = feats.filter((f) => (!q || f.name.toLowerCase().includes(q) || (f.summary || '').toLowerCase().includes(q))
      && (!filters.impact || f.impact_level === filters.impact) && (!filters.kind || f.kind === filters.kind)
      && (!filters.area || (f.areas || []).includes(filters.area)));
    const cmp = {
      impact: (a, b) => ((IMPACT_ORDER[a.impact_level] ?? 9) - (IMPACT_ORDER[b.impact_level] ?? 9)) || (b.commit_count - a.commit_count),
      commits: (a, b) => b.commit_count - a.commit_count,
      date: (a, b) => String(a.first_seen).localeCompare(String(b.first_seen)),
      name: (a, b) => a.name.localeCompare(b.name),
    }[filters.sort] || (() => 0);
    return rows.sort(cmp);
  }

  // ---------------------------------------------------------------- feature detail
  async function renderFeature(view, id) {
    const f = await fetchJSON(`projects/${view.project}/features/ranges/${view.range}/${id}.json`);
    const triton = view.project === 'triton';
    const imp = f.impact, ad = f.adaptation;
    const core = f.commits.filter((c) => c.role === 'core').length;
    const ul = (items) => `<ul class="list">${(items || []).map((x) => `<li><code>${esc(x)}</code></li>`).join('') || '<li class="muted">无</li>'}</ul>`;
    setHTML(app, `
      <div class="crumb"><a href="#/${esc(view.project)}/${esc(view.range)}">总览</a> › <a href="#/${esc(view.project)}/${esc(view.range)}/features">特性列表</a> › ${esc(f.name)}</div>
      <div class="panel">
        <div class="title-row"><h1>${esc(f.name)}</h1>${kindBadge(f.kind)}${triton ? impBadge(imp?.level) + effBadge(ad?.effort) : ''}${f.provisional ? '<span class="badge">provisional</span>' : ''}<span class="badge">置信 ${esc(f.confidence)}</span></div>
        <div class="meta"><span>${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span><span>${f.commits.length} 个 commit（核心 ${core}）</span><span>区域：${(f.areas || []).map(esc).join(', ') || '-'}</span></div>
        <div class="path-list" style="margin-top:6px">${(f.paths || []).map((p) => `<code>${esc(p)}</code>`).join('')}</div>
        <h3>摘要</h3><p class="summary">${esc(f.summary || '（无）')}</p>
      </div>
      ${triton && imp ? `<div class="panel"><h2>昇腾影响 ${impBadge(imp.level)} <span class="muted" style="font-weight:400">patch 冲突风险：${esc(imp.patch_conflict_risk || '-')} · 判定置信 ${esc(imp.confidence ?? '-')}</span></h2>
        <p class="rationale">${esc(imp.rationale || '')}</p>
        <h3>涉及的昇腾组件</h3>${ul(imp.affected_components)}
        <h3>依赖的上游接口</h3>${ul(imp.upstream_interfaces)}
        ${imp.context_note ? `<h3>上下文</h3><p class="muted">${esc(imp.context_note)}</p>` : ''}</div>
      <div class="panel"><h2>适配方案 ${effBadge(ad?.effort)}</h2>
        ${(ad?.prerequisites || []).length ? `<h3>前置</h3><ul class="list">${ad.prerequisites.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}
        <h3>步骤</h3>${(ad?.steps || []).map((s, i) => `<div class="step"><div class="step-title">${i + 1}. ${esc(s.title)}</div><div class="muted">${esc(s.detail || '')}</div>
          <div class="files">${(s.files || []).map((x) => `<code>${esc(x)}</code>`).join('')}</div></div>`).join('') || '<p class="muted">无</p>'}
        ${(ad?.tests || []).length ? `<h3>测试</h3>${ul(ad.tests)}` : ''}
        ${(ad?.risks || []).length ? `<h3>风险</h3><ul class="list">${ad.risks.map((x) => `<li class="risk">${esc(x)}</li>`).join('')}</ul>` : ''}</div>` : ''}
      <div class="panel"><h2>相关 commit <span class="muted" style="font-weight:400">（点击看 Phase-1 分析）</span></h2>
        <table class="grid"><tr><th></th><th>日期</th><th>区域</th><th>标题</th><th>PR</th></tr>
        ${f.commits.map((c) => `<tr><td>${roleTag(c.role)}</td><td class="muted" style="white-space:nowrap">${esc(c.date)}</td><td class="muted">${esc(c.area || '-')}</td>
          <td><a href="#/${esc(view.project)}/${esc(view.range)}/commits/${esc(c.sha)}">${esc(c.title)}</a></td>
          <td>${c.pr ? `<a href="${ghPR(view.project, c.pr)}" target="_blank" rel="noopener">#${esc(c.pr)}</a>` : '-'}</td></tr>`).join('')}</table></div>`);
    setFooter(view);
  }

  // ---------------------------------------------------------------- commit detail
  async function renderCommit(view, sha) {
    const c = await fetchJSON(`projects/${view.project}/upstream/commits/${sha}.json`);
    const p1 = c.phase1 || {};
    const files = c.files || [];
    const featureLink = c.feature_id && !c.feature_id.startsWith('other-')
      ? `<a href="#/${esc(view.project)}/${esc(view.range)}/features/${esc(c.feature_id)}">${esc(c.feature_id)}</a>`
      : `<span class="badge">${esc(c.feature_id || '未分配')}</span>`;
    const pre = (title, body) => body ? `<details style="margin-top:6px"><summary>${esc(title)}</summary><pre class="muted" style="white-space:pre-wrap;font-size:12px">${esc(body)}</pre></details>` : '';
    setHTML(app, `
      <div class="crumb"><a href="#/${esc(view.project)}/${esc(view.range)}">总览</a> › <a href="#/${esc(view.project)}/${esc(view.range)}/features">特性列表</a> › commit ${esc(sha.slice(0, 12))}</div>
      <div class="panel">
        <h1 style="font-size:17px;margin:0 0 6px">${esc(c.title)}</h1>
        <div class="meta"><span><a href="${ghCommit(view.project, c.sha)}" target="_blank" rel="noopener">${esc(sha.slice(0, 12))} ↗</a></span><span>${esc(c.date)}</span>
          <span>区域：<code>${esc(c.area || '-')}</code></span>${c.type ? `<span>类型：<code>${esc(c.type)}</code></span>` : ''}
          <span>${c.pr ? `<a href="${ghPR(view.project, c.pr)}" target="_blank" rel="noopener">PR #${esc(c.pr)} ↗</a>` : '无 PR 号'}</span>
          <span>${files.length} 文件 <span class="add">+${esc(c.diff_stat?.additions ?? 0)}</span> <span class="del">-${esc(c.diff_stat?.deletions ?? 0)}</span></span>
          <span>所属：${featureLink}</span></div>
        ${pre('commit 正文', c.body_excerpt)}${pre('PR 描述', c.pr_meta?.body_excerpt)}
      </div>
      <div class="panel"><h2>Phase-1 分析</h2>
        ${p1.intent ? `<p class="summary" style="font-size:14px">${esc(p1.intent)}</p>` : `<p class="muted">（已跳过：${esc(p1.skip_reason || '无')}）</p>`}
        <div class="meta"><span>类别：${kindBadge(p1.category)}</span>${p1.ascend_relevance ? `<span>昇腾相关性：<b>${esc(p1.ascend_relevance)}</b></span>` : ''}</div>
        ${(p1.touched_modules || []).length ? `<h3>触及模块</h3><div class="path-list">${p1.touched_modules.map((m) => `<code>${esc(m)}</code>`).join('')}</div>` : ''}
        ${(p1.touched_interfaces || []).length ? `<h3>触及接口</h3><div class="path-list">${p1.touched_interfaces.map((m) => `<code>${esc(m)}</code>`).join('')}</div>` : ''}
      </div>
      <div class="panel"><h2>改动文件 <span class="muted" style="font-weight:400">（diff 见 GitHub 链接）</span></h2>
        <table class="grid files"><tr><th></th><th>路径</th><th>+</th><th>-</th></tr>
        ${files.map((f) => `<tr><td class="muted">${esc(f.status)}</td><td><code>${esc(f.path)}</code></td><td class="num add">${esc(f.additions)}</td><td class="num del">${esc(f.deletions)}</td></tr>`).join('')}</table></div>`);
    setFooter(view);
  }

  // ---------------------------------------------------------------- router
  async function render() {
    state = parseHash();
    const names = Object.keys(manifest.projects);
    if (!state.project || !manifest.projects[state.project]) {
      const p = names[0];
      return nav(p, manifest.projects[p].default_range);
    }
    const proj = manifest.projects[state.project];
    if (!state.range || !proj.ranges.some((r) => r.label === state.range)) {
      return nav(state.project, proj.default_range);
    }
    renderTopbar();
    try {
      const view = await fetchJSON(`views/${state.project}/${state.range}.json`);
      const index = await fetchJSON(`projects/${state.project}/features/ranges/${state.range}/index.json`);
      if (state.view === 'features' && state.id) return await renderFeature(view, state.id);
      if (state.view === 'commits' && state.id) return await renderCommit(view, state.id);
      if (state.view === 'features') return renderList(view, index);
      return renderOverview(view, index);
    } catch (e) {
      const missing = /^\d+ (.+)$/.test(e.message || '') ? e.message.replace(/^\d+ /, '') : '';
      setHTML(app, `<div class="error">加载失败：${esc(e.message)}${missing ? `<br><span class="muted">数据文件不存在或尚未生成：<code>data/${esc(missing)}</code>（区间视图缺失时对该区间运行 <code>publish</code>）</span>` : ''}</div>`);
      document.getElementById('footer-meta').textContent = '';
    }
  }

  (async function init() {
    try {
      manifest = await fetchJSON('views/manifest.json');
    } catch (e) {
      setHTML(app, `<div class="error">无法加载 <code>data/views/manifest.json</code>：${esc(e.message)}</div>`);
      return;
    }
    window.addEventListener('hashchange', render);
    await render();
  })();
})();
