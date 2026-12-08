/* Feature dashboard — hash-routed single page, static JSON only.
 * Routes:
 *   #/{project}/{range}                 the range: KPI, two views of one feature list
 *                                       (the triton features by size / Ascend adaptation by verdict),
 *                                       attempts the release reverted, and changes outside every feature
 *   #/{project}/{range}/ascend          the same page, Ascend view
 *   #/{project}/{range}/features/{id}   feature detail
 *   #/{project}/{range}/commits/{sha}   commit detail
 * Data: data/projects/{project}/features/_ranges.json,
 *       .../features/ranges/{range}/index.json, the feature and commit records.
 * All dynamic text is HTML-escaped and templates are parsed into an inert
 * document (DOMParser) and stripped of scripts / event handlers before being
 * adopted into the page, because commit titles are third-party content.
 */
(function () {
  'use strict';

  const REPOS = { triton: 'triton-lang/triton', 'triton-ascend': 'triton-lang/triton-ascend' };
  const PROJECT_NAMES = ['triton', 'triton-ascend'];
  const RANGE_FORMAT = 2;                       // index.json written by the card pipeline
  // A verdict is a category with one fixed colour (blue and orange are the first two slots of
  // the reference palette, validated for this light surface); "irrelevant" is the de-emphasis gray.
  const VERDICT_COLOR = { '需要适配': '#eb6834', '不需要': '#2a78d6', '与昇腾无关': '#898781' };
  const VERDICT_ORDER = ['需要适配', '不需要', '与昇腾无关'];
  const VERDICT_DEF = {
    '需要适配': '昇腾要改自己的后端、passes 或 patch 才能跟上上游变更',
    '不需要': '改动落在昇腾用得到的代码里，合入后无需改昇腾代码，至多做验证',
    '与昇腾无关': '改动落在昇腾用不到的代码里（NVIDIA / AMD 后端、昇腾不运行的 pass、Gluon、上游 sanitizer 等）',
  };
  // Fallback mirroring src/features/vocab.py; the range index carries the exact table the model chose from.
  const DEFAULT_VOCAB = {
    category: {
      new: { label: '新功能', definition: '新增的能力：新的算子、API、语言特性、后端能力' },
      perf: { label: '性能优化', definition: '让编译或运行更快、更省资源，不改变语义' },
      fix: { label: '缺陷修复', definition: '围绕同一个问题的一批正确性修复：误编译、崩溃、结果错误' },
      refactor: { label: '重构', definition: '结构调整、重命名、代码整理，行为不变' },
      api: { label: '接口变更', definition: '用户可见的 API 或语义发生了变化（含破坏性变更），不是新增能力' },
      tooling: { label: '工具与调试', definition: 'Proton、profiler、调试与诊断工具、AOT 工具' },
      build: { label: '构建与依赖', definition: '工具链升级、构建系统、依赖、CI' },
    },
    reason: {
      op: { label: 'op 变更', definition: '上游新增、修改或删除了 op、类型、属性、trait（IR 定义），昇腾要实现或补处理' },
      interface: { label: '接口变更', definition: '昇腾代码有真实调用点的上游接口（函数、类、Python 模块）变了' },
      behavior: { label: '行为变化', definition: '昇腾共用的代码（前端语义、运行时、昇腾运行的公共 pass 和分析）行为变了，需要验证或同步' },
      patch: { label: 'patch 冲突', definition: '只是昇腾 patch 改过的上游文件变了，要 rebase patch，不改逻辑' },
      deps: { label: '依赖升级', definition: 'LLVM / MLIR / 工具链版本变化，昇腾的 C++ 要适配' },
    },
    category_order: ['new', 'perf', 'fix', 'refactor', 'api', 'tooling', 'build'],
    reason_order: ['op', 'interface', 'behavior', 'patch', 'deps'],
  };
  const LEVEL_LABEL = { high: '高', medium: '中', low: '低' };
  const RANK = { high: 0, medium: 1, low: 2 };   // the Ascend view lists the highest impact first
  const EFFORT_LABEL = { S: 'S · 一人日以内', M: 'M · 数人到两周', L: 'L · 更多' };
  const NO_CARD = '非产品代码';
  const LAYER_LABEL = { language: '前端语言', ir: 'IR 定义', passes: '编译 pass', nvidia: 'NVIDIA 后端', amd: 'AMD 后端', gluon: 'Gluon',
    instrument: '插桩与 sanitizer', runtime: '运行时与驱动', kernels: '算子库与基准', proton: 'Proton', build: '构建与 CI', other: '其他' };
  const app = document.getElementById('app');
  const cache = new Map();
  let BASE = null;
  let filters = { q: '', cat: '', layer: '' };      // per range: reset when the project or range changes
  let filterKey = '';

  // ---------------------------------------------------------------- helpers
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const ghCommit = (p, sha) => `https://github.com/${REPOS[p] || REPOS.triton}/commit/${sha}`;
  const ghPR = (p, n) => (n ? `https://github.com/${REPOS[p] || REPOS.triton}/pull/${n}` : null);
  const prLink = (p, n) => (n ? `<a href="${ghPR(p, n)}" target="_blank" rel="noopener">#${esc(n)}</a>` : '<span class="muted">无 PR 号</span>');
  const count = (list, key) => list.reduce((m, x) => { m[x[key]] = (m[x[key]] || 0) + 1; return m; }, {});
  const maxOf = (list, f) => list.reduce((m, x) => Math.max(m, f(x)), 0);
  const vocabOf = (index) => (index && index.vocab && index.vocab.category && index.vocab.reason ? index.vocab : DEFAULT_VOCAB);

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
    const res = await fetch(BASE + path, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`${res.status} ${path}`);
    const data = await res.json();
    cache.set(path, data);
    return data;
  }

  /** Where the data directory is, relative to the page.  The dev server serves the repository
   *  (site/ next to data/); GitHub Pages serves site/* next to data/ (…/triton-report/features.html). */
  const dataBase = () => {
    const dir = location.pathname.replace(/[^/]*$/, '');
    return dir.endsWith('/site/') ? dir + '../data/' : dir + 'data/';
  };
  const MANIFEST_OF = (p) => `projects/${p}/features/_ranges.json`;
  const INDEX_OF = (p, r) => `projects/${p}/features/ranges/${r}/index.json`;

  function parseHash() {
    const [project, range, page, id] = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
    if (page === 'features' && id) return { project, range, page: 'feature', id };
    if (page === 'commits' && id) return { project, range, page: 'commit', id };
    return { project, range, page: 'range', view: page === 'ascend' ? 'ascend' : 'investment' };
  }
  const href = (p, r, tail) => `#/${esc(p)}/${esc(r)}${tail ? '/' + esc(tail) : ''}`;
  function nav(p, r, tail) { location.hash = `#/${p}/${r || ''}${tail ? '/' + tail : ''}`; }

  /** A verdict as a swatch next to plain text: the text never wears the series colour. */
  const verdictTag = (v) => `<span class="vt"><span class="swatch" style="background:${VERDICT_COLOR[v] || '#b8c0cc'}"></span>${esc(v || '未分析')}</span>`;
  const solidVerdict = (v) => `<span class="vchip" style="background:${VERDICT_COLOR[v] || '#b8c0cc'}">${esc(v || '未分析')}</span>`;
  const levelTag = (l) => (l ? `<span class="tag ${esc(l)}">影响 ${esc(LEVEL_LABEL[l] || l)}</span>` : '');
  const effortTag = (e) => (e ? `<span class="tag">工作量 ${esc(EFFORT_LABEL[e] || e)}</span>` : '');
  const breakingTag = () => '<span class="tag breaking">破坏性变更</span>';
  const effortShort = (e) => (e ? `<span class="tag">工作量 ${esc(e)}</span>` : '');
  const featureLink = (p, r, f) => `<a class="feat-name" href="${href(p, r, 'features/' + f.id)}">${esc(f.name)}</a>`;
  /** "是", or a "是" with a remark, passes; anything else is shown as a hint and never acted on. */
  const oneThing = (s) => !s || String(s).startsWith('是');

  /** Category pill placed in front of a feature; hovering shows the definition the model chose from. */
  function categoryTag(code, vocab) {
    const info = code && vocab.category[code];
    if (!info) return '';
    return `<span class="tag cat tip" data-tip="${esc(info.label + '：' + info.definition)}" tabindex="0">${esc(info.label)}</span>`;
  }

  /** Ascend adaptation pill shown beside a triton feature: names the adaptation reason when needed. */
  function ascendTag(verdict, reasonCode, vocab) {
    if (!verdict) return '';
    const swatch = `<span class="swatch" style="background:${VERDICT_COLOR[verdict] || '#b8c0cc'}"></span>`;
    if (verdict === '需要适配') {
      const info = reasonCode && vocab.reason[reasonCode];
      const text = info ? `昇腾适配：${info.label}` : '昇腾适配';
      const tip = info ? `昇腾适配（${info.label}）：${info.definition}` : VERDICT_DEF['需要适配'];
      return `<span class="tag adapt tip" data-tip="${esc(tip)}" tabindex="0">${swatch}${esc(text)}</span>`;
    }
    if (verdict === '不需要') {
      return `<span class="tag verdict-low tip" data-tip="${esc(VERDICT_DEF['不需要'])}" tabindex="0">${swatch}昇腾：不需要</span>`;
    }
    return `<span class="tag verdict-none tip" data-tip="${esc(VERDICT_DEF['与昇腾无关'])}" tabindex="0">${swatch}与昇腾无关</span>`;
  }

  /** Reason pill for places where the solid verdict chip is already shown (detail / flagged PR). */
  function reasonTag(code, vocab) {
    const info = code && vocab.reason[code];
    if (!info) return '';
    return `<span class="tag adapt tip" data-tip="${esc(info.label + '：' + info.definition)}" tabindex="0">昇腾适配：${esc(info.label)}</span>`;
  }

  // ---------------------------------------------------------------- top bar
  function renderTopbar(st, ranges) {
    const project = st.project;
    setHTML(document.getElementById('project-tabs'), PROJECT_NAMES.map((name) =>
      `<button data-project="${esc(name)}" class="${name === project ? 'active' : ''}">${esc(name)}</button>`).join(''));
    document.querySelectorAll('#project-tabs button').forEach((b) => {
      b.onclick = async () => { const rs = await loadRanges(b.dataset.project); nav(b.dataset.project, rs.length ? rs[0].label : ''); };
    });
    const sel = document.getElementById('range-select');
    setHTML(sel, ranges.map((r) =>
      `<option value="${esc(r.label)}" ${r.label === st.range ? 'selected' : ''}>${esc(r.label)} · ${r.features} 个特性${r.format !== RANGE_FORMAT ? ' · 旧数据' : ''}</option>`).join(''));
    sel.onchange = () => nav(project, sel.value);
  }
  function setBadge(open, frozen) {
    const b = document.getElementById('range-badge');
    b.textContent = open ? '进行中 · 每日更新' : frozen ? '已封板' : '闭区间 · 未封板';
    b.className = 'badge' + (open ? ' open' : frozen ? ' frozen' : '');
  }
  async function loadRanges(project) {
    const m = await fetchJSON(MANIFEST_OF(project));
    return m.ranges || [];
  }
  function setFooter(text) { document.getElementById('footer-meta').textContent = text; }
  /** Whether the range is closed for good; the detail pages do not load the index, the manifest is cached. */
  async function rangeFrozen(st) {
    const r = (await loadRanges(st.project)).find((x) => x.label === st.range);
    return !!(r && r.frozen);
  }

  // ---------------------------------------------------------------- the range
  function renderRange(index, st, refocusQ) {
    const project = index.project, range = index.range;
    const triton = project === 'triton';
    const vocab = vocabOf(index);
    const feats = index.features || [];
    const reverted = index.reverted || [];
    const other = index.other_bucket || {};
    const stats = index.stats || {};
    const others = other.prs || [];
    const withCard = others.filter((p) => p.layer !== NO_CARD).length;          // unassigned, but product code
    const noCard = others.length - withCard;                                     // tests / docs / CI only
    const inFeatures = feats.reduce((n, f) => n + (f.commit_count || 0), 0);
    const inReverted = reverted.reduce((n, f) => n + (f.commit_count || 0), 0);
    const dates = feats.map((f) => f.first_seen).filter(Boolean).sort();
    const last = feats.map((f) => f.last_seen).filter(Boolean).sort();
    const verdicts = count(feats, 'verdict');
    const patchOnly = feats.filter((f) => f.verdict === '需要适配' && f.adapt_reason === 'patch').length;
    const maxN = Math.max(1, maxOf(feats, (f) => f.commit_count || 0));
    const layers = [...new Set(feats.flatMap((f) => f.layers || []))].sort();
    const catPresent = new Set(feats.map((f) => f.category).filter(Boolean));
    const catOrder = (vocab.category_order || Object.keys(vocab.category)).filter((c) => catPresent.has(c));
    const rows = filterRows(feats, vocab);
    const opt = (list, cur, all) => `<option value="">${all}</option>` + list.map((v) => `<option value="${esc(v)}" ${cur === v ? 'selected' : ''}>${esc(v)}</option>`).join('');
    const catOpt = `<option value="">类别：全部</option>` + catOrder.map((c) =>
      `<option value="${esc(c)}" ${filters.cat === c ? 'selected' : ''}>${esc(vocab.category[c].label)}</option>`).join('');
    setBadge(range.endsWith('HEAD'), index.frozen);

    setHTML(app, `
      <div class="page-head"><h1>${esc(project)} · ${esc(range)}</h1>
        <span class="muted">${dates.length ? `${esc(dates[0])} ~ ${esc(last[last.length - 1] || dates[0])}` : ''}
          ${triton && index.ascend ? ` · 昇腾基线：triton-ascend main${index.ascend.commit_date ? `（${esc(index.ascend.commit_date)} 的代码）` : ''} 对应上游 ${esc(index.ascend.baseline)}` : ''}</span></div>
      <div class="kpi-grid${triton ? ' with-verdict' : ''}">
        <div class="kpi"><div class="label">特性</div><div class="value">${feats.length}</div>
          <div class="sub">最大的特性 ${maxN} 个 PR${reverted.length ? ` · 另有 ${reverted.length} 个已回退` : ''}</div></div>
        <div class="kpi"><div class="label">改了产品代码的 PR</div><div class="value">${inFeatures + inReverted + withCard}</div>
          <div class="sub">归入特性 ${inFeatures}${inReverted ? ` · 已回退 ${inReverted}` : ''} · 不归属 ${withCard}</div></div>
        <div class="kpi"><div class="label">区间的 commit</div><div class="value">${stats.total_commits || 0}</div>
          <div class="sub">其中非产品代码 ${noCard}（测试 / 文档 / CI）</div></div>
        ${triton ? `<div class="kpi"><div class="label">昇腾结论</div>${segmented(VERDICT_ORDER.map((v) => [v, verdicts[v] || 0]))}
          <div class="chips" style="margin-top:8px">${VERDICT_ORDER.map((v) => `<span class="chip">${verdictTag(v)} <b>${verdicts[v] || 0}</b></span>`).join('')}</div>
          <div class="sub">需要适配的里有 ${patchOnly} 个仅 patch 冲突</div></div>` : ''}
      </div>
      <div class="filters">
        <input type="text" id="f-q" placeholder="搜索名称 / 做了什么 / 结论理由 / 标签" value="${esc(filters.q)}">
        ${catOrder.length ? `<select id="f-cat">${catOpt}</select>` : ''}
        <select id="f-layer">${opt(layers, filters.layer, '层：全部')}</select>
        ${triton ? `<span class="view-switch"><a href="${href(project, range)}" class="${st.view !== 'ascend' ? 'active' : ''}">triton 特性 · 按规模</a>
          <a href="${href(project, range, 'ascend')}" class="${st.view === 'ascend' ? 'active' : ''}">昇腾适配 · 按结论</a></span>` : ''}
        <span class="muted">${rows.length} / ${feats.length} 个特性</span>
      </div>
      ${st.view === 'ascend' && triton ? ascendView(rows, vocab, project, range) : featuresView(rows, maxN, triton, vocab, project, range)}
      ${revertedSection(reverted, vocab, project, range)}
      ${otherSection(other, vocab, project, range)}
      <div class="note">特性数据生成于 ${esc(index.generated_at || '?')}${index.analysis_updated_at ? `，逐特性分析于 ${esc(index.analysis_updated_at)}` : ''}。</div>`);
    const bind = (id, key, keepFocus) => {
      const el = document.getElementById(id);
      if (el) { el.oninput = el.onchange = () => { filters[key] = el.value; renderRange(index, st, keepFocus); }; }
    };
    bind('f-q', 'q', true); bind('f-cat', 'cat', false); bind('f-layer', 'layer', false);
    if (refocusQ) { const q = document.getElementById('f-q'); if (q) { q.focus(); q.setSelectionRange(q.value.length, q.value.length); } }
    setFooter(`${project} · ${range}`);
  }

  /** One whole split into its parts: 8px, no text -- the chips under it carry the figures. */
  function segmented(parts) {
    const shown = parts.filter(([, n]) => n > 0);
    const label = shown.map(([v, n]) => `${v} ${n}`).join('，');
    if (!shown.length) return '<div class="seg" role="img" aria-label="还没有结论"></div>';
    return `<div class="seg" role="img" aria-label="${esc(label)}">` +
      shown.map(([v, n]) => `<span class="seg-part" style="flex-grow:${n};flex-basis:0;background:${VERDICT_COLOR[v] || '#b8c0cc'}" title="${esc(v)}：${n}"></span>`).join('') +
      '</div>';
  }

  /** The triton features: every feature as a row, with its category and Ascend adaptation tags. */
  function featuresView(rows, maxN, triton, vocab, project, range) {
    const sorted = rows.slice().sort((a, b) => (b.commit_count - a.commit_count) || String(a.first_seen).localeCompare(String(b.first_seen)));
    return `<section class="panel">
      <h2>triton 特性 <span class="muted head-note">按规模：条形长度 = PR 数；鼠标悬浮标签看含义</span></h2>
      <ul class="feat-list">${sorted.map((f) => `
        <li class="feat-row">
          <div class="feat-main">
            <div class="feat-head">${categoryTag(f.category, vocab)}${featureLink(project, range, f)}${triton ? ascendTag(f.verdict, f.adapt_reason, vocab) : ''}</div>
            <div class="what muted" title="${esc(f.what || '')}">${esc(f.what || '（还没有分析）')}</div></div>
          <div class="size" title="${esc(f.name)}：${f.commit_count} 个 PR，${esc(f.first_seen)} ~ ${esc(f.last_seen)}">
            <div class="bar-track"><div class="bar-fill" style="width:${(100 * f.commit_count / maxN).toFixed(1)}%"></div></div><span class="num">${f.commit_count}</span></div>
          <div class="feat-side"><span class="chips">${(f.layers || []).slice(0, 3).map((l) => `<span class="tag">${esc(l)}</span>`).join('')}</span>
            <span class="muted">${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span></div>
        </li>`).join('') || '<li class="muted">没有匹配的特性</li>'}</ul></section>`;
  }

  /** Ascend adaptation: the same features grouped by verdict; "needs adaptation" by adaptation reason. */
  function ascendView(rows, vocab, project, range) {
    const need = rows.filter((f) => f.verdict === '需要适配');
    const reasonOrder = vocab.reason_order || Object.keys(vocab.reason);
    const byReason = reasonOrder.map((r) => [r, need.filter((f) => f.adapt_reason === r)]).filter(([, l]) => l.length);
    const unreasoned = need.filter((f) => !reasonOrder.includes(f.adapt_reason));
    const notNeeded = rows.filter((f) => f.verdict === '不需要');
    const irrelevant = rows.filter((f) => f.verdict === '与昇腾无关');
    const unanalysed = rows.filter((f) => !f.verdict);
    const order = (l) => l.slice().sort((a, b) => ((RANK[a.adapt_level] ?? 9) - (RANK[b.adapt_level] ?? 9)) || (b.commit_count - a.commit_count));
    const group = (title, list, note) => (list.length ? `<div class="vgroup"><h3>${title} <span class="muted">${list.length}</span>${note ? ` <span class="muted head-note">${esc(note)}</span>` : ''}</h3>
      <ul class="feat-list">${order(list).map(ascendRow(project, range, vocab)).join('')}</ul></div>` : '');
    return `<section class="panel">
      <h2>昇腾适配 <span class="muted head-note">按结论：三选一；需要适配的再按适配原因分组</span></h2>
      ${byReason.map(([r, l]) => {
        const info = vocab.reason[r] || { label: r, definition: '' };
        return group(`${verdictTag('需要适配')} · ${esc(info.label)}`, l, info.definition);
      }).join('')}
      ${unreasoned.length ? group(verdictTag('需要适配'), unreasoned) : ''}
      ${group(verdictTag('不需要'), notNeeded, VERDICT_DEF['不需要'])}
      ${irrelevant.length ? `<details class="vgroup"><summary>${verdictTag('与昇腾无关')} <span class="muted">${irrelevant.length}</span></summary>
        <ul class="feat-list compact">${irrelevant.map((f) => `<li>${categoryTag(f.category, vocab)} ${featureLink(project, range, f)} <span class="muted">${f.commit_count} 个 PR</span></li>`).join('')}</ul></details>` : ''}
      ${unanalysed.length ? `<div class="notice">${unanalysed.length} 个特性还没有结论。</div>` : ''}
    </section>`;
  }

  /** One feature of the Ascend view; its group heading already names the verdict and adaptation reason. */
  const ascendRow = (project, range, vocab) => (f) => `<li class="feat-row nosize">
      <div class="feat-main">
        <div class="feat-head">${categoryTag(f.category, vocab)}${featureLink(project, range, f)}${oneThing(f.one_thing) ? '' : `<span class="tag warn tip" data-tip="${esc(f.one_thing)}" tabindex="0">可能不是一件事</span>`}</div>
        <div class="what" title="${esc(f.verdict_reason || '')}">${esc(f.verdict_reason || '（没有理由）')}</div></div>
      <div class="feat-side"><span class="chips">${levelTag(f.adapt_level)}${effortShort(f.effort)}</span>
        <span class="muted">${f.commit_count} 个 PR · ${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span></div>
    </li>`;

  /** Attempts whose changes were all reverted before the range ended: listed apart from the kept features. */
  function revertedSection(reverted, vocab, project, range) {
    if (!reverted.length) return '';
    return `<section class="panel reverted-panel">
      <h2>被上游回退的尝试 <span class="muted head-note">${reverted.length} 个 · 改动在区间结束前已被上游全部回退，最终版本里不存在，不计入主体特性、无需昇腾适配</span></h2>
      <ul class="feat-list">${reverted.map((f) => `
        <li class="feat-row nosize">
          <div class="feat-main">
            <div class="feat-head">${categoryTag(f.category, vocab)}${featureLink(project, range, f)}<span class="tag reverted">已回退</span></div>
            <div class="what muted" title="${esc(f.what || '')}">${esc(f.what || '')}</div>
            ${f.revert_note ? `<div class="revert-note">回退记录：${esc(f.revert_note)}</div>` : ''}</div>
          <div class="feat-side"><span class="chips">${(f.layers || []).slice(0, 3).map((l) => `<span class="tag">${esc(l)}</span>`).join('')}</span>
            <span class="muted">${f.commit_count} 个 PR · ${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span></div>
        </li>`).join('')}</ul></section>`;
  }

  function filterRows(feats, vocab) {
    const q = filters.q.trim().toLowerCase();
    return feats.filter((f) => {
      if (filters.cat && f.category !== filters.cat) return false;
      if (filters.layer && !(f.layers || []).includes(filters.layer)) return false;
      if (!q) return true;
      const catLabel = (f.category && vocab.category[f.category] && vocab.category[f.category].label) || '';
      const reasonLabel = (f.adapt_reason && vocab.reason[f.adapt_reason] && vocab.reason[f.adapt_reason].label) || '';
      return `${f.name} ${f.what || ''} ${f.verdict_reason || ''} ${catLabel} ${reasonLabel} ${f.verdict || ''}`.toLowerCase().includes(q);
    });
  }

  /** The commits of the range that belong to no feature, by layer; the breaking ones first. */
  function otherSection(other, vocab, project, range) {
    const others = other.prs || [];
    if (!others.length) return '';
    const byLayer = {};
    others.forEach((p) => { (byLayer[p.layer || '其他'] = byLayer[p.layer || '其他'] || []).push(p); });
    const layers = Object.entries(byLayer).sort((a, b) => b[1].length - a[1].length);
    const product = layers.filter(([l]) => l !== NO_CARD);
    const flagged = others.filter((p) => p.breaking);
    const item = (p, withVerdict) => `<li><span class="muted date">${esc(p.date)}</span> ${prLink(project, p.pr)}
      <a href="${href(project, range, 'commits/' + p.sha)}">${esc(p.title)}</a>${p.breaking ? ' ' + breakingTag() : ''}
      ${withVerdict && p.verdict ? ` ${ascendTag(p.verdict, p.reason, vocab)} <span class="muted reason" title="${esc(p.verdict_reason || '')}">${esc(p.verdict_reason || '')}</span>` : ''}</li>`;
    return `<section class="panel"><h2>不属于任何特性的改动 <span class="muted head-note">${other.count} 个</span></h2>
      ${flagged.length ? `<div class="vgroup"><h3>带破坏性变更、且不在任何特性里 <span class="muted">${flagged.length}</span> <span class="muted head-note">也各有昇腾结论</span></h3>
        <ul class="other-list wide">${flagged.map((p) => item(p, true)).join('')}</ul></div>` : ''}
      ${product.length ? `<div class="chips" style="margin-bottom:6px">${product.map(([l, list]) => `<span class="chip">${esc(l)} <b>${list.length}</b></span>`).join('')}</div>` : ''}
      <details><summary>看列表 <span class="muted">按层</span></summary>
        ${product.map(([layer, list]) => `<h3>${esc(layer)} <span class="muted">${list.length}</span></h3><ul class="other-list">${list.map((p) => item(p, false)).join('')}</ul>`).join('')}
      </details>
      ${byLayer[NO_CARD] ? `<details><summary>${NO_CARD} <span class="muted">${byLayer[NO_CARD].length} 个：测试 / 文档 / CI，不做卡片</span></summary>
        <ul class="other-list">${byLayer[NO_CARD].map((p) => item(p, false)).join('')}</ul></details>` : ''}
    </section>`;
  }

  function renderOldRange(index, st) {
    const b = document.getElementById('range-badge');
    b.textContent = '旧数据'; b.className = 'badge';
    setHTML(app, `<div class="notice">这个区间的特性数据是旧的聚类流水线生成的（那套代码 2026-12-08 已移除），看板不再展示。
      等新流水线（卡片 → 特性清单 → 归类 → 复核 → 落盘）跑到这个区间后，这里会换成新数据。</div>`);
    setFooter(`${st.project} · ${st.range} · 旧数据`);
  }

  // ---------------------------------------------------------------- feature detail
  async function renderFeature(st) {
    const [f, index] = await Promise.all([
      fetchJSON(`projects/${st.project}/features/ranges/${st.range}/${st.id}.json`),
      fetchJSON(INDEX_OF(st.project, st.range)).catch(() => null),
    ]);
    const vocab = vocabOf(index);
    const triton = f.project === 'triton';
    const imp = f.impact, ad = f.adaptation;
    const ul = (items) => `<ul class="list">${(items || []).map((x) => `<li><code>${esc(x)}</code></li>`).join('') || '<li class="muted">无</li>'}</ul>`;
    const frozen = await rangeFrozen(st);
    setBadge(st.range.endsWith('HEAD'), frozen);
    const breaking = f.commits.filter((c) => c.breaking).length;
    const hits = (imp && imp.patch_hits) || [];
    const reasonInfo = imp && imp.reason && vocab.reason[imp.reason];
    const impactBlock = !triton || f.reverted || !f.verdict ? '' : `
      <div class="panel"><h2>对昇腾意味着什么</h2>
        <p class="summary">${solidVerdict(f.verdict)} ${reasonInfo ? reasonTag(imp.reason, vocab) + ' ' : ''}${esc(f.verdict_reason || '')}</p>
        ${imp && imp.rationale ? `<h3>依据</h3><p>${esc(imp.rationale)}</p>` : ''}
        ${hits.length ? `<h3>改动了被 Ascend patch 修改的上游文件</h3><ul class="list">${hits.map((h) => `<li><code>${esc(h.path)}</code> ← ${h.patches.map(esc).join('、')}</li>`).join('')}</ul>` : ''}
        ${imp && (imp.affected_components || []).length ? `<h3>涉及的昇腾组件</h3>${ul(imp.affected_components)}` : ''}
        ${imp && (imp.upstream_interfaces || []).length ? `<h3>被改变且昇腾有调用点的上游接口</h3>${ul(imp.upstream_interfaces)}` : ''}
        ${imp ? `<div class="meta" style="margin-top:10px"><span>patch 冲突风险：${esc(imp.patch_conflict_risk || '-')}</span></div>` : ''}
        ${imp && imp.context_note ? `<p class="muted" style="margin-top:6px">${esc(imp.context_note)}</p>` : ''}
      </div>`;
    const planBlock = f.reverted || !ad ? '' : `
      <div class="panel"><h2>适配方案 ${effortTag(ad.effort)}</h2>
        <details ${imp && imp.reason === 'patch' ? '' : 'open'}><summary>${(ad.steps || []).length} 步、${(ad.tests || []).length} 项测试、${(ad.risks || []).length} 条风险</summary>
        ${(ad.steps || []).map((s, i) => `<div class="step"><div class="step-title">${i + 1}. ${esc(s.title)}</div><div class="muted">${esc(s.detail || '')}</div>
          <div class="files">${(s.files || []).map((x) => `<code>${esc(x)}</code>`).join('')}</div></div>`).join('') || '<p class="muted">无</p>'}
        ${(ad.tests || []).length ? `<h3>测试</h3>${ul(ad.tests)}` : ''}
        ${(ad.risks || []).length ? `<h3>风险</h3><ul class="list">${ad.risks.map((x) => `<li class="risk">${esc(x)}</li>`).join('')}</ul>` : ''}
        </details></div>`;
    const hint = oneThing(f.one_thing) ? '' : `<span class="tag warn tip" data-tip="${esc(f.one_thing)}" tabindex="0">可能不是一件事</span>`;
    setHTML(app, `
      <div class="crumb"><a href="${href(st.project, st.range)}">← ${esc(st.project)} · ${esc(st.range)}</a></div>
      <div class="panel">
        <div class="title-row">${categoryTag(f.category, vocab)}<h1>${esc(f.name)}</h1>
          ${f.reverted ? '<span class="tag reverted">已被上游回退</span>'
            : (triton ? `${solidVerdict(f.verdict)}${reasonInfo ? reasonTag(imp.reason, vocab) : ''}${levelTag(imp && imp.level)}${effortTag(ad && ad.effort)}` : '')}${hint}</div>
        <div class="meta"><span>${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span><span>${f.commits.length} 个 PR${breaking ? `，其中 ${breaking} 个带破坏性变更` : ''}</span>
          <span>层：${(f.layers || []).map(esc).join('、') || '-'}</span><span>标题标签：${(f.areas || []).map(esc).join('、') || '-'}</span></div>
        ${f.reverted ? `<div class="notice" style="margin-top:12px">这个特性的改动在区间结束前已被上游全部回退，最终版本里不存在，不需要昇腾适配。${f.revert_note ? `回退记录：${esc(f.revert_note)}` : ''}</div>` : ''}
        <h3>做了什么</h3><p class="summary">${esc(f.what || '（还没有分析）')}</p>
        <h3>分了几步</h3>${(f.steps || []).length ? `<ol class="steps">${f.steps.map((s) => `<li>${esc(s)}</li>`).join('')}</ol>` : '<p class="muted">（还没有分析）</p>'}
        ${f.definition ? `<p class="muted" style="margin-top:12px">清单里的定义：${esc(f.definition)}</p>` : ''}
        <div class="path-list" style="margin-top:10px"><span class="muted">改动最多的目录：</span>${(f.paths || []).map((p) => `<code>${esc(p)}</code>`).join('') || '-'}</div>
      </div>${impactBlock}${planBlock}
      <div class="panel"><h2>成员 PR <span class="muted head-note">按时间；点标题看卡片</span></h2>
        <table class="grid"><tr><th>日期</th><th>标题</th><th>PR</th><th>归类投票</th></tr>
        ${f.commits.map((c) => `<tr><td class="muted" style="white-space:nowrap">${esc(c.date)}</td>
          <td><a href="${href(st.project, st.range, 'commits/' + c.sha)}">${esc(c.title)}</a>${c.breaking ? ' ' + breakingTag() : ''}</td>
          <td>${prLink(st.project, c.pr)}</td><td class="muted">${esc(c.votes || '-')}</td></tr>`).join('')}</table></div>`);
    setFooter(`${st.project} · ${st.range} · ${f.id}`);
  }

  // ---------------------------------------------------------------- commit detail
  async function renderCommit(st) {
    const c = await fetchJSON(`projects/${st.project}/upstream/commits/${st.id}.json`);
    const p1 = c.phase1 || {};
    const files = c.files || [];
    const card = c.card || {};
    const owner = (c.feature_id && c.feature_id !== 'other') ? c.feature_id : null;
    const pre = (title, body) => body ? `<details style="margin-top:6px"><summary>${esc(title)}</summary><pre class="muted" style="white-space:pre-wrap;font-size:12px">${esc(body)}</pre></details>` : '';
    setBadge(st.range.endsWith('HEAD'), await rangeFrozen(st));
    // A breaking PR that belongs to no feature carries its own Ascend verdict, kept in the range index.
    const index = (!owner && st.project === 'triton') ? await fetchJSON(INDEX_OF(st.project, st.range)).catch(() => null) : null;
    const vocab = vocabOf(index);
    const bucket = (index && index.other_bucket) || {};
    const flagged = (bucket.prs || []).find((p) => p.sha === c.sha && p.verdict);
    const verdictBlock = !flagged ? '' : `<div class="panel"><h2>对昇腾意味着什么 <span class="muted head-note">不在任何特性里的破坏性变更，单独判定</span></h2>
      <p class="summary">${solidVerdict(flagged.verdict)} ${flagged.reason ? reasonTag(flagged.reason, vocab) + ' ' : ''}${esc(flagged.verdict_reason || '')}</p></div>`;
    setHTML(app, `
      <div class="crumb"><a href="${href(st.project, st.range)}">← ${esc(st.project)} · ${esc(st.range)}</a>${owner ? ` › <a href="${href(st.project, st.range, 'features/' + owner)}">${esc(owner)}</a>` : ' › <span class="muted">不属于任何特性</span>'}</div>
      <div class="panel">
        <h1 style="font-size:17px;margin:0 0 6px">${esc(c.title)}</h1>
        <div class="meta"><span><a href="${ghCommit(st.project, c.sha)}" target="_blank" rel="noopener">${esc(c.sha.slice(0, 12))} ↗</a></span><span>${esc(c.date)}</span>
          <span>${c.pr ? `<a href="${ghPR(st.project, c.pr)}" target="_blank" rel="noopener">PR #${esc(c.pr)} ↗</a>` : '无 PR 号'}</span>
          <span>${files.length} 文件 <span class="add">+${esc(c.diff_stat?.additions ?? 0)}</span> <span class="del">-${esc(c.diff_stat?.deletions ?? 0)}</span></span>
          <span>${p1.changes_product_code === false ? '<span class="tag">非产品代码</span>' : '<span class="tag">改了产品代码</span>'}${p1.breaking ? ' ' + breakingTag() : ''}</span></div>
        ${pre('commit 正文', c.body_excerpt)}${pre('PR 描述', c.pr_meta?.body_excerpt)}
      </div>${verdictBlock}
      <div class="panel"><h2>卡片</h2>
        ${card.summary ? `<p class="summary" style="font-size:14px">${esc(card.summary)}</p>
          ${(card.changes || []).length ? `<ol class="steps compact">${card.changes.map((x) => `<li>${esc(x)}</li>`).join('')}</ol>` : ''}
          <div class="meta" style="margin-top:6px"><span>层：${(card.layers || []).map((l) => `<span class="tag">${esc(LAYER_LABEL[l] || l)}</span>`).join(' ') || '-'}</span></div>`
          : '<p class="muted">没有卡片（不改产品代码，或卡片还没写）</p>'}
      </div>
      <div class="panel"><h2>改动文件 <span class="muted head-note">diff 见 GitHub 链接</span></h2>
        <table class="grid files"><tr><th></th><th>路径</th><th>+</th><th>-</th></tr>
        ${files.map((f) => `<tr><td class="muted">${esc(f.status)}</td><td><code>${esc(f.path)}</code></td><td class="num add">${esc(f.additions)}</td><td class="num del">${esc(f.deletions)}</td></tr>`).join('')}</table></div>`);
    setFooter(`${st.project} · ${st.range} · ${c.sha.slice(0, 12)}`);
  }

  // ---------------------------------------------------------------- router
  async function render() {
    const st = parseHash();
    if (!st.project || !REPOS[st.project]) { st.project = 'triton'; }
    const key = `${st.project}/${st.range}`;
    if (key !== filterKey) { filters = { q: '', cat: '', layer: '' }; filterKey = key; }
    let ranges;
    try { ranges = await loadRanges(st.project); } catch (e) {
      setHTML(app, `<div class="error">无法加载 <code>data/${esc(MANIFEST_OF(st.project))}</code>：${esc(e.message)}</div>`);
      document.getElementById('footer-meta').textContent = '';
      return;
    }
    renderTopbar(st, ranges);
    if (!ranges.length) return setHTML(app, `<div class="notice">${esc(st.project)} 还没有落盘的区间。</div>`);
    if (!st.range || !ranges.some((r) => r.label === st.range)) return nav(st.project, ranges[0].label);
    try {
      if (st.page === 'feature') return await renderFeature(st);
      if (st.page === 'commit') return await renderCommit(st);
      const index = await fetchJSON(INDEX_OF(st.project, st.range));
      if (!Array.isArray((index.other_bucket || {}).prs)) return renderOldRange(index, st);
      return renderRange(index, st, false);
    } catch (e) {
      const missing = /^\d+ (.+)$/.test(e.message || '') ? e.message.replace(/^\d+ /, '') : '';
      setHTML(app, `<div class="error">加载失败：${esc(e.message)}${missing ? `<br><span class="muted">数据文件不存在或尚未生成：<code>data/${esc(missing)}</code></span>` : ''}</div>`);
      document.getElementById('footer-meta').textContent = '';
    }
  }

  (async function init() {
    BASE = dataBase();
    window.addEventListener('hashchange', render);
    await render();
  })();
})();
