/* Feature dashboard — hash-routed single page, static JSON only.
 * Routes:
 *   #/{project}/{range}[?tab=...&mode=...&adapt=...&cat=...&layer=...&q=...]
 *       the range: KPI, unified GitHub-style filter bar, "产品代码变更" (two sub-tabs:
 *       明确特性 / 小特性与单点变更, each switchable between list & Ascend-reason grouping),
 *       reverted attempts, and collapsed non-product commits
 *   #/{project}/{range}/ascend          alias for ?tab=features&mode=ascend
 *   #/{project}/{range}/features/{id}   feature detail
 *   #/{project}/{range}/commits/{sha}   commit detail
 * Data: data/projects/{project}/features/_ranges.json,
 *       .../features/ranges/{range}/index.json, feature & commit records.
 * All dynamic text is HTML-escaped and templates are parsed into an inert
 * document (DOMParser) and stripped of scripts / event handlers before being
 * adopted into the page, because commit titles are third-party content.
 */
(function () {
  'use strict';

  const REPOS = { triton: 'triton-lang/triton' };
  const PROJECT_NAMES = ['triton'];
  const RANGE_FORMAT = 2;                       // index.json written by the card pipeline
  // Verdict palette: orange (#eb6834) & blue (#2a78d6) validated for white surface; gray (#898781) de-emphasised.
  const VERDICT_COLOR = { '需要适配': '#eb6834', '不需要': '#2a78d6', '与昇腾无关': '#898781' };
  const VERDICT_ORDER = ['需要适配', '不需要', '与昇腾无关'];
  const VERDICT_DEF = {
    '需要适配': '昇腾要改自己的后端、passes 或 patch 才能跟上上游变更',
    '不需要': '改动落在昇腾用得到的代码里，合入后无需改昇腾代码，至多做验证',
    '与昇腾无关': '改动落在昇腾用不到的代码里（NVIDIA / AMD 后端、昇腾不运行的 pass、Gluon、上游 sanitizer 等）',
  };
  const SUBTAB_DEF = {
    features: '围绕同一能力、pass、子系统或重大变更聚成一条主线的改动（含明确的单 PR 能力、接口或依赖变更），每条含「做了什么 / 分了几步 / 适配方案」',
    other: '未聚入大型主线特性的独立产品代码 PR（单点修复、小功能增强、NFC 清理、独立破坏性校验等），逐条分析并支持全部字段筛选',
  };
  // Fallback mirroring src/features/vocab.py; each range index carries the exact table the model chose from.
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
      language: { label: 'language Op', definition: 'tl 的 op、dtype、语义或默认行为变了，昇腾要补实现、改自己 patch 里的语义处理，或同步默认值' },
      ttir: { label: 'TTIR 定义与 pass', definition: 'Triton IR 的 op、类型、属性定义，或 TTIR 上的 pass 与分析变了' },
      codegen: { label: 'Code generator', definition: 'AST 到 TTIR 的生成规则变了' },
      pipeline: { label: '编译流水线', definition: '编译流程、阶段调度、CompiledKernel 或后端基类变了' },
      autotune: { label: 'Autotune', definition: '自动调优的流程、配置、测时或回调变了' },
      jit: { label: 'JIT 与缓存', definition: 'JIT 的特化规则、启动路径、缓存键或钩子变了' },
      driver: { label: 'Driver / Launcher', definition: '设备管理、模块加载、启动器或内存分配变了' },
      tools: { label: '工具', definition: '昇腾接入的 Proton、解释器、AOT、triton-opt、插件等工具变了' },
      build: { label: '构建与依赖', definition: 'LLVM 版本、CMake、绑定框架或打包变了' },
      patch: { label: '纯 patch 变更', definition: '昇腾代码不用改，只是 Ascend patch 要在新版本上重新应用' },
    },
    kinds: { patch: '只重新应用 patch', code: '改昇腾代码', verify: '只验证' },
    category_order: ['new', 'perf', 'fix', 'refactor', 'api', 'tooling', 'build'],
    reason_order: ['language', 'ttir', 'codegen', 'pipeline', 'autotune', 'jit', 'driver', 'tools', 'build', 'patch'],
  };
  const LEVEL_LABEL = { high: '高', medium: '中', low: '低' };
  const RANK = { high: 0, medium: 1, low: 2 };
  const EFFORT_LABEL = { S: 'S · 一人日以内', M: 'M · 数人到两周', L: 'L · 更多' };
  const NO_CARD = '非产品代码';
  const LAYER_LABEL = { language: '前端语言', ir: 'IR 定义', passes: '编译 pass', nvidia: 'NVIDIA 后端', amd: 'AMD 后端', gluon: 'Gluon',
    instrument: '插桩与 sanitizer', runtime: '运行时与驱动', kernels: '算子库与基准', proton: 'Proton', build: '构建与 CI', other: '其他' };
  const app = document.getElementById('app');
  const cache = new Map();
  let BASE = null;
  let ui = { tab: 'features', mode: 'list', q: '', adapt: '', cat: '', layer: '' };
  let rangeKey = '';

  // ---------------------------------------------------------------- helpers
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const ghCommit = (p, sha) => `https://github.com/${REPOS[p] || REPOS.triton}/commit/${sha}`;
  const ghPR = (p, n) => (n ? `https://github.com/${REPOS[p] || REPOS.triton}/pull/${n}` : null);
  const prLink = (p, n) => (n ? `<a href="${ghPR(p, n)}" target="_blank" rel="noopener">#${esc(n)}</a>` : '<span class="muted">无 PR 号</span>');
  const countBy = (list, fn) => list.reduce((m, x) => { const k = fn(x); m[k] = (m[k] || 0) + 1; return m; }, {});
  const maxOf = (list, f) => list.reduce((m, x) => Math.max(m, f(x)), 0);
  const vocabOf = (index) => (index && index.vocab && index.vocab.category && index.vocab.reason ? index.vocab : DEFAULT_VOCAB);
  const isProductPR = (p) => (typeof p.product === 'boolean' ? p.product : p.layer !== NO_CARD);
  const layersOf = (item, isFeat) => (isFeat ? (item.layers || []) : (item.layers && item.layers.length ? item.layers : (item.layer && item.layer !== NO_CARD ? [item.layer] : [])));
  /** Why Ascend has to adapt: the upstream modules it has work in, several per item (the single code of an older index reads as one). */
  const reasonsOf = (item, isFeat) => {
    const r = isFeat ? item.adapt_reasons : item.reasons;
    return Array.isArray(r) ? r : (r ? [r] : []);
  };
  const isPatchOnly = (item, isFeat) => reasonsOf(item, isFeat).length === 1 && reasonsOf(item, isFeat)[0] === 'patch';
  const reasonLabels = (codes, vocab) => codes.map((c) => (vocab.reason[c] ? vocab.reason[c].label : c)).join('、');
  const kindsOf = (vocab) => vocab.kinds || DEFAULT_VOCAB.kinds;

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

  /** Where the data directory is, relative to the page. */
  const dataBase = () => {
    const dir = location.pathname.replace(/[^/]*$/, '');
    return dir.endsWith('/site/') ? dir + '../data/' : dir + 'data/';
  };
  const MANIFEST_OF = (p) => `projects/${p}/features/_ranges.json`;
  const INDEX_OF = (p, r) => `projects/${p}/features/ranges/${r}/index.json`;

  function parseHash() {
    const raw = location.hash.replace(/^#\/?/, '');
    const qPos = raw.indexOf('?');
    const pathPart = qPos >= 0 ? raw.slice(0, qPos) : raw;
    const params = new URLSearchParams(qPos >= 0 ? raw.slice(qPos + 1) : '');
    const [project, range, page, id] = pathPart.split('/').filter(Boolean);
    if (page === 'features' && id) return { project, range, page: 'feature', id };
    if (page === 'commits' && id) return { project, range, page: 'commit', id };
    return {
      project, range, page: 'range',
      tab: params.get('tab') === 'other' ? 'other' : 'features',
      mode: (page === 'ascend' || params.get('mode') === 'ascend') ? 'ascend' : 'list',
      adapt: params.get('adapt') || '',
      cat: params.get('cat') || '',
      layer: params.get('layer') || '',
      q: params.get('q') || '',
      hasQuery: qPos >= 0 || page === 'ascend',
    };
  }
  const href = (p, r, tail) => `#/${esc(p)}/${esc(r)}${tail ? '/' + esc(tail) : ''}`;
  function nav(p, r, tail) { location.hash = `#/${p}/${r || ''}${tail ? '/' + tail : ''}`; }
  function syncRangeUrl(project, range) {
    const params = new URLSearchParams();
    if (ui.tab !== 'features') params.set('tab', ui.tab);
    if (ui.mode !== 'list') params.set('mode', ui.mode);
    if (ui.adapt) params.set('adapt', ui.adapt);
    if (ui.cat) params.set('cat', ui.cat);
    if (ui.layer) params.set('layer', ui.layer);
    if (ui.q.trim()) params.set('q', ui.q.trim());
    const qs = params.toString();
    const target = `#/${project}/${range}${qs ? '?' + qs : ''}`;
    if (location.hash !== target) history.replaceState(null, '', target);
  }

  /** Verdict & tag components: swatch carries colour, text stays in ink tokens. */
  const verdictTag = (v) => `<span class="vt"><span class="swatch" style="background:${VERDICT_COLOR[v] || '#b8c0cc'}"></span>${esc(v || '未分析')}</span>`;
  const solidVerdict = (v) => `<span class="vchip" style="background:${VERDICT_COLOR[v] || '#b8c0cc'}">${esc(v || '未分析')}</span>`;
  const levelTag = (l) => (l ? `<span class="tag ${esc(l)}">影响 ${esc(LEVEL_LABEL[l] || l)}</span>` : '');
  const effortTag = (e) => (e ? `<span class="tag">工作量 ${esc(EFFORT_LABEL[e] || e)}</span>` : '');
  const breakingTag = () => '<span class="tag breaking">破坏性变更</span>';
  const effortShort = (e) => (e ? `<span class="tag">工作量 ${esc(e)}</span>` : '');
  const featureLink = (p, r, f) => `<a class="feat-name" href="${href(p, r, 'features/' + f.id)}">${esc(f.name)}</a>`;
  const oneThing = (s) => !s || String(s).startsWith('是');

  function categoryTag(code, vocab) {
    const info = code && vocab.category[code];
    if (!info) return '';
    return `<span class="tag cat tip" data-tip="${esc(info.label + '：' + info.definition)}" tabindex="0">${esc(info.label)}</span>`;
  }

  function ascendTag(verdict, reasonCodes, vocab) {
    if (!verdict) return '<span class="tag">未分析</span>';
    const swatch = `<span class="swatch" style="background:${VERDICT_COLOR[verdict] || '#b8c0cc'}"></span>`;
    if (verdict === '需要适配') {
      const codes = reasonsOf({ adapt_reasons: reasonCodes }, true).filter((c) => vocab.reason[c]);
      const text = codes.length ? `昇腾适配：${reasonLabels(codes, vocab).split('、').join(' · ')}` : '昇腾适配';
      const tip = codes.length ? codes.map((c) => `${vocab.reason[c].label}：${vocab.reason[c].definition}`).join('；') : VERDICT_DEF['需要适配'];
      return `<span class="tag adapt tip" data-tip="${esc(tip)}" tabindex="0">${swatch}${esc(text)}</span>`;
    }
    if (verdict === '不需要') {
      return `<span class="tag verdict-low tip" data-tip="${esc(VERDICT_DEF['不需要'])}" tabindex="0">${swatch}昇腾：不需要</span>`;
    }
    return `<span class="tag verdict-none tip" data-tip="${esc(VERDICT_DEF['与昇腾无关'])}" tabindex="0">${swatch}与昇腾无关</span>`;
  }

  function reasonTag(code, vocab) {
    const info = code && vocab.reason[code];
    if (!info) return '';
    return `<span class="tag adapt tip" data-tip="${esc(info.label + '：' + info.definition)}" tabindex="0">昇腾适配：${esc(info.label)}</span>`;
  }

  /** One tag per module the adaptation is in. */
  const reasonTags = (codes, vocab) => reasonsOf({ adapt_reasons: codes }, true).map((c) => reasonTag(c, vocab)).join(' ');

  /** What one adaptation step does, and the module it follows when it changes code. */
  function stepKind(s, vocab) {
    if (!s || !s.kind) return '';
    const mod = s.module && vocab.reason[s.module] ? ` · ${vocab.reason[s.module].label}` : '';
    return `<span class="tag${s.kind === 'code' ? ' adapt' : ''}">${esc((kindsOf(vocab)[s.kind] || s.kind) + mod)}</span> `;
  }

  function adaptLabel(code, vocab) {
    if (!code) return '';
    if (code === 'need') return '需要适配（全部）';
    if (code === 'substantive') return '实质适配（非仅 patch）';
    if (code === 'none') return '不需要';
    if (code === 'irrelevant') return '与昇腾无关';
    return (vocab.reason[code] && `需要适配 · ${vocab.reason[code].label}`) || code;
  }

  // ---------------------------------------------------------------- filtering
  function matchAdapt(item, isFeat, adapt) {
    if (!adapt) return true;
    const v = item.verdict;
    const r = reasonsOf(item, isFeat);
    if (adapt === 'need') return v === '需要适配';
    if (adapt === 'substantive') return v === '需要适配' && !(r.length === 1 && r[0] === 'patch');
    if (adapt === 'none') return v === '不需要';
    if (adapt === 'irrelevant') return v === '与昇腾无关';
    return v === '需要适配' && r.includes(adapt);
  }

  function matchItem(item, isFeat, f, vocab) {
    if (!matchAdapt(item, isFeat, f.adapt)) return false;
    if (f.cat && item.category !== f.cat) return false;
    if (f.layer && !layersOf(item, isFeat).includes(f.layer)) return false;
    const q = (f.q || '').trim().toLowerCase();
    if (!q) return true;
    const catLabel = (item.category && vocab.category[item.category] && vocab.category[item.category].label) || '';
    const reasonLabel = reasonLabels(reasonsOf(item, isFeat), vocab);
    const hay = isFeat
      ? `${item.name} ${item.what || ''} ${item.verdict_reason || ''} ${catLabel} ${reasonLabel} ${item.verdict || ''} ${(item.layers || []).join(' ')}`
      : `#${item.pr || ''} ${item.title || ''} ${item.summary || ''} ${item.verdict_reason || ''} ${catLabel} ${reasonLabel} ${item.verdict || ''} ${layersOf(item, false).join(' ')}`;
    return hay.toLowerCase().includes(q);
  }

  // ---------------------------------------------------------------- top bar
  function renderTopbar(st, ranges) {
    const project = st.project;
    const tabs = document.getElementById('project-tabs');
    if (tabs) {
      if (PROJECT_NAMES.length > 1) {
        setHTML(tabs, PROJECT_NAMES.map((name) =>
          `<button data-project="${esc(name)}" class="${name === project ? 'active' : ''}">${esc(name)}</button>`).join(''));
        tabs.querySelectorAll('button').forEach((b) => {
          b.onclick = async () => { const rs = await loadRanges(b.dataset.project); nav(b.dataset.project, rs.length ? rs[0].label : ''); };
        });
      } else {
        tabs.replaceChildren();
      }
    }
    const sel = document.getElementById('range-select');
    setHTML(sel, ranges.map((r) =>
      `<option value="${esc(r.label)}" ${r.label === st.range ? 'selected' : ''}>${esc(r.label)} · ${r.features} 个特性${r.format !== RANGE_FORMAT ? ' · 旧数据' : ''}${r.stale_note ? `（${esc(r.stale_note)}）` : ''}</option>`).join(''));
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
  async function rangeFrozen(st) {
    const r = (await loadRanges(st.project)).find((x) => x.label === st.range);
    return !!(r && r.frozen);
  }

  // ---------------------------------------------------------------- the range page
  function renderRange(index, st, refocusQ) {
    const project = index.project, range = index.range;
    const triton = project === 'triton';
    const vocab = vocabOf(index);
    const feats = index.features || [];
    const reverted = index.reverted || [];
    const other = index.other_bucket || {};
    const stats = index.stats || {};
    const allOthers = other.prs || [];
    const otherProd = allOthers.filter(isProductPR);
    const otherNonProd = allOthers.filter((p) => !isProductPR(p));
    const inFeatures = feats.reduce((n, f) => n + (f.commit_count || 0), 0);
    const inReverted = reverted.reduce((n, f) => n + (f.commit_count || 0), 0);
    const maxN = Math.max(1, maxOf(feats, (f) => f.commit_count || 0));
    const dates = feats.map((f) => f.first_seen).filter(Boolean).sort();
    const last = feats.map((f) => f.last_seen).filter(Boolean).sort();
    const flaggedCount = otherProd.filter((p) => p.breaking).length;

    const featMatched = feats.filter((f) => matchItem(f, true, ui, vocab));
    const otherMatched = otherProd.filter((p) => matchItem(p, false, ui, vocab));
    const isFeatTab = ui.tab === 'features';
    const activePool = isFeatTab ? feats : otherProd;
    const activeMatched = isFeatTab ? featMatched : otherMatched;
    const hasFilter = !!(ui.q.trim() || ui.adapt || ui.cat || ui.layer);

    // KPI verdict card follows the active sub-tab and names the sibling sub-tab's need count in the subtitle
    const curVerdicts = countBy(activePool, (x) => x.verdict || '');
    const curPatch = activePool.filter((x) => isPatchOnly(x, isFeatTab)).length;
    const sibPool = isFeatTab ? otherProd : feats;
    const sibNeed = sibPool.filter((x) => x.verdict === '需要适配').length;
    const sibSub = sibPool.filter((x) => x.verdict === '需要适配' && !isPatchOnly(x, !isFeatTab)).length;

    // Faceted counts for dropdowns & quick bar on the active sub-tab
    const noAdapt = activePool.filter((x) => matchItem(x, isFeatTab, { ...ui, adapt: '' }, vocab));
    const noCat = activePool.filter((x) => matchItem(x, isFeatTab, { ...ui, cat: '' }, vocab));
    const noLayer = activePool.filter((x) => matchItem(x, isFeatTab, { ...ui, layer: '' }, vocab));

    const allLayers = [...new Set([...feats.flatMap((f) => f.layers || []), ...otherProd.flatMap((p) => layersOf(p, false))])].sort();
    const catOrder = vocab.category_order || Object.keys(vocab.category);
    const reasonOrder = vocab.reason_order || Object.keys(vocab.reason);

    setBadge(range.endsWith('HEAD'), index.frozen);
    syncRangeUrl(project, range);

    const exportHref = `${BASE}projects/${project}/features/ranges/${range}/export.xlsx`;
    setHTML(app, `
      <div class="page-head">
        <div class="page-head-main"><h1>${esc(project)} · ${esc(range)}</h1>
          <span class="muted">${dates.length ? `${esc(dates[0])} ~ ${esc(last[last.length - 1] || dates[0])}` : ''}
            ${(index.from_ranges || []).length ? ` · 由 ${index.from_ranges.map(esc).join(' + ')} 并集合并` : ''}
            ${triton && index.ascend ? ` · 昇腾基线：triton-ascend main${index.ascend.commit_date ? `（${esc(index.ascend.commit_date)} 的代码）` : ''} 对应上游 ${esc(index.ascend.baseline)}` : ''}</span></div>
        <a class="export-btn" href="${esc(exportHref)}" download="${esc(project)}-${esc(range)}.xlsx" title="导出当前版本区间的全量 Commit 明细与明确特性汇总（双 Sheet Excel）">
          <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M8 2.5v8M5 7.5l3 3 3-3M2.5 12.5v1h11v-1" stroke-linecap="round" stroke-linejoin="round"/></svg>
          导出 Excel (.xlsx)
        </a>
      </div>
      ${index.stale_note ? `<div class="notice">${esc(index.stale_note)}</div>` : ''}
      <div class="kpi-grid${triton ? ' with-verdict' : ''}">
        <div class="kpi"><div class="label">明确特性</div><div class="value">${feats.length}</div>
          <div class="sub">最大 ${maxN} 个 PR（共 ${inFeatures} 个 PR）${reverted.length ? ` · 另有 ${reverted.length} 个已回退` : ''}</div></div>
        <div class="kpi"><div class="label">小特性与单点变更</div><div class="value">${otherProd.length}</div>
          <div class="sub">未归入主线的产品 PR${flaggedCount ? ` · 含 ${flaggedCount} 个破坏性` : ''}</div></div>
        <div class="kpi"><div class="label">区间的 commit</div><div class="value">${stats.total_commits || (inFeatures + inReverted + allOthers.length)}</div>
          <div class="sub">产品代码 ${inFeatures + inReverted + otherProd.length} · 非产品代码 ${otherNonProd.length}</div></div>
        ${triton ? `<div class="kpi"><div class="label">昇腾结论 · ${isFeatTab ? '明确特性' : '小特性与单点变更'}</div>
          ${segmented(VERDICT_ORDER.map((v) => [v, curVerdicts[v] || 0]))}
          <div class="chips" style="margin-top:8px">${VERDICT_ORDER.map((v) => `<span class="chip">${verdictTag(v)} <b>${curVerdicts[v] || 0}</b></span>`).join('')}</div>
          <div class="sub">其中 ${curPatch} 个仅纯 patch 变更 · 另「${isFeatTab ? '小特性与单点变更' : '明确特性'}」有 ${sibNeed} 个需适配（${sibSub} 个非仅 patch）</div></div>` : ''}
      </div>

      ${filterBar(triton, vocab, isFeatTab, noAdapt, noCat, noLayer, catOrder, reasonOrder, allLayers)}

      <section class="panel">
        <div class="panel-head-bar">
          <div class="panel-head-left">
            <h2>产品代码变更</h2>
            <div class="subtabs" role="tablist">
              <button type="button" class="subtab tip${isFeatTab ? ' active' : ''}" data-subtab="features" data-tip="${esc(SUBTAB_DEF.features)}" role="tab" aria-selected="${isFeatTab}">
                明确特性 <span class="tab-num">${hasFilter ? `${featMatched.length}/${feats.length}` : feats.length}</span><span class="help-q">?</span>
              </button>
              <button type="button" class="subtab tip${!isFeatTab ? ' active' : ''}" data-subtab="other" data-tip="${esc(SUBTAB_DEF.other)}" role="tab" aria-selected="${!isFeatTab}">
                小特性与单点变更 <span class="tab-num">${hasFilter ? `${otherMatched.length}/${otherProd.length}` : otherProd.length}</span><span class="help-q">?</span>
              </button>
            </div>
          </div>
          ${triton ? `<div class="mode-switch" role="group" aria-label="展示方式">
            <button type="button" data-mode="list" class="${ui.mode !== 'ascend' ? 'active' : ''}">${isFeatTab ? '按规模列表' : '按列表'}</button>
            <button type="button" data-mode="ascend" class="${ui.mode === 'ascend' ? 'active' : ''}">按昇腾原因分组</button>
          </div>` : ''}
        </div>
        ${renderProductBody(isFeatTab, activeMatched, maxN, triton, vocab, project, range)}
      </section>

      ${revertedSection(reverted, vocab, project, range)}
      ${nonProductSection(otherNonProd, project, range)}
      <div class="note">特性数据生成于 ${esc(index.generated_at || '?')}${index.analysis_updated_at ? `，逐特性与单点分析于 ${esc(index.analysis_updated_at)}` : ''}。</div>`);

    bindRangeEvents(index, st, refocusQ);
    setFooter(`${project} · ${range}`);
  }

  /** GitHub PR style filter bar (Option B): plain keyword box + custom counted dropdowns + quick pills + active removable chips. */
  function filterBar(triton, vocab, isFeatTab, noAdapt, noCat, noLayer, catOrder, reasonOrder, allLayers) {
    const adaptCount = (code) => noAdapt.filter((x) => matchAdapt(x, isFeatTab, code)).length;
    const catCount = (code) => noCat.filter((x) => x.category === code).length;
    const layerCount = (name) => noLayer.filter((x) => layersOf(x, isFeatTab).includes(name)).length;

    const ddItem = (kind, val, title, desc, num, selected, swatchColor) => `
      <button type="button" class="dd-item${selected ? ' selected' : ''}" data-pick="${esc(kind)}" data-val="${esc(val)}">
        <span class="dd-item-main">
          <span class="dd-item-title"><span class="dd-check">${selected ? '✓' : ''}</span>${swatchColor ? `<span class="swatch" style="background:${swatchColor}"></span>` : ''}${esc(title)}</span>
          ${desc ? `<span class="dd-desc">${esc(desc)}</span>` : ''}
        </span>
        <span class="dd-count">${num}</span>
      </button>`;

    const adaptMenu = !triton ? '' : `
      <div class="dd" data-dd="adapt">
        <button type="button" class="dd-btn${ui.adapt ? ' active' : ''}" data-dd-toggle="adapt">
          ${ui.adapt ? `昇腾适配：${esc(adaptLabel(ui.adapt, vocab))}` : '昇腾适配'} <span class="dd-caret">▾</span>
        </button>
        <div class="dd-menu">
          ${ddItem('adapt', '', '全部结论', '', noAdapt.length, !ui.adapt)}
          <div class="dd-head">需要适配</div>
          ${ddItem('adapt', 'need', '需要适配（全部）', '', adaptCount('need'), ui.adapt === 'need', VERDICT_COLOR['需要适配'])}
          ${ddItem('adapt', 'substantive', '实质适配（非仅 patch）', '排除纯 patch 变更，只看要改昇腾代码的模块', adaptCount('substantive'), ui.adapt === 'substantive', VERDICT_COLOR['需要适配'])}
          ${reasonOrder.map((code) => {
            const info = vocab.reason[code];
            return ddItem('adapt', code, info.label, info.definition, adaptCount(code), ui.adapt === code);
          }).join('')}
          <div class="dd-head">其他结论</div>
          ${ddItem('adapt', 'none', '不需要', VERDICT_DEF['不需要'], adaptCount('none'), ui.adapt === 'none', VERDICT_COLOR['不需要'])}
          ${ddItem('adapt', 'irrelevant', '与昇腾无关', VERDICT_DEF['与昇腾无关'], adaptCount('irrelevant'), ui.adapt === 'irrelevant', VERDICT_COLOR['与昇腾无关'])}
        </div>
      </div>`;

    const catLabelCur = ui.cat && vocab.category[ui.cat] ? vocab.category[ui.cat].label : '';
    const catMenu = `
      <div class="dd" data-dd="cat">
        <button type="button" class="dd-btn${ui.cat ? ' active' : ''}" data-dd-toggle="cat">
          ${catLabelCur ? `类别：${esc(catLabelCur)}` : '类别'} <span class="dd-caret">▾</span>
        </button>
        <div class="dd-menu">
          ${ddItem('cat', '', '全部类别', '', noCat.length, !ui.cat)}
          ${catOrder.map((code) => {
            const info = vocab.category[code];
            return ddItem('cat', code, info.label, info.definition, catCount(code), ui.cat === code);
          }).join('')}
        </div>
      </div>`;

    const layerMenu = `
      <div class="dd" data-dd="layer">
        <button type="button" class="dd-btn${ui.layer ? ' active' : ''}" data-dd-toggle="layer">
          ${ui.layer ? `层：${esc(ui.layer)}` : '层'} <span class="dd-caret">▾</span>
        </button>
        <div class="dd-menu">
          ${ddItem('layer', '', '全部层', '', noLayer.length, !ui.layer)}
          ${allLayers.map((name) => ddItem('layer', name, name, '', layerCount(name), ui.layer === name)).join('')}
        </div>
      </div>`;

    const quickPills = !triton ? '' : [
      ['', '全部', noAdapt.length, null],
      ['need', '需要适配', adaptCount('need'), VERDICT_COLOR['需要适配']],
      ['substantive', '实质适配（非仅 patch）', adaptCount('substantive'), VERDICT_COLOR['需要适配']],
      ['none', '不需要', adaptCount('none'), VERDICT_COLOR['不需要']],
      ['irrelevant', '与昇腾无关', adaptCount('irrelevant'), VERDICT_COLOR['与昇腾无关']],
    ].map(([val, label, num, color]) => `
      <button type="button" class="qpill${ui.adapt === val ? ' active' : ''}" data-pick="adapt" data-val="${esc(val)}">
        ${color ? `<span class="swatch" style="background:${color}"></span>` : ''}${esc(label)} <span class="qnum">${num}</span>
      </button>`).join('');

    const activeChips = [];
    if (ui.q.trim()) activeChips.push(['q', `关键词：${ui.q.trim()}`]);
    if (ui.adapt) activeChips.push(['adapt', `昇腾适配：${adaptLabel(ui.adapt, vocab)}`]);
    if (ui.cat && catLabelCur) activeChips.push(['cat', `类别：${catLabelCur}`]);
    if (ui.layer) activeChips.push(['layer', `层：${ui.layer}`]);

    return `<div class="filter-box">
      <div class="filter-row">
        <div class="search-wrap">
          <svg class="search-icon" aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="7" cy="7" r="5"/><path d="M11 11l3.5 3.5" stroke-linecap="round"/></svg>
          <input type="text" id="f-q" placeholder="搜索名称 / 标题 / 概要 / 结论理由 / #PR 号" value="${esc(ui.q)}">
          ${ui.q ? '<button type="button" class="search-clear" id="f-q-clear" title="清空搜索">×</button>' : ''}
        </div>
        ${adaptMenu}${catMenu}${layerMenu}
      </div>
      ${triton ? `<div class="quick-bar"><span class="muted" style="font-size:12px">快捷筛选：</span>${quickPills}</div>` : ''}
      ${activeChips.length ? `<div class="active-chips"><span class="muted">已选条件：</span>
        ${activeChips.map(([k, txt]) => `<button type="button" class="fchip" data-clear="${esc(k)}" title="点击移除">${esc(txt)} <span class="fchip-x">×</span></button>`).join('')}
        <button type="button" class="clear-all" id="f-clear-all">清空全部</button>
      </div>` : ''}
    </div>`;
  }

  function bindRangeEvents(index, st, refocusQ) {
    const q = document.getElementById('f-q');
    if (q) {
      q.oninput = () => { ui.q = q.value; renderRange(index, st, true); };
      if (refocusQ) { q.focus(); q.setSelectionRange(q.value.length, q.value.length); }
    }
    const qClear = document.getElementById('f-q-clear');
    if (qClear) qClear.onclick = () => { ui.q = ''; renderRange(index, st, true); };

    app.querySelectorAll('[data-dd-toggle]').forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const box = btn.closest('.dd');
        const wasOpen = box.classList.contains('open');
        closeDropdowns();
        if (!wasOpen) box.classList.add('open');
      };
    });
    app.querySelectorAll('[data-pick]').forEach((btn) => {
      btn.onclick = () => {
        const k = btn.dataset.pick, v = btn.dataset.val;
        ui[k] = (btn.classList.contains('qpill') && ui[k] === v && v !== '') ? '' : v;
        renderRange(index, st, false);
      };
    });
    app.querySelectorAll('[data-clear]').forEach((btn) => {
      btn.onclick = () => { ui[btn.dataset.clear] = ''; renderRange(index, st, false); };
    });
    const clearAll = document.getElementById('f-clear-all');
    if (clearAll) clearAll.onclick = () => { ui.q = ''; ui.adapt = ''; ui.cat = ''; ui.layer = ''; renderRange(index, st, false); };

    app.querySelectorAll('[data-subtab]').forEach((btn) => {
      btn.onclick = () => { ui.tab = btn.dataset.subtab; renderRange(index, st, false); };
    });
    app.querySelectorAll('[data-mode]').forEach((btn) => {
      btn.onclick = () => { ui.mode = btn.dataset.mode; renderRange(index, st, false); };
    });
  }

  function closeDropdowns() {
    document.querySelectorAll('.dd.open').forEach((el) => el.classList.remove('open'));
  }

  function segmented(parts) {
    const shown = parts.filter(([, n]) => n > 0);
    const label = shown.map(([v, n]) => `${v} ${n}`).join('，');
    if (!shown.length) return '<div class="seg" role="img" aria-label="还没有结论"></div>';
    return `<div class="seg" role="img" aria-label="${esc(label)}">` +
      shown.map(([v, n]) => `<span class="seg-part" style="flex-grow:${n};flex-basis:0;background:${VERDICT_COLOR[v] || '#b8c0cc'}" title="${esc(v)}：${n}"></span>`).join('') +
      '</div>';
  }

  // ---------------------------------------------------------------- product-changes body
  function renderProductBody(isFeatTab, rows, maxN, triton, vocab, project, range) {
    if (!rows.length) {
      return '<div class="empty-hint">当前筛选条件下没有匹配的条目，试试放宽条件或切换到另一个子标签查看。</div>';
    }
    if (ui.mode === 'ascend' && triton) {
      return isFeatTab ? ascendGroupView(rows, true, vocab, project, range) : ascendGroupView(rows, false, vocab, project, range);
    }
    return isFeatTab ? featuresListView(rows, maxN, triton, vocab, project, range) : otherListView(rows, triton, vocab, project, range);
  }

  /** Sub-tab 1 (list): main features ordered by PR count with size bars. */
  function featuresListView(rows, maxN, triton, vocab, project, range) {
    const sorted = rows.slice().sort((a, b) => (b.commit_count - a.commit_count) || String(a.first_seen).localeCompare(String(b.first_seen)));
    return `<ul class="feat-list">${sorted.map((f) => `
      <li class="feat-row">
        <div class="feat-main">
          <div class="feat-head">${categoryTag(f.category, vocab)}${featureLink(project, range, f)}${triton ? ascendTag(f.verdict, f.adapt_reasons, vocab) : ''}</div>
          <div class="what muted" title="${esc(f.what || '')}">${esc(f.what || '（还没有分析）')}</div></div>
        <div class="size" title="${esc(f.name)}：${f.commit_count} 个 PR，${esc(f.first_seen)} ~ ${esc(f.last_seen)}">
          <div class="bar-track"><div class="bar-fill" style="width:${(100 * f.commit_count / maxN).toFixed(1)}%"></div></div><span class="num">${f.commit_count}</span></div>
        <div class="feat-side"><span class="chips">${(f.layers || []).slice(0, 3).map((l) => `<span class="tag">${esc(l)}</span>`).join('')}</span>
          <span class="muted">${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span></div>
      </li>`).join('')}</ul>`;
  }

  /** Sub-tab 2 (list): unassigned product PRs ordered by adaptation priority -> breaking -> newest. */
  function otherListView(rows, triton, vocab, project, range) {
    const prio = (p) => {
      if (p.verdict === '需要适配') return isPatchOnly(p, false) ? 1 : 0;
      if (p.verdict === '不需要') return 2;
      if (p.verdict === '与昇腾无关') return 3;
      return 4;
    };
    const sorted = rows.slice().sort((a, b) => (prio(a) - prio(b))
      || ((b.breaking ? 1 : 0) - (a.breaking ? 1 : 0))
      || String(b.date || '').localeCompare(String(a.date || ''))
      || ((b.pr || 0) - (a.pr || 0)));
    const showWhy = (p) => p.verdict_reason && (p.verdict === '需要适配' || ui.adapt);
    return `<ul class="feat-list">${sorted.map((p) => `
      <li class="feat-row nosize">
        <div class="feat-main">
          <div class="feat-head">
            ${categoryTag(p.category, vocab)}
            <span class="pr-num">${p.pr ? `#${esc(p.pr)}` : ''}</span>
            <a class="feat-name" href="${href(project, range, 'commits/' + p.sha)}">${esc(p.title)}</a>
            ${p.breaking ? breakingTag() : ''}
            ${triton ? ascendTag(p.verdict, p.reasons, vocab) : ''}
          </div>
          ${p.summary ? `<div class="what muted" title="${esc(p.summary)}">${esc(p.summary)}</div>` : ''}
          ${showWhy(p) ? `<div class="revert-note" title="${esc(p.verdict_reason)}">昇腾判断：${esc(p.verdict_reason)}</div>` : ''}
        </div>
        <div class="feat-side">
          <span class="chips">${layersOf(p, false).slice(0, 3).map((l) => `<span class="tag">${esc(l)}</span>`).join('')}</span>
          <span class="muted">${esc(p.date || '')}${p.pr ? ` · <a href="${ghPR(project, p.pr)}" target="_blank" rel="noopener">GitHub #${esc(p.pr)} ↗</a>` : ''}</span>
        </div>
      </li>`).join('')}</ul>`;
  }

  /** Ascend-reason grouped view: works identically for both 明确特性 and 小特性与单点变更.
   *  An item with several labels is listed under each of them; outside the group of its first label it says which others it is in. */
  function ascendGroupView(rows, isFeat, vocab, project, range) {
    const need = rows.filter((x) => x.verdict === '需要适配');
    const reasonOrder = vocab.reason_order || Object.keys(vocab.reason);
    const labelsOf = (x) => reasonsOf(x, isFeat).filter((c) => reasonOrder.includes(c));
    const byReason = reasonOrder.map((r) => [r, need.filter((x) => labelsOf(x).includes(r))]).filter(([, l]) => l.length);
    const unreasoned = need.filter((x) => !labelsOf(x).length);
    const notNeeded = rows.filter((x) => x.verdict === '不需要');
    const irrelevant = rows.filter((x) => x.verdict === '与昇腾无关');
    const unanalysed = rows.filter((x) => !x.verdict);
    const order = (l) => (isFeat
      ? l.slice().sort((a, b) => ((RANK[a.adapt_level] ?? 9) - (RANK[b.adapt_level] ?? 9)) || (b.commit_count - a.commit_count))
      : l.slice().sort((a, b) => ((b.breaking ? 1 : 0) - (a.breaking ? 1 : 0)) || String(b.date || '').localeCompare(String(a.date || ''))));
    const renderRow = isFeat ? ascendFeatureRow(project, range, vocab) : ascendOtherRow(project, range, vocab);
    const otherGroups = (x, r) => {
      const rest = labelsOf(x).filter((c) => c !== r);
      return (rest.length && labelsOf(x)[0] !== r) ? `<span class="also-in">同时属于：${esc(reasonLabels(rest, vocab))}</span>` : '';
    };
    const group = (title, list, note, code) => (list.length ? `<div class="vgroup"><h3>${title} <span class="muted">${list.length}</span>${note ? ` <span class="muted head-note">${esc(note)}</span>` : ''}</h3>
      <ul class="feat-list">${order(list).map((x) => renderRow(x, code ? otherGroups(x, code) : '')).join('')}</ul></div>` : '');
    const openIrrel = ui.adapt === 'irrelevant' || (!need.length && !notNeeded.length) ? ' open' : '';
    const compactItem = isFeat
      ? (f) => `<li>${categoryTag(f.category, vocab)}${featureLink(project, range, f)}<span class="muted">${f.commit_count} 个 PR</span></li>`
      : (p) => `<li>${categoryTag(p.category, vocab)}<span class="pr-num">${p.pr ? `#${esc(p.pr)}` : ''}</span><a href="${href(project, range, 'commits/' + p.sha)}">${esc(p.title)}</a>${p.breaking ? breakingTag() : ''}<span class="muted">${esc(p.date || '')}</span></li>`;
    return `${byReason.map(([r, l]) => {
      const info = vocab.reason[r] || { label: r, definition: '' };
      return group(`${verdictTag('需要适配')} · ${esc(info.label)}`, l, info.definition, r);
    }).join('')}
      ${unreasoned.length ? group(verdictTag('需要适配'), unreasoned) : ''}
      ${group(verdictTag('不需要'), notNeeded, VERDICT_DEF['不需要'])}
      ${irrelevant.length ? `<details class="vgroup"${openIrrel}><summary>${verdictTag('与昇腾无关')} <span class="muted">${irrelevant.length}</span></summary>
        <ul class="feat-list compact">${order(irrelevant).map(compactItem).join('')}</ul></details>` : ''}
      ${unanalysed.length ? `<div class="notice">${unanalysed.length} 条还没有昇腾结论。</div>` : ''}`;
  }

  const ascendFeatureRow = (project, range, vocab) => (f, extra = '') => `<li class="feat-row nosize">
      <div class="feat-main">
        <div class="feat-head">${categoryTag(f.category, vocab)}${featureLink(project, range, f)}${oneThing(f.one_thing) ? '' : `<span class="tag warn tip" data-tip="${esc(f.one_thing)}" tabindex="0">可能不是一件事</span>`}</div>
        <div class="what" title="${esc(f.verdict_reason || '')}">${esc(f.verdict_reason || '（没有理由）')}</div></div>
      <div class="feat-side"><span class="chips">${levelTag(f.adapt_level)}${effortShort(f.effort)}</span>
        <span class="muted">${f.commit_count} 个 PR · ${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span>${extra}</div>
    </li>`;

  const ascendOtherRow = (project, range, vocab) => (p, extra = '') => `<li class="feat-row nosize">
      <div class="feat-main">
        <div class="feat-head">${categoryTag(p.category, vocab)}<span class="pr-num">${p.pr ? `#${esc(p.pr)}` : ''}</span>
          <a class="feat-name" href="${href(project, range, 'commits/' + p.sha)}">${esc(p.title)}</a>${p.breaking ? breakingTag() : ''}</div>
        <div class="what" title="${esc(p.verdict_reason || '')}">${esc(p.verdict_reason || p.summary || '（没有理由）')}</div></div>
      <div class="feat-side"><span class="chips">${layersOf(p, false).slice(0, 3).map((l) => `<span class="tag">${esc(l)}</span>`).join('')}</span>
        <span class="muted">${esc(p.date || '')}${p.pr ? ` · <a href="${ghPR(project, p.pr)}" target="_blank" rel="noopener">GitHub #${esc(p.pr)} ↗</a>` : ''}</span>${extra}</div>
    </li>`;

  // ---------------------------------------------------------------- reverted & non-product footer sections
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

  function nonProductSection(nonProd, project, range) {
    if (!nonProd.length) return '';
    return `<section class="panel nonprod-panel">
      <details><summary>非产品代码 · ${nonProd.length} 个 <span class="muted head-note">纯测试 / 文档 / CI / 打包脚本，不做卡片与昇腾分析</span></summary>
        <ul class="other-list">${nonProd.map((p) => `<li><span class="muted date">${esc(p.date)}</span> ${prLink(project, p.pr)}
          <a href="${href(project, range, 'commits/' + p.sha)}">${esc(p.title)}</a></li>`).join('')}</ul>
      </details></section>`;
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
    const reasons = reasonsOf({ adapt_reasons: imp && imp.reasons }, true);
    const tags = reasonTags(reasons, vocab);
    const patchOnly = reasons.length === 1 && reasons[0] === 'patch';
    const impactBlock = !triton || f.reverted || !f.verdict ? '' : `
      <div class="panel"><h2>对昇腾意味着什么</h2>
        <p class="summary">${solidVerdict(f.verdict)} ${tags ? tags + ' ' : ''}${esc(f.verdict_reason || '')}</p>
        ${imp && imp.rationale ? `<h3>依据</h3><p>${esc(imp.rationale)}</p>` : ''}
        ${hits.length ? `<h3>改动了被 Ascend patch 修改的上游文件</h3><ul class="list">${hits.map((h) => `<li><code>${esc(h.path)}</code> ← ${h.patches.map(esc).join('、')}</li>`).join('')}</ul>` : ''}
        ${imp && (imp.affected_components || []).length ? `<h3>涉及的昇腾组件</h3>${ul(imp.affected_components)}` : ''}
        ${imp && (imp.upstream_interfaces || []).length ? `<h3>被改变且昇腾有调用点的上游接口</h3>${ul(imp.upstream_interfaces)}` : ''}
        ${imp ? `<div class="meta" style="margin-top:10px"><span>patch 冲突风险：${esc(imp.patch_conflict_risk || '-')}</span></div>` : ''}
        ${imp && imp.context_note ? `<p class="muted" style="margin-top:6px">${esc(imp.context_note)}</p>` : ''}
      </div>`;
    const planBlock = f.reverted || !ad ? '' : `
      <div class="panel"><h2>适配方案 ${effortTag(ad.effort)}</h2>
        <details ${patchOnly ? '' : 'open'}><summary>${(ad.steps || []).length} 步、${(ad.tests || []).length} 项测试、${(ad.risks || []).length} 条风险</summary>
        ${(ad.steps || []).map((s, i) => `<div class="step"><div class="step-title">${i + 1}. ${stepKind(s, vocab)}${esc(s.title)}</div><div class="muted">${esc(s.detail || '')}</div>
          <div class="files">${(s.files || []).map((x) => `<code>${esc(x)}</code>`).join('')}</div></div>`).join('') || '<p class="muted">无</p>'}
        ${(ad.tests || []).length ? `<h3>测试</h3>${ul(ad.tests)}` : ''}
        ${(ad.risks || []).length ? `<h3>风险</h3><ul class="list">${ad.risks.map((x) => `<li class="risk">${esc(x)}</li>`).join('')}</ul>` : ''}
        </details></div>`;
    const hint = oneThing(f.one_thing) ? '' : `<span class="tag warn tip" data-tip="${esc(f.one_thing)}" tabindex="0">可能不是一件事</span>`;
    setHTML(app, `
      <div class="crumb"><a href="${href(st.project, st.range)}">← ${esc(st.project)} · ${esc(st.range)}</a> › <span class="muted">明确特性</span></div>
      <div class="panel">
        <div class="title-row">${categoryTag(f.category, vocab)}<h1>${esc(f.name)}</h1>
          ${f.reverted ? '<span class="tag reverted">已被上游回退</span>'
            : (triton ? `${solidVerdict(f.verdict)}${tags}${levelTag(imp && imp.level)}${effortTag(ad && ad.effort)}` : '')}${hint}</div>
        <div class="meta"><span>${esc(f.first_seen)} ~ ${esc(f.last_seen)}</span><span>${f.commits.length} 个 PR${breaking ? `，其中 ${breaking} 个带破坏性变更` : ''}</span>
          <span>层：${(f.layers || []).map(esc).join('、') || '-'}</span><span>标题标签：${(f.areas || []).map(esc).join('、') || '-'}</span></div>
        ${f.reverted ? `<div class="notice" style="margin-top:12px">这个特性的改动在区间结束前已被上游全部回退，最终版本里不存在，不需要昇腾适配。${f.revert_note ? `回退记录：${esc(f.revert_note)}` : ''}</div>` : ''}
        <h3>做了什么</h3><p class="summary">${esc(f.what || '（还没有分析）')}</p>
        <h3>分了几步</h3>${(f.steps || []).length ? `<ol class="steps">${f.steps.map((s) => `<li>${esc(s)}</li>`).join('')}</ol>` : '<p class="muted">（还没有分析）</p>'}
        ${f.definition ? `<p class="muted" style="margin-top:12px">清单里的定义：${esc(f.definition)}</p>` : ''}
        ${(f.sources || []).length ? `<p class="muted" style="margin-top:6px">${f.sources.length > 1 ? '跨版本合并自：' : '来自单版本区间：'}${f.sources.map((s) => `<a href="${href(st.project, s.range, 'features/' + s.id)}">${esc(s.range)} · ${esc(s.name)}</a>`).join(' + ')}</p>` : ''}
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
    const index = !owner ? await fetchJSON(INDEX_OF(st.project, st.range)).catch(() => null) : null;
    const vocab = vocabOf(index);
    const bucket = (index && index.other_bucket) || {};
    const entry = (bucket.prs || []).find((p) => p.sha === c.sha);
    const isProdOther = entry && isProductPR(entry);
    const hits = (entry && entry.patch_hits) || [];
    const verdictBlock = !(entry && entry.verdict) ? '' : `<div class="panel">
      <h2>对昇腾意味着什么 <span class="muted head-note">小特性与单点变更，逐 PR 判定</span></h2>
      <p class="summary">${solidVerdict(entry.verdict)} ${reasonTags(entry.reasons, vocab) ? reasonTags(entry.reasons, vocab) + ' ' : ''}${esc(entry.verdict_reason || '')}</p>
      ${hits.length ? `<h3>改动了被 Ascend patch 修改的上游文件</h3><ul class="list">${hits.map((h) => `<li><code>${esc(h.path)}</code> ← ${h.patches.map(esc).join('、')}</li>`).join('')}</ul>` : ''}
    </div>`;
    const crumbTail = owner
      ? `<a href="${href(st.project, st.range, 'features/' + owner)}">${esc(owner)}</a>`
      : isProdOther
        ? `<a href="#/${esc(st.project)}/${esc(st.range)}?tab=other">小特性与单点变更</a>`
        : '<span class="muted">非产品代码</span>';
    setHTML(app, `
      <div class="crumb"><a href="${href(st.project, st.range)}">← ${esc(st.project)} · ${esc(st.range)}</a> › ${crumbTail}</div>
      <div class="panel">
        <div class="title-row">${entry && entry.category ? categoryTag(entry.category, vocab) : ''}<h1 style="font-size:17px;margin:0">${esc(c.title)}</h1></div>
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
    if (st.page === 'range') {
      if (key !== rangeKey || st.hasQuery) {
        ui = { tab: st.tab, mode: st.mode, q: st.q, adapt: st.adapt, cat: st.cat, layer: st.layer };
        rangeKey = key;
      }
    }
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
    document.addEventListener('click', (e) => { if (!e.target.closest('.dd')) closeDropdowns(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDropdowns(); });
    window.addEventListener('hashchange', render);
    await render();
  })();
})();
