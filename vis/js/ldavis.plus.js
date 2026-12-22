/* 主题气泡图查看器
 *
 * 用 canvas 绘制，不用 SVG 逐元素建 DOM，几百个主题也能一帧画完。
 * 支持缩放、平移、拖动单个气泡、悬停提示、点击选主题、中英文切换、
 * 标题与图注直接编辑、整图导出 PNG、每张图各导出自己的数据 CSV。
 *
 * 数据来自 pylda.vis.prepare，字段沿用 pyLDAvis 的命名以便复用现有产物。
 */
(function (global) {
  'use strict';

  var I18N = {
    zh: {
      title: '主题气泡图',
      subtitle: '圆面积表示主题在语料中的占比，位置由主题间 Jensen-Shannon 距离降维得到',
      caption: '注：左侧为主题地图，点击气泡查看该主题的词；右侧词表随 λ 变化，λ=1 只看主题内概率，λ=0 只看独特性',
      legendSize: '面积 ∝ 主题占比，极小主题按最小半径显示',
      legendColor: '颜色区分主题',
      legendHint: '滚轮缩放，拖空白平移，拖气泡移动单点，Shift 拖动或点框选拉框放大',
      legendHintPlot: '滚轮缩放，拖空白平移，Shift 拖动或点框选拉框放大',
      netLabel: '视角',
      netAll: '全局网络',
      netTopic: '主题 ',
      box: '框选',
      boxTip: '在图上拖出矩形，松开后整块按同一比例放大并居中，气泡与文字一起放大；一次放大后自动退出',
      termsDefault: '全部主题的词',
      termsAll: '全部主题的词',
      metaAll: 'λ={lam}，按 λ 相关度跨主题取最多 {r} 词，数值为{unit}',
      termsTopic: '主题 {n} 的词',
      font: '切换字号',
      lam: 'λ 相关性',
      lamNote: '左端偏独特性词，右端偏主题内概率高的词；未选主题时右端按语料频次。拖动后右栏词表与气泡下方短标签同步重排',
      search: '搜索词',
      png: '导出 PNG',
      csv: '导出 CSV',
      fieldHead: '字段说明',
      fieldMeaning: '含义',
      reset: '复位视图',
      resetBtn: '复位',
      zin: '放大',
      zout: '缩小',
      lang: 'EN',
      share: '占比',
      shareTopic: '主题占比',
      freq: '词频',
      lift: '提升度',
      tipTopic: '本主题内概率 {p}，期望计数 {c}，提升度 {l}',
      tipGlobal: '语料频次 {c}，提升度 {l}',
      empty: '没有匹配的词',
      none: '未选择主题',
      unitGlobal: '语料频次',
      unitTopic: '本主题内概率',
      metaTopic: 'λ={lam}，取本主题前 {r} 词，数值为{unit}',
      metaDefault: 'λ=1，按语料频次跨主题取最多 {r} 词，数值为{unit}',
      legendTitle: '主题 / 占比',
      styleLabel: '风格',
      themeLabel: '配色',
      shapeLabel: '词云形状',
      styleNames: { bubble: '气泡', report: '报告', academic: '学术', dark: '深色' },
      themeNames: { vivid: '鲜明', muted: '柔和', okabe: '色弱友好', cool: '冷色', warm: '暖色' }
    },
    en: {
      title: 'Topic Bubble Map',
      subtitle: 'Bubble area encodes topic prevalence; positions come from Jensen-Shannon distance reduction',
      caption: 'Note: click a bubble to inspect its terms. The term list follows lambda; lambda=1 ranks by probability within the topic, lambda=0 by exclusivity',
      legendSize: 'area ∝ prevalence, tiny topics use a minimum radius',
      legendColor: 'colour = topic',
      legendHint: 'wheel to zoom, drag canvas to pan, drag a bubble to move it, Shift+drag to box zoom',
      legendHintPlot: 'wheel to zoom, drag canvas to pan, Shift+drag to box zoom',
      netLabel: 'View',
      netAll: 'Global',
      netTopic: 'Topic ',
      box: 'Box',
      boxTip: 'drag a rectangle to magnify that region by a single scale, bubbles and labels grow together; exits after one zoom',
      termsDefault: 'Terms across all topics',
      termsAll: 'Terms across all topics',
      metaAll: 'lambda={lam}, at most {r} terms across topics by lambda relevance, value is {unit}',
      termsTopic: 'Terms of topic {n}',
      font: 'cycle text size',
      lam: 'lambda relevance',
      lamNote: 'left favours exclusive terms, right favours high within-topic probability, or corpus count when no topic is selected; the term list and bubble labels re-rank as you drag',
      search: 'search terms',
      png: 'Export PNG',
      csv: 'Export CSV',
      fieldHead: 'Field notes',
      fieldMeaning: 'Description',
      reset: 'Reset view',
      resetBtn: 'Reset',
      zin: 'Zoom in',
      zout: 'Zoom out',
      lang: '中文',
      share: 'share',
      shareTopic: 'topic share',
      freq: 'freq',
      lift: 'lift',
      tipTopic: 'within-topic probability {p}, expected count {c}, lift {l}',
      tipGlobal: 'corpus count {c}, lift {l}',
      empty: 'no matching term',
      none: 'no topic selected',
      unitGlobal: 'corpus count',
      unitTopic: 'probability within topic',
      metaTopic: 'lambda={lam}, top {r} terms of the selected topic, value is {unit}',
      metaDefault: 'lambda=1, at most {r} terms across topics by corpus count, value is {unit}',
      legendTitle: 'topic / share',
      styleLabel: 'Style',
      themeLabel: 'Colour',
      shapeLabel: 'Shape',
      styleNames: { bubble: 'Bubble', report: 'Report', academic: 'Academic', dark: 'Dark' },
      themeNames: { vivid: 'Vivid', muted: 'Muted', okabe: 'CVD-safe', cool: 'Cool', warm: 'Warm' }
    }
  };

  // 每张图表尾附字段说明，正文数据区保持原样，旧脚本从首行读表不受影响
  var FIELD_NOTES = {
    zh: {
      bubble: {
        term: '词项文本',
        category: '所属主题，格式为Topic加主题号',
        freq: '该词在所属主题内的期望词次数',
        total: '该词在全语料中的总频次，由各主题期望词计数汇总',
        prob: '该词在所属主题内的概率，由logprob取指数还原',
        logprob: '主题内词概率的自然对数',
        loglift: '提升度的自然对数，等于ln主题内概率减ln语料词概率，大于0表示相对语料更集中',
        coherence: '所属主题的一致性分数，同一主题下所有行相同'
      },
      sim: {
        topic: '行标签列，写主题号',
        topicCol: '该列主题与行主题的相似度，等于1减JS散度，范围0到1，对角线恒为1'
      },
      cluster: {
        step: '合并步骤，从1起',
        left: '左子节点，叶子记T加主题号，内部节点记C加合并步数',
        right: '右子节点',
        distance: '原始平均连接距离，不是图上归一化高度',
        size: '合并后包含的主题数',
        members: '合并后包含的主题号，空格分隔'
      },
      docmap: {
        doc_index: '文档在输入语料中的序号，从0起',
        topicCol: '文档属于该列主题的概率',
        dom_topic: '文档的主导主题，格式为T加主题号',
        confidence: '主导主题概率，取该文档各主题概率的最大值',
        x: '文档在二维主题地图上的横坐标',
        y: '文档在二维主题地图上的纵坐标'
      },
      flow: {
        slice_index: '时间段序号，从0起',
        slice: '时间段标签',
        topic_id: '该时间段内的主题号，格式为T加主题号，跨段不通用',
        chain: '主题链编号，格式为C加编号，同一链跨段对应',
        share: '该主题在该时间段的占比',
        top_terms: '主题短标签词'
      },
      network: {
        subnet: '子网名，全局网记global，主题子网记T加主题号',
        source: '边起点词',
        target: '边终点词',
        npmi: '文档级归一化点互信息，范围负1到1，越高共现越强',
        cooccur: '两词共同出现的文档数',
        mix: '综合边权，全局网为0.55乘NPMI加0.45乘非负余弦，主题子网等于NPMI',
        cosine: '两词PPMI-SVD词向量的余弦相似度，无语料或向量不可用时为0',
        cross_topic: '是否跨主题边，1是0否，仅全局网标记',
        source_freq: '起点词在语料中的频次',
        target_freq: '终点词在语料中的频次'
      },
      cloud: {
        topic_id: '主题号',
        rank: '该词在该主题内的排名，从1起',
        term: '词项文本',
        weight: '该词在主题内的概率'
      }
    },
    en: {
      bubble: {
        term: 'term text',
        category: 'topic label in the form Topic plus topic number',
        freq: 'expected count of the term within its topic',
        total: 'total corpus frequency of the term, summed over topic expected counts',
        prob: 'within-topic term probability reconstructed from logprob',
        logprob: 'natural log of the within-topic term probability',
        loglift: 'natural log of lift, ln within-topic probability minus ln corpus term probability, above 0 means concentrated in the topic',
        coherence: 'coherence score of the topic, repeated on every term row of that topic'
      },
      sim: {
        topic: 'row label column holding the topic id',
        topicCol: 'similarity between this column topic and the row topic, 1 minus JS divergence, 0 to 1, diagonal fixed at 1'
      },
      cluster: {
        step: 'merge step starting from 1',
        left: 'left child node, T plus topic number for a leaf and C plus merge step for an internal node',
        right: 'right child node',
        distance: 'raw average linkage distance, not the normalised height in the plot',
        size: 'number of topics merged into the node',
        members: 'topic ids contained in the merge, space separated'
      },
      docmap: {
        doc_index: 'document index in the input corpus, starting from 0',
        topicCol: 'probability that the document belongs to this topic',
        dom_topic: 'dominant topic of the document in the form T plus topic number',
        confidence: 'largest topic probability of the document',
        x: 'horizontal coordinate on the two-dimensional topic map',
        y: 'vertical coordinate on the two-dimensional topic map'
      },
      flow: {
        slice_index: 'time slice index starting from 0',
        slice: 'time slice label',
        topic_id: 'topic id within this slice in the form T plus topic number, not comparable across slices',
        chain: 'topic chain id in the form C plus number, matching the same chain across slices',
        share: 'share of the topic in this time slice',
        top_terms: 'short label terms of the topic'
      },
      network: {
        subnet: 'subnet name, global for the global network and T plus topic number for a topic subnet',
        source: 'source term of the edge',
        target: 'target term of the edge',
        npmi: 'document-level normalised pointwise mutual information from -1 to 1, higher means stronger co-occurrence',
        cooccur: 'number of documents containing both terms',
        mix: 'combined edge weight, 0.55 times NPMI plus 0.45 times non-negative cosine on the global network and NPMI on topic subnets',
        cosine: 'cosine similarity of PPMI-SVD term vectors, 0 when corpus vectors are unavailable',
        cross_topic: 'whether the edge crosses topics, 1 yes and 0 no, marked on the global network only',
        source_freq: 'corpus frequency of the source term',
        target_freq: 'corpus frequency of the target term'
      },
      cloud: {
        topic_id: 'topic id',
        rank: 'rank of the term within the topic starting from 1',
        term: 'term text',
        weight: 'within-topic probability of the term'
      }
    }
  };

  // 视觉风格与配色都由 ldavis.styles.js 这份插件提供，绘制代码只读 STYLES/PALETTES，
  // 加风格不改这里。插件没加载时退回一份最小可用的默认值，页面不至于白屏。
  var PLUG = (global.LDV_STYLE_PLUGINS || {});
  var STYLES = PLUG.styles && Object.keys(PLUG.styles).length ? PLUG.styles : null;
  var PALETTES = PLUG.palettes && Object.keys(PLUG.palettes).length ? PLUG.palettes : null;

  if (!STYLES || !PALETTES) {
    var FALLBACK_FONT = '"Inter","Segoe UI","Microsoft YaHei",sans-serif';
    if (global.console) { global.console.warn('ldavis.styles.js 未加载，使用内置简化风格'); }
    STYLES = {
      bubble: {
        label: { zh: '气泡', en: 'Bubble' },
        bubble: 'gradient', shadow: 'rgba(18,36,61,0.20)', ring: null,
        numInk: '#ffffff', numHalo: 'rgba(18,36,61,0.28)', shareInk: '#ffffff',
        labelInk: '#33455e', labelChip: false, labelHalo: 'rgba(255,255,255,0.92)',
        chipBg: '#ffffff', legendInk: '#334158', legendBg: '#fbfcfe',
        pageBg: '#ffffff', muted: '#5b6b80', track: '#eef2f8', bar: '#4a7bf7',
        line: '#e6ecf5', hl: 'rgba(63,111,216,0.12)', hl2: 'rgba(18,36,61,0.05)',
        font: FALLBACK_FONT, cls: 's-bubble'
      }
    };
    PALETTES = {
      vivid: {
        label: { zh: '鲜明', en: 'Vivid' },
        colors: ['#3f6fd8', '#e0663c', '#2f9e8f', '#9b59b6', '#d4a017',
                 '#5b8c3e', '#c0392b', '#2b7bba', '#8e6bbf', '#c76b1f']
      }
    };
  }

  // 下拉框的选项文字优先取插件里带的 label，插件没写才退回 i18n 表
  function pluginLabel(entry, lang, fallback) {
    var lab = entry && entry.label;
    if (lab && lab[lang]) { return lab[lang]; }
    return fallback || '';
  }

  function pad2(n) { return n < 10 ? '0' + n : String(n); }

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  function Viewer(root, data, opts) {
    this.root = root;
    this.data = data;
    this.opts = opts || {};
    this.lang = this.opts.lang === 'en' ? 'en' : 'zh';

    var mds = data.mdsDat || {};
    this.topics = (mds.topics || []).slice();
    this.freq = (mds.Freq || []).slice();
    this.world = this.topics.map(function (t, i) {
      return { x: mds.x ? mds.x[i] : 0, y: mds.y ? mds.y[i] : 0 };
    });
    this.labels = this.opts.labels || {};

    // 主题几乎不可分时 PCoA 会把所有点压到同一点，画出来只剩一个圆。
    // 这种情况下把主题按占比均分到一个小圆上，至少能看清有几个主题、各占多少。
    if (this.world.length > 1) {
      var xs = this.world.map(function (p) { return p.x; });
      var ys = this.world.map(function (p) { return p.y; });
      var spanX = Math.max.apply(null, xs) - Math.min.apply(null, xs);
      var spanY = Math.max.apply(null, ys) - Math.min.apply(null, ys);
      if (Math.max(spanX, spanY) < 1e-6) {
        var n = this.world.length;
        this.world.forEach(function (p, i) {
          var a = i / n * Math.PI * 2;
          p.x = Math.cos(a);
          p.y = Math.sin(a);
        });
        this.degenerate = true;
      }
    }

    this.R = data.R || 30;
    this.lamStep = data['lambda.step'] || 0.01;
    this.lam = 1;
    this.searchText = '';

    this.tinfo = this.indexTerms(data.tinfo || {});
    // 气泡下挂的三个词按当前 λ 取相关度最高的三个，拖动滑杆时地图上会有可见变化
    this.refreshTopTerms();
    this.selected = -1;
    this.hover = -1;
    this.view = { k: 1, tx: 0, ty: 0 };
    this.dirty = {};
    this.userMoved = false;
    // 框选进入整体放大口径，复位时退回滚轮的阻尼口径
    this.proportional = false;
    this.hoverLegend = -1;
    this.boxMode = false;
    this.selRect = null;

    // prepare_views 给的补充视图；没有就给空对象，页签栏不出现
    this.views = data.extraViews || null;
    this.tab = 'bubble';
    // 每个补充视图各记一套缩放平移，切页签回来还是原来的视角
    this.vbox = {};
    // 补充视图的悬停与选中项：key 由各视图自己命名，主查看器只负责保存与切换
    this.vHover = null;
    this.vSel = null;
    this.shapeName = 'circle';

    this.styleName = (this.opts.style || 'bubble');
    this.themeName = (this.opts.theme || 'vivid');
    if (!STYLES[this.styleName]) { this.styleName = Object.keys(STYLES)[0]; }
    if (!PALETTES[this.themeName]) { this.themeName = Object.keys(PALETTES)[0]; }
    this.S = STYLES[this.styleName];
    this.applyPalette();

    // 画布里的文字不跟随 CSS，字号按钮要单独作用在这套尺寸上，1.45 是默认观感
    this.tsIndex = 0;
    this.fontScale = 1.45;

    this.build();
  }

  Viewer.prototype.fontScaleBase = 1.45;

  Viewer.prototype.fnt = function (weight, size) {
    return weight + ' ' + (size * this.fontScale).toFixed(1) + 'px ' + this.S.font;
  };

  // 行高有限的场景需要自己算像素再压字号，不能让字号无限放大撑破容器
  Viewer.prototype.fntPx = function (weight, px) {
    return weight + ' ' + px.toFixed(1) + 'px ' + this.S.font;
  };

  Viewer.prototype.applyPalette = function () {
    var set = PALETTES[this.themeName] || PALETTES[Object.keys(PALETTES)[0]];
    var colors = set.colors || [];
    this.palette = this.topics.map(function (t, i) { return colors[i % colors.length]; });
  };

  // 风格切换只改这里的三样：画布读的样式表、配色、根节点上的类名。
  // 页面底色与文字色交给 CSS 变量，画布里的颜色交给 this.S，两边不会打架
  Viewer.prototype.applyStyle = function () {
    this.S = STYLES[this.styleName];
    var box = this.root.querySelector('.ldv');
    if (box) {
      Object.keys(STYLES).forEach(function (k) {
        box.classList.remove(STYLES[k].cls);
      });
      box.classList.add(this.S.cls);
    }
    this.applyPalette();
    this.L = this.legendLayout();
    this.legendH = this.L.height;
    if (!this.userMoved) { this.fitView(); }
    this.renderTerms();
    this.draw();
  };

  // 相关度就是 λ 加权的那条式子，和右栏排序同一口径，两处不会给出两套前三词
  Viewer.prototype.refreshTopTerms = function () {
    var lam = this.lam;
    this.topTerms = this.topics.map(function (k) {
      var rows = (this.tinfo['Topic' + k] || []).map(function (r) {
        return { term: r.term, rel: lam * r.logprob + (1 - lam) * r.loglift };
      });
      rows.sort(function (a, b) { return b.rel - a.rel; });
      return rows.slice(0, 3).map(function (r) { return r.term; });
    }, this);
  };

  Viewer.prototype.indexTerms = function (tinfo) {
    var rows = [];
    var n = (tinfo.Term || []).length;
    for (var i = 0; i < n; i++) {
      rows.push({
        ix: tinfo.index ? tinfo.index[i] : i,
        term: tinfo.Term[i],
        freq: tinfo.Freq[i],
        total: tinfo.Total[i],
        cat: tinfo.Category[i],
        logprob: tinfo.logprob[i],
        loglift: tinfo.loglift[i]
      });
    }
    var byCat = {};
    // 同一个词可能出现在多个主题词表里，全局视图要按 λ 取它最相关的那个主题，
    // 所以这里顺手按词建一份索引，拖 λ 时不必再遍历全部行
    var byTerm = {};
    rows.forEach(function (r) {
      (byCat[r.cat] = byCat[r.cat] || []).push(r);
      if (r.cat === 'Default') { return; }
      var e = byTerm[r.term] || (byTerm[r.term] = { term: r.term, freq: r.freq, total: r.total,
                                                    hits: [] });
      e.hits.push(r);
    });
    this.byTerm = byTerm;
    return byCat;
  };

  // 全局视图的相关度：左边按语料频次，右边按这个词最偏的那个主题的提升度。
  // prepare 给 Default 行的 logprob/loglift 只是排名，直接代入 λ 式子两边相抵，
  // 所以以前拖 λ 右栏纹丝不动
  Viewer.prototype.globalRows = function (lam) {
    var out = [];
    var byTerm = this.byTerm || {};
    Object.keys(byTerm).forEach(function (k) {
      var e = byTerm[k];
      var best = null;
      for (var j = 0; j < e.hits.length; j++) {
        var h = e.hits[j];
        if (!best || h.loglift > best.loglift) {
          best = { logprob: h.logprob, loglift: h.loglift };
        }
      }
      var total = e.total || 1;
      out.push({ term: e.term, freq: Math.floor(total), total: total,
                 logprob: best.logprob, loglift: best.loglift,
                 relevance: lam * Math.log(Math.max(total, 0.5)) + (1 - lam) * best.loglift });
    });
    return out;
  };

  Viewer.prototype.build = function () {
    var self = this;
    var t = I18N[this.lang];

    this.root.innerHTML = [
      '<div class="ldv">',
      '  <header class="ldv-head">',
      '    <h1 class="ldv-title" contenteditable="true" spellcheck="false" data-key="title">' + t.title + '</h1>',
      '    <p class="ldv-sub" contenteditable="true" spellcheck="false" data-key="subtitle">' + t.subtitle + '</p>',
      '  </header>',
      '  <div class="ldv-bar">',
      '    <button data-act="zin" title="' + t.zin + '">＋</button>',
      '    <button data-act="zout" title="' + t.zout + '">－</button>',
      '    <button data-act="reset" title="' + t.reset + '">' + t.resetBtn + '</button>',
      '    <button data-act="box" title="' + t.boxTip + '">' + t.box + '</button>',
      '    <span class="ldv-gap"></span>',
      '    <button data-act="png">' + t.png + '</button>',
      '    <button data-act="csv">' + t.csv + '</button>',
      '    <button data-act="font" title="' + t.font + '">A+</button>',
      '    <span class="ldv-gap"></span>',
      '    <label class="ldv-pick">' + t.styleLabel + '<select id="ldv-style">' +
        Object.keys(STYLES).map(function (k) {
          return '<option value="' + k + '"' + (k === this.styleName ? ' selected' : '') + '>' +
                 pluginLabel(STYLES[k], this.lang, t.styleNames[k]) + '</option>';
        }, this).join('') + '</select></label>',
      '    <label class="ldv-pick">' + t.themeLabel + '<select id="ldv-theme">' +
        Object.keys(PALETTES).map(function (k) {
          return '<option value="' + k + '"' + (k === this.themeName ? ' selected' : '') + '>' +
                 pluginLabel(PALETTES[k], this.lang, t.themeNames[k]) + '</option>';
        }, this).join('') + '</select></label>',
      '    <label class="ldv-pick ldv-shapepick">' + t.shapeLabel + '<select id="ldv-shape">' +
        this.shapeOptions() + '</select></label>',
      '    <label class="ldv-pick ldv-netpick">' + t.netLabel + '<select id="ldv-net">' +
        this.netOptions() + '</select></label>',
      '    <input class="ldv-search" id="ldv-search" placeholder="' + t.search + '">',
      '    <button data-act="lang" class="ldv-lang">' + t.lang + '</button>',
      '  </div>',
      this.views ? this.tabsHTML() : '',
      '  <main class="ldv-main">',
      '    <section class="ldv-map">',
      '      <canvas id="ldv-canvas"></canvas>',
      '      <div class="ldv-tip" id="ldv-tip"></div>',
      '    </section>',
      '    <aside class="ldv-side">',
      '      <h2 class="ldv-side-title" id="ldv-terms-title">' + t.termsDefault + '</h2>',
      '      <p class="ldv-meta" id="ldv-meta"></p>',
      '      <div class="ldv-terms" id="ldv-rows"></div>',
      '      <div class="ldv-lamwrap">',
      '        <label class="ldv-lam">' + t.lam + ' <b id="ldv-lamv">1.00</b>',
      '          <input type="range" id="ldv-lam" min="0" max="1" step="' + this.lamStep + '" value="1">',
      '        </label>',
      '        <p class="ldv-lam-note" id="ldv-lamnote">' + t.lamNote + '</p>',
      '      </div>',
      '    </aside>',
      '  </main>',
      '  <footer class="ldv-foot"><p contenteditable="true" spellcheck="false" data-key="caption">' + t.caption + '</p>',
      '  <p class="ldv-hint" data-i18n="legendHint">' + t.legendHint + '</p></footer>',
      '</div>'
    ].join('\n');

    this.cv = this.root.querySelector('#ldv-canvas');
    this.ctx = this.cv.getContext('2d');
    this.tip = this.root.querySelector('#ldv-tip');
    this.rowsEl = this.root.querySelector('#ldv-rows');
    this.metaEl = this.root.querySelector('#ldv-meta');
    this.titleEl = this.root.querySelector('#ldv-terms-title');
    this.lamEl = this.root.querySelector('#ldv-lam');
    this.lamValEl = this.root.querySelector('#ldv-lamv');

    this.bind();
    this.resize();
    this.fitView();
    this.renderTerms();
    this.draw();
    this.applyStyle();

    // 首帧时父容器可能还没排完版，下一帧按真实尺寸再套一次视野，否则气泡会缩在中间一小块
    var selfFit = this;
    global.requestAnimationFrame(function () {
      if (!selfFit.userMoved) {
        selfFit.resize();
        selfFit.fitView();
        selfFit.draw();
      }
    });

    var self2 = this;
    if (global.ResizeObserver) {
      new ResizeObserver(function () {
        self2.resize();
        if (!self2.userMoved) { self2.fitView(); }
        self2.draw();
      }).observe(this.cv.parentNode);
    } else {
      global.addEventListener('resize', function () {
        self2.resize();
        if (!self2.userMoved) { self2.fitView(); }
        self2.draw();
      });
    }
  };

  // 页签栏：气泡图加上 prepare_views 算出来的补充视图，没数据就不生成这一行
  Viewer.prototype.tabsHTML = function () {
    var V = global.LDV_VIEWS || {};
    // 补充视图按 payload 里实际有的字段出页签，没算演变就不出演变页签
    var rest = V.pickKinds ? V.pickKinds(this.views) : (V.kinds || []);
    var kinds = ['bubble'].concat(rest);
    var field = (V.label && V.label[this.lang]) || {};
    return '  <nav class="ldv-tabs">' + kinds.map(function (k) {
      return '<button data-tab="' + k + '"' + (k === this.tab ? ' class="on"' : '') + '>' +
             (field[k] || k) + '</button>';
    }, this).join('') + '</nav>';
  };

  // 词云形状也走插件式的表，插件没给就只留圆形
  Viewer.prototype.shapeOptions = function () {
    var V = global.LDV_VIEWS || {};
    var names = V.shapeNames || ['circle'];
    var field = (V.shapeLabel && V.shapeLabel[this.lang]) || {};
    return names.map(function (n) {
      return '<option value="' + n + '"' + (n === this.shapeName ? ' selected' : '') + '>' +
             (field[n] || n) + '</option>';
    }, this).join('');
  };

  // 共现视角的选项：每个主题一条子网，末尾一条全局桥接
  Viewer.prototype.netOptions = function () {
    var t = I18N[this.lang];
    var nw = this.views && this.views.network;
    var n = nw && nw.topics ? nw.topics.length : 0;
    var cur = this.netSel == null ? '0' : String(this.netSel);
    var out = [];
    for (var i = 0; i < n; i++) {
      out.push('<option value="' + i + '"' + (cur === String(i) ? ' selected' : '') + '>' +
               t.netTopic + (i + 1) + '</option>');
    }
    out.push('<option value="g"' + (cur === 'g' ? ' selected' : '') + '>' + t.netAll + '</option>');
    return out.join('');
  };

  Viewer.prototype.switchTab = function (kind) {
    this.tab = kind;
    var box = this.root.querySelector('.ldv');
    if (box) {
      box.classList.toggle('v-other', kind !== 'bubble');
      box.classList.toggle('v-cloud', kind === 'cloud');
      box.classList.toggle('v-network', kind === 'network');
    }
    this.root.querySelectorAll('.ldv-tabs button').forEach(function (b) {
      b.classList.toggle('on', b.getAttribute('data-tab') === kind);
    });
    this.hover = -1;
    this.hoverLegend = -1;
    this.selRect = null;
    this.vHover = null;
    this.vSel = null;
    if (this.boxMode) { this.toggleBox(); }
    this.hideTip();
    this.applyHead();
    this.renderTerms();
    // 每张图各自铺满画布：切页签按当前容器重算尺寸，并把上一张图的缩放手势清掉，
    // 否则气泡图让给词表的那点宽度会被带到后面几张图上，右侧留一条空白
    this.userMoved = false;
    this.resize();
    if (kind === 'bubble') { this.fitView(); }
    this.draw();
  };

  // 页头与页脚跟着页签换，气泡图的文案只属于气泡图
  Viewer.prototype.applyHead = function () {
    var t = I18N[this.lang];
    var V = global.LDV_VIEWS;
    var h = (V && V.head) ? V.head(this.tab, this.lang, this.views) : null;
    if (!h) { h = { title: t.title, subtitle: t.subtitle, caption: t.caption }; }
    var self = this;
    var put = function (key, val) {
      var el = self.root.querySelector('[data-key="' + key + '"]');
      if (el && val && !self.dirty[key]) { el.textContent = val; }
    };
    put('title', h.title);
    put('subtitle', h.subtitle);
    put('caption', h.caption);
    // CSV 按钮在每张图都保留，点下去导的是当前这张图自己的数据；
    // 搜索框只筛气泡页签的词表，别的页签仍要收起
    var search = self.root.querySelector('#ldv-search');
    if (search) { search.style.display = this.tab === 'bubble' ? '' : 'none'; }
    // 操作提示也跟着图走，后面几张图没有气泡可拖，留着气泡的说法就是串
    var hint = self.root.querySelector('[data-i18n="legendHint"]');
    if (hint) {
      var drag = this.tab === 'bubble' || this.tab === 'docmap';
      hint.textContent = drag ? t.legendHint : t.legendHintPlot;
    }
    // 切语言后视角选项要换文字，选中态沿用当前视角
    var nSel = self.root.querySelector('#ldv-net');
    if (nSel) { nSel.innerHTML = this.netOptions(); }
  };

  // 补充视图共用一套缩放平移：世界坐标就是画布坐标，k=1、t=0 时与原图重合
  Viewer.prototype.vstate = function () {
    if (!this.vbox[this.tab]) { this.vbox[this.tab] = { k: 1, tx: 0, ty: 0 }; }
    return this.vbox[this.tab];
  };

  // 非气泡页签整张画布交给 LDV_VIEWS，图例、橡皮筋、气泡都不画
  Viewer.prototype.drawView = function () {
    var ctx = this.ctx;
    var st = this.vstate();
    ctx.globalAlpha = 1;
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.fillStyle = this.S.pageBg;
    ctx.fillRect(0, 0, this.w, this.h);
    var V = global.LDV_VIEWS;
    ctx.save();
    ctx.translate(st.tx, st.ty);
    ctx.scale(st.k, st.k);
    if (V && V.render) { V.render(this, this.tab); }
    ctx.restore();
    ctx.globalAlpha = 1;
  };

  Viewer.prototype.bindTabs = function () {
    var self = this;
    var tabs = this.root.querySelector('.ldv-tabs');
    if (!tabs) { return; }
    tabs.addEventListener('click', function (e) {
      var b = e.target.closest('button');
      if (b) { self.switchTab(b.getAttribute('data-tab')); }
    });
  };

  // 补充视图的命中检测：画布坐标先按当前缩放平移反变换回图坐标，
  // 几何数据由 LDV_VIEWS 在绘制时登记，主查看器不解析任何图元坐标
  Viewer.prototype.viewHitAt = function (sx, sy) {
    var V = global.LDV_VIEWS;
    if (!V || !V.hitAt || !this.views) { return null; }
    var st = this.vstate();
    var p = { x: (sx - st.tx) / st.k, y: (sy - st.ty) / st.k };
    return V.hitAt(this, p.x, p.y);
  };

  Viewer.prototype.showViewTip = function (sx, sy, html) {
    this.tip.innerHTML = html;
    this.tip.style.display = 'block';
    var rect = this.cv.getBoundingClientRect();
    var x = rect.left + sx + 14;
    var y = rect.top + sy + 14;
    this.tip.style.left = Math.min(x, global.innerWidth - 240) + 'px';
    this.tip.style.top = y + 'px';
  };

  // 补充视图的缩放：绕指针缩放，坐标直接是画布像素，不经过 unit
  Viewer.prototype.zoomViewAt = function (sx, sy, f) {
    var st = this.vstate();
    var k1 = clamp(st.k * f, 0.2, 24);
    var s = k1 / st.k;
    st.tx = sx - (sx - st.tx) * s;
    st.ty = sy - (sy - st.ty) * s;
    st.k = k1;
    this.draw();
  };

  // 补充视图的框选：把框里的内容按同一比例放大到铺满画布，选中区域就是一张要 resize 的截图
  Viewer.prototype.zoomViewRect = function (rect) {
    var st = this.vstate();
    var x0 = Math.min(rect.x0, rect.x1), x1 = Math.max(rect.x0, rect.x1);
    var y0 = Math.min(rect.y0, rect.y1), y1 = Math.max(rect.y0, rect.y1);
    if (x1 - x0 < 8 || y1 - y0 < 8) { return; }
    // 与气泡图同一口径：把选区在较短的一轴补到画布宽高比，再用同一个倍数放大，
    // 横竖同比不拉伸，画布填满，选区本身也不会被裁
    var aspect = this.w / Math.max(this.h, 1);
    var cw = x1 - x0, chh = y1 - y0;
    if (cw / chh < aspect) { cw = chh * aspect; } else { chh = cw / aspect; }
    var s = this.w / Math.max(cw, 1e-6);
    var k2 = clamp(st.k * s, 0.2, 24);
    var f = k2 / st.k;
    // 让框心落到画布中心：先按倍数推平移，再把框心那一点挪到中心
    var cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    st.tx = this.w / 2 - (cx - st.tx) * f;
    st.ty = this.h / 2 - (cy - st.ty) * f;
    st.k = k2;
    this.draw();
  };

  Viewer.prototype.bind = function () {
    var self = this;

    this.bindTabs();

    this.root.querySelector('.ldv-bar').addEventListener('click', function (e) {
      var b = e.target.closest('button');
      if (!b) return;
      var act = b.getAttribute('data-act');
      if (act === 'zin') self.zoomBy(1.35);
      if (act === 'zout') self.zoomBy(1 / 1.35);
      if (act === 'reset') {
        if (self.tab !== 'bubble') {
          // 补充视图的复位只清当前页签的缩放平移，气泡的视角留着
          self.vbox[self.tab] = { k: 1, tx: 0, ty: 0 };
          self.draw();
          return;
        }
        self.userMoved = false;
        self.proportional = false;
        self.resize();
        self.fitView();
        self.draw();
      }
      if (act === 'png') self.exportPNG();
      if (act === 'csv') self.exportCSV();
      if (act === 'font') self.cycleFont();
      if (act === 'lang') self.toggleLang();
      if (act === 'box') self.toggleBox();
    });

    // 风格与配色是两张独立的表，换风格不动配色，换配色不动版式
    var styleSel = this.root.querySelector('#ldv-style');
    if (styleSel) {
      styleSel.addEventListener('change', function (e) {
        self.styleName = e.target.value;
        self.applyStyle();
      });
    }
    var themeSel = this.root.querySelector('#ldv-theme');
    if (themeSel) {
      themeSel.addEventListener('change', function (e) {
        self.themeName = e.target.value;
        self.applyStyle();
      });
    }
    // 词云形状只影响词云页签，其它页签不用这个下拉框
    var shapeSel = this.root.querySelector('#ldv-shape');
    if (shapeSel) {
      shapeSel.addEventListener('change', function (e) {
        self.shapeName = e.target.value;
        self.draw();
      });
    }
    // 共现视角只在共现页签出现，切主题不必重算，绘制时换一份子网即可
    var netSel = this.root.querySelector('#ldv-net');
    if (netSel) {
      netSel.addEventListener('change', function (e) {
        self.netSel = e.target.value;
        // 换了一份子网，节点下标全变，旧的选中与悬停项不能沿用
        self.vSel = null;
        self.vHover = null;
        self.hideTip();
        self.draw();
      });
    }

    this.root.querySelector('#ldv-search').addEventListener('input', function (e) {
      self.searchText = e.target.value.trim().toLowerCase();
      self.renderTerms();
    });

    this.lamEl.addEventListener('input', function (e) {
      self.lam = parseFloat(e.target.value);
      self.lamValEl.textContent = self.lam.toFixed(2);
      // 地图上的短标签和右栏用的是同一条相关度式子，拖动时两边一起换词
      self.refreshTopTerms();
      self.renderTerms();
      self.draw();
    });

    // 编辑标题与图注后记下来，切语言时不再覆盖用户改动
    this.root.querySelectorAll('[contenteditable]').forEach(function (el) {
      el.addEventListener('input', function () {
        self.dirty[el.getAttribute('data-key')] = el.textContent;
      });
    });

    var dragging = null;
    this.cv.addEventListener('pointerdown', function (e) {
      self.cv.setPointerCapture(e.pointerId);
      // 补充视图只做平移与框选，没有可拖的点，也没有图例
      if (self.tab !== 'bubble') {
        if (self.boxMode || e.shiftKey) {
          dragging = { mode: 'vbox', x: e.offsetX, y: e.offsetY };
          self.selRect = { x0: e.offsetX, y0: e.offsetY, x1: e.offsetX, y1: e.offsetY };
        } else {
          dragging = { mode: 'vpan', x: e.offsetX, y: e.offsetY,
                       sx: e.offsetX, sy: e.offsetY };
        }
        return;
      }
      // 框选优先于平移与拖点，按住 Shift 也能临时拉框，不必先切模式
      if (self.boxMode || e.shiftKey) {
        dragging = { mode: 'box', x: e.offsetX, y: e.offsetY };
        self.selRect = { x0: e.offsetX, y0: e.offsetY, x1: e.offsetX, y1: e.offsetY };
        return;
      }
      var lg = self.legendHit(e.offsetX, e.offsetY);
      if (lg >= 0) {
        dragging = { mode: 'legend', hit: lg, x: e.offsetX, y: e.offsetY };
        return;
      }
      var p = self.toWorld(e.offsetX, e.offsetY);
      var hit = self.hitTest(e.offsetX, e.offsetY);
      dragging = { mode: hit >= 0 ? 'node' : 'pan', hit: hit, x: e.offsetX, y: e.offsetY, w: p };
    });

    this.cv.addEventListener('pointermove', function (e) {
      if (self.tab !== 'bubble') {
        if (!dragging) {
          var vh = self.viewHitAt(e.offsetX, e.offsetY);
          var vkey = vh ? vh.key : null;
          if (vkey !== self.vHover) {
            self.vHover = vkey;
            self.draw();
          }
          self.cv.style.cursor = self.boxMode ? 'crosshair' : (vh ? 'pointer' : 'move');
          if (vh) { self.showViewTip(e.offsetX, e.offsetY, vh.html); } else { self.hideTip(); }
          return;
        }
        if (dragging.mode === 'vbox') {
          self.selRect = { x0: dragging.x, y0: dragging.y, x1: e.offsetX, y1: e.offsetY };
          self.draw();
          return;
        }
        var st = self.vstate();
        self.hideTip();
        st.tx += e.offsetX - dragging.x;
        st.ty += e.offsetY - dragging.y;
        dragging.x = e.offsetX;
        dragging.y = e.offsetY;
        self.draw();
        return;
      }
      if (!dragging) {
        var lg = self.legendHit(e.offsetX, e.offsetY);
        var hit = self.hitTest(e.offsetX, e.offsetY);
        if (lg !== self.hoverLegend || hit !== self.hover) {
          self.hoverLegend = lg;
          self.hover = hit;
          self.draw();
        }
        self.cv.style.cursor = self.boxMode ? 'crosshair' : (lg >= 0 ? 'pointer' : (hit >= 0 ? 'grab' : 'move'));
        self.showTip(e.offsetX, e.offsetY, hit);
        return;
      }
      if (dragging.mode === 'box') {
        self.selRect = { x0: dragging.x, y0: dragging.y, x1: e.offsetX, y1: e.offsetY };
        self.hideTip();
        self.draw();
        return;
      }
      if (dragging.mode === 'legend') { return; }
      self.userMoved = true;
      if (dragging.mode === 'pan') {
        self.view.tx += e.offsetX - dragging.x;
        self.view.ty += e.offsetY - dragging.y;
        dragging.x = e.offsetX; dragging.y = e.offsetY;
        self.draw();
      } else {
        var w = self.toWorld(e.offsetX, e.offsetY);
        var node = self.world[dragging.hit];
        node.x = dragging.w.x + (w.x - dragging.w.x);
        node.y = dragging.w.y + (w.y - dragging.w.y);
        dragging.w = w;
        self.draw();
      }
    });

    this.cv.addEventListener('pointerup', function (e) {
      if (self.tab !== 'bubble') {
        if (dragging && dragging.mode === 'vbox') {
          var vr = self.selRect;
          self.selRect = null;
          dragging = null;
          if (vr && Math.abs(vr.x1 - vr.x0) > 8 && Math.abs(vr.y1 - vr.y0) > 8) {
            self.zoomViewRect(vr);
            if (self.boxMode) { self.toggleBox(); }
          } else {
            self.draw();
          }
          return;
        }
        // 拖动不足几像素当作点击：选中当前项，再点一次取消；背景点击清空
        if (dragging && dragging.mode === 'vpan' &&
            Math.abs(e.offsetX - dragging.sx) < 4 && Math.abs(e.offsetY - dragging.sy) < 4) {
          var vhit = self.viewHitAt(e.offsetX, e.offsetY);
          var vk = vhit ? vhit.key : null;
          self.vSel = (vk && self.vSel === vk) ? null : vk;
          dragging = null;
          self.draw();
          if (vhit) {
            self.showViewTip(e.offsetX, e.offsetY, vhit.html);
          } else {
            self.hideTip();
          }
          return;
        }
        dragging = null;
        return;
      }
      if (dragging && dragging.mode === 'box') {
        var r = self.selRect;
        self.selRect = null;
        dragging = null;
        if (r && Math.abs(r.x1 - r.x0) > 8 && Math.abs(r.y1 - r.y0) > 8) {
          self.zoomToRect(r);
          // 一次框选就够用，放大后自动退出框选，把左键还给平移和拖点
          if (self.boxMode) { self.toggleBox(); }
        } else {
          self.draw();
        }
        self.hideTip();
        return;
      }
      if (dragging && dragging.mode === 'legend') {
        self.select(self.selected === dragging.hit ? -1 : dragging.hit);
      } else if (dragging && dragging.mode === 'node' && Math.abs(e.offsetX - dragging.x) < 3) {
        self.select(dragging.hit);
      } else if (dragging && dragging.mode === 'pan' &&
                 Math.abs(e.offsetX - dragging.x) < 3) {
        self.select(-1);
      }
      dragging = null;
      self.hideTip();
    });

    this.cv.addEventListener('pointerleave', function () {
      self.hideTip();
      if (self.tab !== 'bubble') {
        if (self.vHover) {
          self.vHover = null;
          self.draw();
        }
        return;
      }
      if (self.hover !== -1 || self.hoverLegend !== -1) {
        self.hover = -1;
        self.hoverLegend = -1;
        self.draw();
      }
    });

    this.cv.addEventListener('wheel', function (e) {
      e.preventDefault();
      var factor = Math.exp(-e.deltaY * 0.0015);
      if (self.tab !== 'bubble') {
        self.zoomViewAt(e.offsetX, e.offsetY, factor);
        return;
      }
      self.zoomAt(e.offsetX, e.offsetY, factor);
    }, { passive: false });

    this.cv.addEventListener('dblclick', function (e) {
      if (self.tab !== 'bubble') {
        self.zoomViewAt(e.offsetX, e.offsetY, 2);
        return;
      }
      var hit = self.hitTest(e.offsetX, e.offsetY);
      if (hit >= 0) {
        self.userMoved = true;
        self.view.k = 3;
        self.view.tx = self.cv.clientWidth / 2 - self.world[hit].x * 3 * self.unit;
        self.view.ty = self.cv.clientHeight / 2 - self.world[hit].y * 3 * self.unit;
        self.select(hit);
        self.draw();
      }
    });

    global.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        if (self.tab !== 'bubble') {
          if (self.vSel) {
            self.vSel = null;
            self.draw();
          }
          self.hideTip();
          if (self.boxMode) { self.toggleBox(); }
          return;
        }
        self.select(-1);
        if (self.boxMode) { self.toggleBox(); }
      }
    });
  };

  Viewer.prototype.toggleBox = function () {
    this.boxMode = !this.boxMode;
    this.selRect = null;
    var b = this.root.querySelector('[data-act="box"]');
    if (b) { b.classList.toggle('ldv-on', this.boxMode); }
    this.cv.style.cursor = this.boxMode ? 'crosshair' : 'move';
    this.draw();
  };

  // 拉框放大：把框里那块内容等比铺满整个绘图区。两条口径：
  // 一是只用同一个 k，横竖同比，圆不会被拉成椭圆；
  // 二是目标就是用户拖出的矩形，框外的东西不进画面、框内留白也一起放大，
  //    只有圆心落在框里的气泡会连半径一起算进目标，保证选中的球不会被边框切掉半颗
  // 直接改 view 而不改 unit，缩放上下限才和滚轮共用同一套约束
  Viewer.prototype.zoomToRect = function (rect) {
    var plotH = this.h - (this.legendH || 0);
    var x0 = clamp(Math.min(rect.x0, rect.x1), 0, this.w);
    var x1 = clamp(Math.max(rect.x0, rect.x1), 0, this.w);
    var y0 = clamp(Math.min(rect.y0, rect.y1), 0, plotH);
    var y1 = clamp(Math.max(rect.y0, rect.y1), 0, plotH);
    if (x1 - x0 < 8 || y1 - y0 < 8) { this.draw(); return; }

    var bx0 = x0, bx1 = x1, by0 = y0, by1 = y1;
    for (var i = 0; i < this.world.length; i++) {
      var q = this.toScreen(this.world[i].x, this.world[i].y);
      // 圆心在框内的气泡算选中，整颗球都要留下；只压到边的那些不参与，
      // 否则随手框住一颗大球的边缘，整个视野会被那颗球带偏
      if (q.x < x0 || q.x > x1 || q.y < y0 || q.y > y1) { continue; }
      var rr = this.radius(i);
      bx0 = Math.min(bx0, q.x - rr);
      bx1 = Math.max(bx1, q.x + rr);
      by0 = Math.min(by0, q.y - rr);
      by1 = Math.max(by1, q.y + rr);
    }
    // 目标外观和画布对齐：把目标矩形在较短的一轴往两边补到画布宽高比。
    // 补完以后 min 与 max 相等，画布被填满、选中内容也不会被裁，代价只是较松那轴多看到一点
    var aspect = this.w / Math.max(plotH, 1);
    var cx0 = (bx0 + bx1) / 2, cy0 = (by0 + by1) / 2;
    var bw = Math.max(bx1 - bx0, 1e-6), bh = Math.max(by1 - by0, 1e-6);
    if (bw / bh < aspect) {
      bw = bh * aspect;
    } else {
      bh = bw / aspect;
    }
    var s = clamp(this.w / bw, 0.25, 40);
    var cx = cx0, cy = cy0;
    this.view.tx = this.w / 2 - (cx - this.view.tx) * s;
    this.view.ty = plotH / 2 - (cy - this.view.ty) * s;
    this.view.k = clamp(this.view.k * s, 0.25, 40);
    // 框选是给人看局部的，按 resize 的口径整体放大，气泡、文字、间距一起同比长
    this.proportional = true;
    this.userMoved = true;
    this.draw();
  };

  Viewer.prototype.resize = function () {
    var dpr = global.devicePixelRatio || 1;
    var w = this.cv.parentNode.clientWidth || 800;
    var h = this.cv.parentNode.clientHeight || 520;
    this.cv.width = Math.round(w * dpr);
    this.cv.height = Math.round(h * dpr);
    this.cv.style.width = w + 'px';
    this.cv.style.height = h + 'px';
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = w;
    this.h = h;
    this.L = this.legendLayout();
    this.legendH = this.L.height;
  };

  // 图例画在画布底部，这样导出 PNG 时图例跟着一起出去，不会只导出一张没有图例的散点
  // 色点半径、文字起点、块宽、行高全部按同一个 s 缩放，否则导出抬档后圆点先撑出块宽，
  // 占比数字就骑到下一个主题的色点上
  Viewer.prototype.legendLayout = function () {
    var s = Math.min(this.fontScale, 1.6);
    var pad = 14, gap = 8 * s;
    var rowH = 27 * s;
    var maxRows = this.exportMode ? 5 : 4;
    var order = this.world.map(function (p, i) { return i; });
    var self = this;
    order.sort(function (a, b) { return self.freq[b] - self.freq[a]; });
    this.ctx.font = this.fnt('400', 11);
    var labelW = this.ctx.measureText(I18N[this.lang].legendTitle).width + 12;
    this.ctx.font = this.fnt('600', 12);
    var chips = [];
    var x = pad + labelW, row = 0;
    var maxX = this.w - pad;
    for (var n = 0; n < order.length; n++) {
      var i = order[n];
      var text = this.topics[i] + '  ' + this.shareOf(i).toFixed(1) + '%';
      var cw = 26 * s + this.ctx.measureText(text).width;
      // 字号放大后一行装不下就换行，最多几行，超出才舍弃，避免大字号只剩两三个主题
      while (x + cw > maxX && row < maxRows - 1) { row += 1; x = pad + labelW; }
      if (x + cw > maxX) { break; }
      chips.push({ i: i, x: x, y: row * rowH, w: cw, h: rowH - 5 * s, text: text });
      x += cw + gap;
    }
    return { chips: chips, height: (row + 1) * rowH + 10 * s, labelW: labelW };
  };

  Viewer.prototype.drawLegend = function () {
    var L = this.L;
    if (!L) return;
    var ctx = this.ctx;
    var s = Math.min(this.fontScale, 1.6);
    var top = this.h - L.height;
    ctx.fillStyle = this.S.legendBg;
    ctx.fillRect(0, top, this.w, L.height);
    ctx.strokeStyle = this.S.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, top + 0.5);
    ctx.lineTo(this.w, top + 0.5);
    ctx.stroke();

    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    var padTop = 8 * s;
    // 图例左端先写一行口径，说明色块是主题号加占比
    ctx.fillStyle = this.S.muted;
    ctx.font = this.fnt('400', 11);
    ctx.fillText(I18N[this.lang].legendTitle, 14, top + padTop + (L.chips.length ? L.chips[0].h / 2 : 10));
    ctx.font = this.fnt('600', 12);
    for (var n = 0; n < L.chips.length; n++) {
      var c = L.chips[n];
      var y = top + padTop + c.y;
      var on = this.selected === c.i;
      if (on || this.hoverLegend === c.i) {
        ctx.fillStyle = on ? this.S.hl : this.S.hl2;
        this.roundRect(c.x - 5 * s, y, c.w + 6 * s, c.h, 6 * s);
        ctx.fill();
      }
      // 图例色块跟气泡画法保持一致，空心风格在缩略图上也是空心圈
      var cr = 5 * s;
      ctx.beginPath();
      ctx.arc(c.x + 6 * s, y + c.h / 2, cr, 0, Math.PI * 2);
      if (this.S.bubble === 'hollow') {
        ctx.fillStyle = this.mix(this.palette[c.i], 0.86);
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = this.palette[c.i];
        ctx.stroke();
      } else {
        ctx.fillStyle = this.palette[c.i];
        ctx.fill();
      }
      ctx.fillStyle = this.S.legendInk;
      ctx.fillText(c.text, c.x + 14 * s, y + c.h / 2 + 0.5);
    }
  };

  Viewer.prototype.roundRect = function (x, y, w, h, r) {
    var ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  };

  Viewer.prototype.legendHit = function (sx, sy) {
    var L = this.L;
    if (!L) return -1;
    var top = this.h - L.height;
    var s = Math.min(this.fontScale, 1.6);
    var padTop = 8 * s;
    if (sy < top) return -1;
    for (var n = 0; n < L.chips.length; n++) {
      var c = L.chips[n];
      if (sx >= c.x - 5 && sx <= c.x + c.w && sy >= top + padTop + c.y &&
          sy <= top + padTop + c.y + c.h) {
        return c.i;
      }
    }
    return -1;
  };

  Viewer.prototype.bounds = function () {
    var xs = this.world.map(function (p) { return p.x; });
    var ys = this.world.map(function (p) { return p.y; });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    var padx = (x1 - x0) * 0.06 || 1;
    var pady = (y1 - y0) * 0.06 || 1;
    return { x0: x0 - padx, x1: x1 + padx, y0: y0 - pady, y1: y1 + pady };
  };

  Viewer.prototype.fitView = function () {
    var b = this.bounds();
    var w = this.w || 800;
    var h = this.h || 520;
    var lh = this.legendH || 0;
    // 最大半径的那颗气泡必须完整落在画布里，否则边缘会被切掉一半
    var rMax = 0;
    for (var i = 0; i < this.world.length; i++) {
      rMax = Math.max(rMax, this.radius(i));
    }
    var m = rMax * 0.62 + 8;
    var availW = Math.max(w - 2 * m, 60);
    var availH = Math.max(h - lh - 2 * m, 60);
    var k = Math.min(availW / (b.x1 - b.x0), availH / (b.y1 - b.y0));
    this.unit = k;
    // 半径的基准尺只在自适应时定一次：窗口一改，span 会变，若半径跟着 span 走，
    // 而坐标还留在旧 unit 上，气泡就会变小一圈，看着像内容被压缩过
    this.rBase = Math.min(w, h - lh) * 0.095;
    this.view.k = 1;
    this.view.tx = m + availW / 2 - (b.x0 + b.x1) / 2 * k;
    this.view.ty = m + availH / 2 - (b.y0 + b.y1) / 2 * k;
    this.fitted = { tx: this.view.tx, ty: this.view.ty, k: 1 };
  };

  Viewer.prototype.toScreen = function (x, y) {
    var k = this.unit * this.view.k;
    return { x: x * k + this.view.tx, y: y * k + this.view.ty };
  };

  Viewer.prototype.toWorld = function (sx, sy) {
    var k = this.unit * this.view.k;
    return { x: (sx - this.view.tx) / k, y: (sy - this.view.ty) / k };
  };

  Viewer.prototype.radius = function (i) {
    var maxFreq = Math.max.apply(null, this.freq) || 1;
    var span = Math.min(this.w || 800, (this.h || 520) - (this.legendH || 0));
    var base = this.rBase || span * 0.095;
    // 气泡半径决定观感口径：框选放大时半径和间距一起同比放大，画面就是纯缩放；
    // 滚轮探索时半径按开根号长，主题挤在一起时还能把气泡分开看
    var zoom = this.proportional ? this.view.k : Math.sqrt(this.view.k);
    // 占比极小的主题按面积会缩到看不见，给一个最小可见半径，保证仍能悬停与点击
    return Math.max(base * Math.sqrt(Math.max(this.freq[i], 0) / maxFreq) * zoom, 7);
  };

  // 画布上跟着缩放走的文字与间距系数，1 表示按阻尼口径不动
  Viewer.prototype.mag = function () {
    return this.proportional ? Math.max(this.view.k, 1) : 1;
  };

  Viewer.prototype.shareOf = function (i) {
    var total = this.freq.reduce(function (a, b) { return a + (b || 0); }, 0) || 1;
    return this.freq[i] / total * 100;
  };

  Viewer.prototype.hitTest = function (sx, sy) {
    var best = -1, bestR = 0;
    if (sy > this.h - (this.legendH || 0)) { return -1; }
    for (var i = 0; i < this.world.length; i++) {
      var p = this.toScreen(this.world[i].x, this.world[i].y);
      var r = this.radius(i);
      var d2 = (p.x - sx) * (p.x - sx) + (p.y - sy) * (p.y - sy);
      if (d2 <= r * r && r > bestR) { best = i; bestR = r; }
    }
    return best;
  };

  Viewer.prototype.zoomBy = function (f) {
    this.zoomAt(this.cv.clientWidth / 2, this.cv.clientHeight / 2, f);
  };

  Viewer.prototype.zoomAt = function (sx, sy, f) {
    var k0 = this.view.k;
    var k1 = clamp(k0 * f, 0.25, 40);
    var scale = k1 / k0;
    this.view.tx = sx - (sx - this.view.tx) * scale;
    this.view.ty = sy - (sy - this.view.ty) * scale;
    this.view.k = k1;
    // 框选进来的是整体放大，滚轮继续在同一口径下推拉，不再切回半径阻尼版
    this.userMoved = true;
    this.draw();
  };

  Viewer.prototype.select = function (i) {
    this.selected = i;
    this.renderTerms();
    this.draw();
  };

  // 字号按钮循环三档，界面文字走 --ts 变量，画布文字走 fontScale，
  // 两者一起变，否则会出现侧栏字大而气泡标签字小的错位
  Viewer.prototype.cycleFont = function () {
    var STEPS = [1, 1.28, 0.8];
    this.tsIndex = (this.tsIndex + 1) % STEPS.length;
    var ts = STEPS[this.tsIndex];
    var box = this.root.querySelector('.ldv');
    if (box) { box.style.setProperty('--ts', ts); }
    this.fontScale = this.fontScaleBase * ts;
    this.resize();
    if (!this.userMoved) { this.fitView(); }
    this.renderTerms();
    this.draw();
  };

  Viewer.prototype.mix = function (hex, t) {
    var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16);
    var b = parseInt(hex.slice(5, 7), 16);
    var f = function (v) { return Math.round(v + (255 - v) * t); };
    return 'rgb(' + f(r) + ',' + f(g) + ',' + f(b) + ')';
  };

  Viewer.prototype.draw = function () {
    if (this.tab !== 'bubble' && this.views) { return this.drawView(); }
    var ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.fillStyle = this.S.pageBg;
    ctx.fillRect(0, 0, this.w, this.h);

    var plotH = this.h - (this.legendH || 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, this.w, plotH);
    ctx.clip();

    var order = this.world.map(function (p, i) { return i; });
    var self = this;
    order.sort(function (a, b) { return self.freq[b] - self.freq[a]; });

    for (var n = order.length - 1; n >= 0; n--) {
      var i = order[n];
      var p = this.toScreen(this.world[i].x, this.world[i].y);
      var r = this.radius(i);
      var dim = this.selected >= 0 && this.selected !== i;
      var base = this.palette[i];

      // 气泡外形由风格决定：渐变球、扁平色块、空心圈三种画法共用同一套半径与配色
      ctx.save();
      if (this.S.shadow && !dim) {
        ctx.shadowColor = this.S.shadow;
        ctx.shadowBlur = 12;
        ctx.shadowOffsetY = 3;
      }
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.globalAlpha = dim ? 0.20 : 1;
      if (this.S.bubble === 'flat') {
        ctx.fillStyle = dim ? this.mix(base, 0.82) : base;
        ctx.fill();
      } else if (this.S.bubble === 'hollow') {
        ctx.fillStyle = this.mix(base, dim ? 0.94 : 0.86);
        ctx.fill();
        ctx.globalAlpha = dim ? 0.35 : 1;
        ctx.lineWidth = clamp(r * 0.05, 1.5, 4);
        ctx.strokeStyle = base;
        ctx.stroke();
      } else {
        var g = ctx.createRadialGradient(p.x - r * 0.32, p.y - r * 0.38, r * 0.12,
                                         p.x, p.y, r * 1.02);
        g.addColorStop(0, this.mix(base, dim ? 0.82 : 0.42));
        g.addColorStop(1, base);
        ctx.fillStyle = g;
        ctx.fill();
      }
      ctx.restore();
      ctx.globalAlpha = 1;

      if (this.S.ring && !dim) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r - 0.5, 0, Math.PI * 2);
        ctx.lineWidth = 2;
        ctx.strokeStyle = this.S.ring;
        ctx.stroke();
      }

      if (this.selected === i) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 3 * this.mag(), 0, Math.PI * 2);
        ctx.lineWidth = 2.5 * this.mag();
        ctx.strokeStyle = this.S.labelInk;
        ctx.stroke();
      } else if (this.hover === i) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 2.5 * this.mag(), 0, Math.PI * 2);
        ctx.lineWidth = 2 * this.mag();
        ctx.strokeStyle = this.S.labelInk;
        ctx.globalAlpha = 0.42;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      if (r >= 9) {
        // 字号跟着画布缩放，但必须被半径压住，否则大字号下数字会冲出气泡
        var mg = this.mag();
        var fs = Math.min(clamp(r * 0.62, 11 * mg, 30 * mg) * this.fontScale, Math.max(10, r * 0.95));
        var showShare = r >= 26 * mg && r >= fs * 1.5;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.font = '700 ' + fs.toFixed(1) + 'px ' + this.S.font;
        var ly = showShare ? p.y - fs * 0.34 : p.y;
        // 描边光晕用圆角连接并把斜接限制压小，否则数字 3 中间那个尖角会被描出长长的横向毛刺
        ctx.lineJoin = 'round';
        ctx.miterLimit = 2;
        if (this.S.numHalo) {
          ctx.lineWidth = Math.max(2, fs * 0.14);
          ctx.strokeStyle = this.S.numHalo;
          ctx.strokeText(String(this.topics[i]), p.x, ly);
        }
        ctx.fillStyle = this.S.numInk;
        if (dim) { ctx.globalAlpha = 0.7; }
        ctx.fillText(String(this.topics[i]), p.x, ly);
        // 球够大时把占比一并写进球里，省得每次都要看图例
        if (showShare) {
          ctx.font = '600 ' + (fs * 0.62).toFixed(1) + 'px ' + this.S.font;
          if (this.S.numHalo) {
            ctx.lineWidth = Math.max(2, fs * 0.1);
            ctx.strokeStyle = this.S.numHalo;
            ctx.strokeText(this.shareOf(i).toFixed(1) + '%', p.x, p.y + fs * 0.66);
          }
          ctx.fillStyle = this.S.shareInk;
          ctx.fillText(this.shareOf(i).toFixed(1) + '%', p.x, p.y + fs * 0.66);
        }
        ctx.globalAlpha = 1;
      }

      // 气泡下挂前三个主题词，静态图里也能知道这个球讲什么。
      // 主题多的时候标签会互相压住，所以放到第二遍统一做避让，见 drawLabels
    }
    ctx.restore();

    this.drawLabels(order, plotH);
    this.drawLegend();

    // 框选中的橡皮筋画在最上层，虚线加淡填充，松手前就能看清要放大的范围
    if (this.selRect) {
      var sr = this.selRect;
      var rx = Math.min(sr.x0, sr.x1), ry = Math.min(sr.y0, sr.y1);
      var rw = Math.abs(sr.x1 - sr.x0), rh = Math.abs(sr.y1 - sr.y0);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, this.w, plotH);
      ctx.clip();
      ctx.fillStyle = 'rgba(63,111,216,0.10)';
      ctx.fillRect(rx, ry, rw, rh);
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#3f6fd8';
      ctx.strokeRect(rx + 0.5, ry + 0.5, rw, rh);
      ctx.restore();
    }
  };

  // 标签避让：候选位置依次为下、上、右、左，与任何气泡或已放好的标签相交就换下一个，
  // 四个位置都放不下就跳过。主题数少时全部显示，多时自动退化成只显示放得下的那些。
  Viewer.prototype.drawLabels = function (order, plotH) {
    var ctx = this.ctx;
    var self = this;
    var boxes = this.world.map(function (p, i) {
      var s = self.toScreen(p.x, p.y);
      return { x: s.x, y: s.y, r: self.radius(i) };
    });

    function hitsCircle(rx, ry, rw, rh, b) {
      var nx = clamp(b.x, rx, rx + rw);
      var ny = clamp(b.y, ry, ry + rh);
      var dx = nx - b.x, dy = ny - b.y;
      var g = 3 * self.mag();
      return dx * dx + dy * dy < (b.r + g) * (b.r + g);
    }
    function hitsRect(a, b) {
      return !(a.x + a.w < b.x || b.x + b.w < a.x || a.y + a.h < b.y || b.y + b.h < a.y);
    }

    // 选中的主题优先，其余按占比从大到小
    var seq = order.slice();
    if (this.selected >= 0) {
      seq = [this.selected].concat(seq.filter(function (i) { return i !== self.selected; }));
    }

    var placed = [];
    // 框选放大时标签字号与间距同比放大，否则只有气泡变大、字还那么小
    var m = this.mag();
    ctx.font = this.fnt('500', 13 * m);
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    for (var n = 0; n < seq.length; n++) {
      var i = seq[n];
      var terms = this.topTerms[i];
      if (!terms || !terms.length) { continue; }
      var text = terms.join(' · ');
      var w = ctx.measureText(text).width;
      var h = 17 * this.fontScale * m;
      var b = boxes[i];
      var g = 6 * m;
      var tries = [
        { x: b.x - w / 2, y: b.y + b.r + g },
        { x: b.x - w / 2, y: b.y - b.r - g - h },
        { x: b.x + b.r + g, y: b.y - h / 2 },
        { x: b.x - b.r - g - w, y: b.y - h / 2 }
      ];
      var spot = null;
      for (var k = 0; k < tries.length; k++) {
        var rect = { x: tries[k].x, y: tries[k].y, w: w, h: h };
        if (rect.x < 4 || rect.x + rect.w > this.w - 4) { continue; }
        if (rect.y < 4 || rect.y + rect.h > plotH - 4) { continue; }
        var bad = false;
        for (var bi = 0; bi < boxes.length && !bad; bi++) {
          if (hitsCircle(rect.x, rect.y, rect.w, rect.h, boxes[bi])) { bad = true; }
        }
        for (var q = 0; q < placed.length && !bad; q++) {
          if (hitsRect(rect, placed[q])) { bad = true; }
        }
        if (!bad) { spot = rect; break; }
      }
      if (!spot) { continue; }
      placed.push(spot);
      var ty = spot.y + spot.h / 2;
      if (this.S.labelChip) {
        // 报告与深色风格给标签垫一块底色，压在气泡或网格上也读得清
        ctx.globalAlpha = 0.94;
        ctx.fillStyle = this.S.chipBg;
        this.roundRect(spot.x - 5 * m, spot.y + m, w + 10 * m, h - 2 * m, Math.max(3, h * 0.28));
        ctx.fill();
        ctx.globalAlpha = 1;
      } else {
        ctx.lineJoin = 'round';
        ctx.miterLimit = 2;
        ctx.lineWidth = 3.5 * m;
        ctx.strokeStyle = this.S.labelHalo;
        ctx.strokeText(text, spot.x + w / 2, ty);
      }
      ctx.fillStyle = this.selected === i ? this.S.numInk : this.S.labelInk;
      ctx.fillText(text, spot.x + w / 2, ty);
    }
  };

  // 某个主题的词按给定 λ 排好序。右栏与悬停提示共用这一份，
  // 否则悬停按载荷里的固定行序取词，拖动 λ 后两张嘴说的不是一套
  Viewer.prototype.topicRows = function (idx, lam) {
    // 复制行对象：排序与打分只属于本次调用，写回 tinfo 会让其它读取方看到上一次 λ 的 relevance
    var rows = (this.tinfo['Topic' + this.topics[idx]] || []).map(function (r) {
      return Object.assign({}, r);
    });
    // logprob 已是 ln φ，与 loglift 同处对数空间，λ 加权才有意义
    rows.forEach(function (r) {
      r.relevance = lam * r.logprob + (1 - lam) * r.loglift;
    });
    rows.sort(function (a, b) { return b.relevance - a.relevance; });
    return rows;
  };

  Viewer.prototype.rowsFor = function () {
    var lam = this.lam;
    var rows;
    if (this.selected >= 0) {
      rows = this.topicRows(this.selected, lam);
    } else {
      // 未选主题时右栏也要跟着 λ 走，否则拖动滑杆只有气泡标签在变，看着像没生效
      rows = this.globalRows(lam);
      rows.sort(function (a, b) { return b.relevance - a.relevance; });
    }
    if (this.searchText) {
      rows = rows.filter(function (r) {
        return String(r.term).toLowerCase().indexOf(this.searchText) >= 0;
      }, this);
    }
    return rows.slice(0, this.R);
  };

  Viewer.prototype.renderTerms = function () {
    var t = I18N[this.lang];
    // 非气泡页签没有词表，右栏改成这张图的读法与口径
    if (this.tab !== 'bubble') {
      var V = global.LDV_VIEWS || {};
      var lab = (V.label && V.label[this.lang]) || {};
      if (this.titleEl) { this.titleEl.textContent = lab[this.tab] || ''; }
      if (this.metaEl) { this.metaEl.textContent = V.note ? V.note(this.tab, this.lang, this.views) : ''; }
      return;
    }
    var rows = this.rowsFor();
    var self = this;
    this.titleEl.textContent = this.selected >= 0
      ? t.termsTopic.replace('{n}', this.topics[this.selected]) + ' · ' + t.shareTopic + ' ' +
        this.shareOf(this.selected).toFixed(1) + '%'
      : t.termsAll;
    if (this.metaEl) {
      // 三个分支各说各的口径：选中主题、全局按相关度、全局按主题内概率
      var line = this.selected >= 0 ? t.metaTopic
               : (this.lam < 0.995 ? t.metaAll : t.metaDefault);
      this.metaEl.textContent = line.replace('{lam}', this.lam.toFixed(2))
                                     .replace('{r}', this.R)
                                     .replace('{unit}', this.selected >= 0 ? t.unitTopic : t.unitGlobal);
    }

    if (!rows.length) {
      this.rowsEl.innerHTML = '<div class="ldv-empty">' + t.empty + '</div>';
      return;
    }
    var isTopic = this.selected >= 0;
    // 条形长度跟着排序键走，λ 怎么拖都不会出现上位短条压住下位长条；
    // 右侧数字另表本主题内概率，两个通道各管一件事
    var rels = rows.map(function (r) { return r.relevance; });
    var hiRel = Math.max.apply(null, rels);
    var loRel = Math.min.apply(null, rels);
    var relSpan = (hiRel - loRel) || 1;
    this.rowsEl.innerHTML = rows.map(function (r) {
      var pct = Math.max(2, (r.relevance - loRel) / relSpan * 100);
      var hot = r.loglift >= 0;
      var label = self.valueLabel(r, isTopic);
      // 悬停给精确值：主题行写本次打分用的概率与期望计数，全局行写语料频次，两处都不取整
      var tipLine = isTopic
        ? t.tipTopic.replace('{p}', label)
                     .replace('{c}', Number(r.freq).toFixed(2))
                     .replace('{l}', Number(r.loglift).toFixed(2))
        : t.tipGlobal.replace('{c}', Number(r.total).toFixed(2))
                       .replace('{l}', Number(r.loglift).toFixed(2));
      return '<div class="ldv-row" data-term="' + r.term + '" title="' + tipLine + '">' +
             '<span class="ldv-term">' + r.term + '</span>' +
             '<span class="ldv-track"><i class="' + (hot ? 'ldv-fill' : 'ldv-fill ldv-cold') +
             '" style="width:' + pct.toFixed(1) + '%"></i></span>' +
             '<span class="ldv-num">' + label + '</span>' +
             '</div>';
    }).join('');
  };

  Viewer.prototype.showTip = function (sx, sy, i) {
    if (i < 0) { this.hideTip(); return; }
    var t = I18N[this.lang];
    var pct = this.shareOf(i).toFixed(1);
    var top = this.topicRows(i, this.lam).slice(0, 5).map(function (r) {
      return r.term;
    }).join('、');
    this.tip.innerHTML = '<b>' + t.termsTopic.replace('{n}', this.topics[i]) + '</b>' +
                         '<div>' + t.share + ' ' + pct + '%</div>' +
                         '<div class="ldv-tipw">' + top + '</div>';
    this.tip.style.display = 'block';
    var rect = this.cv.getBoundingClientRect();
    var x = rect.left + sx + 14;
    var y = rect.top + sy + 14;
    this.tip.style.left = Math.min(x, global.innerWidth - 240) + 'px';
    this.tip.style.top = y + 'px';
  };

  Viewer.prototype.hideTip = function () {
    this.tip.style.display = 'none';
  };

  Viewer.prototype.toggleLang = function () {
    this.lang = this.lang === 'zh' ? 'en' : 'zh';
    var t = I18N[this.lang];
    var self = this;
    this.root.querySelectorAll('[data-i18n]').forEach(function (el) {
      el.textContent = t[el.getAttribute('data-i18n')];
    });
    this.root.querySelectorAll('[contenteditable]').forEach(function (el) {
      var key = el.getAttribute('data-key');
      if (!self.dirty[key]) { el.textContent = t[key]; }
    });
    this.root.querySelector('.ldv-lang').textContent = t.lang;
    this.root.querySelector('#ldv-search').placeholder = t.search;
    this.root.querySelector('[data-act="zout"]').title = t.zout;
    this.root.querySelector('[data-act="zin"]').title = t.zin;
    var png = this.root.querySelector('[data-act="png"]');
    var csv = this.root.querySelector('[data-act="csv"]');
    png.textContent = t.png;
    csv.textContent = t.csv;
    var fontBtn = this.root.querySelector('[data-act="font"]');
    if (fontBtn) { fontBtn.title = t.font; }
    this.root.querySelector('.ldv-lam').firstChild.textContent = t.lam + ' ';
    // 两个下拉框的选项名来自插件，切语言时按当前语言重写文字，不能重建 select 否则会丢选中态
    var sSel = this.root.querySelector('#ldv-style');
    if (sSel) {
      Object.keys(STYLES).forEach(function (k, n) {
        if (sSel.options[n]) {
          sSel.options[n].textContent = pluginLabel(STYLES[k], this.lang, t.styleNames[k]);
        }
      }, this);
    }
    var cSel = this.root.querySelector('#ldv-theme');
    if (cSel) {
      Object.keys(PALETTES).forEach(function (k, n) {
        if (cSel.options[n]) {
          cSel.options[n].textContent = pluginLabel(PALETTES[k], this.lang, t.themeNames[k]);
        }
      }, this);
    }
    var pickLabels = [t.styleLabel, t.themeLabel, t.shapeLabel, t.netLabel];
    this.root.querySelectorAll('.ldv-pick').forEach(function (lab, n) {
      lab.firstChild.textContent = pickLabels[n] || pickLabels[0];
    });
    var shapeSel = this.root.querySelector('#ldv-shape');
    if (shapeSel) {
      shapeSel.innerHTML = this.shapeOptions();
      shapeSel.value = this.shapeName;
    }
    var resetBtn = this.root.querySelector('[data-act="reset"]');
    if (resetBtn) {
      resetBtn.title = t.reset;
      resetBtn.textContent = t.resetBtn;
    }
    var boxBtn = this.root.querySelector('[data-act="box"]');
    if (boxBtn) {
      boxBtn.title = t.boxTip;
      boxBtn.textContent = t.box;
      boxBtn.setAttribute('aria-pressed', this.boxMode ? 'true' : 'false');
    }
    var lamNote = this.root.querySelector('#ldv-lamnote');
    if (lamNote) { lamNote.textContent = t.lamNote; }
    // 页签文字也随语言换，重建一遍按钮，选中态按当前 tab 复位
    var tabs = this.root.querySelector('.ldv-tabs');
    if (tabs && this.views) {
      tabs.outerHTML = this.tabsHTML();
      this.bindTabs();
    }
    this.applyHead();
    this.renderTerms();
    this.hideTip();
    this.draw();
  };

  // 右侧数字：主题视图给该词在本主题内的概率，全局视图给语料出现次数。
  // 条形长度不跟这个值走，改跟 relevance，两个通道各管一件事。
  Viewer.prototype.rowValue = function (r, isTopic) {
    return isTopic ? Math.exp(r.logprob) * 100 : r.freq;
  };

  Viewer.prototype.valueLabel = function (r, isTopic) {
    var v = this.rowValue(r, isTopic);
    if (!isTopic) { return String(Math.round(v)); }
    // 主题内概率常常不足一个百分点，一位小数会把长尾词全部压成 0.0%
    return (v >= 1 ? v.toFixed(1) : v.toFixed(2)) + '%';
  };

  Viewer.prototype.ellipsize = function (c, text, maxW) {
    if (c.measureText(text).width <= maxW) { return text; }
    var s = text;
    while (s.length > 1 && c.measureText(s + '…').width > maxW) {
      s = s.slice(0, -1);
    }
    return s + '…';
  };

  Viewer.prototype.drawTermsPanel = function (c, x, y, w, h) {
    var t = I18N[this.lang];
    var rows = this.rowsFor();
    var isTopic = this.selected >= 0;
    // 右栏字号有个上限：再大就只剩两三个字加一条挤不下的短条，反而信息更少
    var k = Math.min(this.fontScale, 2.2);
    var hiRel = -Infinity, loRel = Infinity;
    for (var n = 0; n < rows.length; n++) {
      hiRel = Math.max(hiRel, rows[n].relevance);
      loRel = Math.min(loRel, rows[n].relevance);
    }
    var relSpan = (hiRel - loRel) || 1;

    c.textAlign = 'left';
    c.textBaseline = 'middle';
    c.fillStyle = this.S.legendInk;
    c.font = this.fnt('600', 14);
    var head = this.selected >= 0
      ? t.termsTopic.replace('{n}', this.topics[this.selected]) + ' · ' + t.shareTopic + ' ' +
        this.shareOf(this.selected).toFixed(1) + '%'
      : t.termsAll;
    c.fillText(this.ellipsize(c, head, w), x, y + 14 * k);

    // 表头补口径：排序用的 λ、取词上限、数字单位，否则同一张图换个 λ 就不可复现。
    // 口径行按宽度折行，宁可占两行也不要截断成看不懂的半句
    var unit = isTopic ? t.unitTopic : t.unitGlobal;
    var metaLine = isTopic ? t.metaTopic : (this.lam < 0.995 ? t.metaAll : t.metaDefault);
    var meta = metaLine.replace('{lam}', this.lam.toFixed(2))
                       .replace('{r}', this.R)
                       .replace('{unit}', unit);
    var fsMeta = 11 * k;
    c.fillStyle = this.S.muted;
    c.font = this.fntPx('400', fsMeta);
    var metaLines = [];
    var buf = '';
    for (var m = 0; m < meta.length; m++) {
      if (buf && c.measureText(buf + meta[m]).width > w - 2) {
        metaLines.push(buf);
        buf = meta[m];
      } else {
        buf += meta[m];
      }
    }
    if (buf) { metaLines.push(buf); }
    var my = y + 34 * k;
    for (var q = 0; q < metaLines.length; q++) {
      c.fillText(metaLines[q], x, my);
      my += fsMeta * 1.45;
    }

    if (!rows.length) {
      c.fillStyle = this.S.muted;
      c.font = this.fnt('400', 12);
      c.fillText(t.empty, x, my + 6 * k);
      return;
    }

    var top = my + 6 * k;
    var availH = Math.max(h - (top - y) - 6 * k, 40);
    var fsRow = 13 * k;
    var rowH = fsRow * 1.55;
    // 导出与浏览器里的侧栏保持同一版式：一栏到底，不为了字号去换列。
    // 行放不下时压行高与字号，保证 30 个词都能完整显示且互不重叠
    if (rows.length * rowH > availH) {
      rowH = availH / rows.length;
      fsRow = Math.max(rowH * 0.72, 8);
    }
    var fsNum = Math.min(12 * k, fsRow * 0.92);
    var numW = Math.max(46, w * 0.14);
    var termW = Math.max(64, w * 0.32);
    var trackW = Math.max(30, w - numW - termW - 8);
    var trackH = Math.max(6, Math.min(10, rowH * 0.3));
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var cy = top + i * rowH + rowH / 2;
      c.font = this.fntPx('500', fsRow);
      c.fillStyle = this.S.legendInk;
      c.textAlign = 'left';
      c.fillText(this.ellipsize(c, r.term, termW), x, cy);

      var tx = x + termW + 6;
      c.fillStyle = this.S.track;
      c.fillRect(tx, cy - trackH / 2, trackW, trackH);
      var frac = Math.max((r.relevance - loRel) / relSpan, 0.02);
      c.fillStyle = r.loglift >= 0 ? this.S.bar : this.S.muted;
      c.fillRect(tx, cy - trackH / 2, trackW * frac, trackH);

      c.fillStyle = this.S.muted;
      c.textAlign = 'right';
      c.font = this.fntPx('400', fsNum);
      c.fillText(this.valueLabel(r, isTopic), x + w, cy);
    }
  };

  // 导出图是给文档和幻灯片用的，缩到一栏宽以后文字会被再压一次，
  // 所以导出统一在当前档位之上再放大一档，且标题、副标题、页脚也走 fontScale，
  // 否则点 A+ 只有画布里的字变，导出图的字号永远是常量
  Viewer.prototype.EXPORT_FONT_BOOST = 1.5;

  // 导出图区固定 3:2。屏幕上的画布跟着容器走，窗口一竖、侧栏一占，导出的图
  // 就成了竖长条，放进文档里两侧全空；固定比例后同一份语料换窗口尺寸导出的
  // 图完全一致，幻灯片里并排两张也不用逐张裁
  Viewer.prototype.EXPORT_MAP_W = 1200;
  Viewer.prototype.EXPORT_MAP_H = 800;

  Viewer.prototype.exportPNG = function () {
    // 词云按主题分开出图，一个主题一张，不拼成一张大图
    if (this.tab === 'cloud' && global.LDV_VIEWS && global.LDV_VIEWS.exportClouds) {
      global.LDV_VIEWS.exportClouds(this);
      return;
    }
    var t = I18N[this.lang];
    var dpr = 2;
    var pad = 28;
    var gap = 24;

    // 临时抬档重绘一次画布，让气泡里的编号、短标签、图例跟着变大。
    // 这里只重算图例布局，不调 resize：画布尺寸跟着父容器走，导出中途重排会让宽度随
    // 侧栏文字回流漂移，同一档位导出的图大小会不一样
    var keep = this.fontScale;
    var keepW = this.w;
    var keepH = this.h;
    var keepMoved = this.userMoved;
    this.fontScale = keep * this.EXPORT_FONT_BOOST;
    // 导出不出图注：置位后补充视图不再画页脚、也不再为页脚留白，图面用满整张画布
    this.exportMode = true;

    // 画布按固定图区尺寸重建，位图也按 dpr 放大，避免把屏幕上的小图放糊。
    // 改宽高会清掉 ctx 的全部状态，transform 必须重设
    this.w = this.EXPORT_MAP_W;
    this.h = this.EXPORT_MAP_H;
    this.cv.width = Math.round(this.w * dpr);
    this.cv.height = Math.round(this.h * dpr);
    this.cv.style.width = this.w + 'px';
    this.cv.style.height = this.h + 'px';
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    this.L = this.legendLayout();
    this.legendH = this.L.height;
    // 导出统一用适配视图：屏幕上的缩放与平移是对着窄画布调的，带进固定图区会偏
    this.userMoved = false;
    this.fitView();
    this.draw();

    var mapW = this.w;
    var mapH = this.h;
    // 右栏照抄浏览器侧栏的版式，一栏到底不换列；宽度按导出字号同比放大，
    // 口径行才不会被折成两行、把 30 个词压得更小
    // 补充视图没有词表，导出就只出画布那一栏
    var sideW = this.tab === 'bubble' ? 520 : 0;

    // 标题区高度按实际字号算，写死 96 像素时下调一级字号就会把副标题下沿压到气泡图下面
    var fsTitle = 15 * this.fontScale;
    var fsSub = 11 * this.fontScale;
    var yTitle = pad + fsTitle * 0.6;
    var ySub = yTitle + fsTitle * 0.5 + fsSub * 0.95;
    var headH = Math.round(ySub + fsSub * 0.85 + 18);

    var W = pad * 2 + mapW + (sideW ? gap + sideW : 0);
    // 图注与数据来源只留在页面上，不进导出图：出图只保留标题、副标题和图形本身
    var H = headH + mapH + 26;
    var cv = document.createElement('canvas');
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    var c = cv.getContext('2d');
    c.scale(dpr, dpr);
    c.fillStyle = this.S.pageBg;
    c.fillRect(0, 0, W, H);

    var titleEl = this.root.querySelector('[data-key="title"]');
    var subEl = this.root.querySelector('[data-key="subtitle"]');

    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillStyle = this.S.labelInk;
    c.font = this.fnt('700', 15);
    // 标题对齐气泡图那一栏，不对齐整张图的中心，否则大字时副标题会压到右侧词表上
    var headCx = pad + mapW / 2;
    var headMaxW = mapW - 40;
    c.fillText(this.ellipsize(c, titleEl.textContent.trim(), headMaxW), headCx, yTitle);
    c.fillStyle = this.S.muted;
    c.font = this.fnt('400', 11);
    var sub = subEl.textContent.trim();
    c.fillText(this.ellipsize(c, sub, headMaxW), headCx, ySub);

    // 左：气泡图；右：与侧栏同源、同排序的词条条形图，两边共用一套 λ 与搜索条件
    c.drawImage(this.cv, pad, headH, mapW, mapH);

    var sx = pad + mapW + gap;
    if (sideW) {
      c.fillStyle = this.S.legendBg;
      c.fillRect(sx - gap / 2, headH, sideW + gap / 2, mapH);
      c.strokeStyle = '#e6ecf5';
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(sx - gap / 2 + 0.5, headH);
      c.lineTo(sx - gap / 2 + 0.5, headH + mapH);
      c.stroke();

      this.drawTermsPanel(c, sx, headH + 10, sideW, mapH - 24);
    }

    var url = cv.toDataURL('image/png');
    var a = document.createElement('a');
    a.href = url;
    // 文件名取页面上当前这张图的标题，切到哪张图就导出哪张的名字，重名时系统自己加序号
    var exportName = (titleEl.textContent || '').trim() || t.title;
    a.download = exportName.replace(/[\\/:*?"<>|]/g, '_') + '.png';
    a.click();
    this.lastExport = { W: W, H: H, mapW: mapW, mapH: mapH, fontScale: this.fontScale };

    // 导完立刻回到屏幕尺寸与屏幕上的档位，别让页面停在被放大的状态。
    // 画布位图在导出时改成固定图区，必须按父容器重算一次，否则页面上会留着
    // 一张 1200 宽的位图被拉进窄容器里，字和气泡全变形
    this.fontScale = keep;
    this.exportMode = false;
    this.w = keepW;
    this.h = keepH;
    this.userMoved = keepMoved;
    this.resize();
    if (!keepMoved) { this.fitView(); }
    this.draw();
  };

  // 每张图导自己那张表：页签决定取哪份数据，表头与口径都写在各自的 csv_* 里
  Viewer.prototype.exportCSV = function () {
    var fn = this['csv_' + this.tab] || this.csv_bubble;
    var info = fn.call(this);
    if (info) { this.lastCsv = info; }
  };

  // 字段里带逗号、引号或换行一律裹引号，引号翻倍；只判逗号的话，
  // 词里带引号或换行会把整张表挤到一列去
  Viewer.prototype.csvRows = function (rows) {
    return rows.map(function (r) {
      return r.map(function (v) {
        var s = (v === null || v === undefined) ? '' : String(v);
        return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }).join(',');
    }).join('\n');
  };

  // 文件名跟着页面标题走，再加视图名，七张表不会互相覆盖
  Viewer.prototype.csvFile = function (suffix) {
    var el = this.root.querySelector('[data-key="title"]');
    var base = ((el && el.textContent) || '').trim() || 'pylda';
    return (base + '_' + suffix).replace(/[\\/:*?"<>|]/g, '_');
  };

  Viewer.prototype.fieldDesc = function (view, key) {
    var table = FIELD_NOTES[this.lang] || FIELD_NOTES.zh;
    return (table[view] || {})[key] || '';
  };

  // 表头按原顺序生成字段说明，主题列统一回落到 topicCol，其余动态列由动态映射指定
  Viewer.prototype.csvNotes = function (view, head, dynamic) {
    var self = this;
    return head.map(function (name) {
      var key = name;
      if (dynamic && Object.prototype.hasOwnProperty.call(dynamic, name)) {
        key = dynamic[name];
      } else if (/^T\d+$/.test(name)) {
        key = 'topicCol';
      }
      return [name, self.fieldDesc(view, key)];
    });
  };

  Viewer.prototype.saveCSV = function (suffix, rows, notes) {
    var out = rows.slice();
    if (notes && notes.length) {
      var t = I18N[this.lang] || I18N.zh;
      out.push([]);
      out.push([t.fieldHead, t.fieldMeaning]);
      for (var i = 0; i < notes.length; i++) { out.push(notes[i]); }
    }
    var blob = new Blob(['\ufeff' + this.csvRows(out)], { type: 'text/csv;charset=utf-8' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = this.csvFile(suffix) + '.csv';
    a.click();
    // 对象 URL 不撤就一直占着这份数据，连点几次等于把矩阵在内存里留几份
    global.setTimeout(function () { URL.revokeObjectURL(a.href); }, 2000);
    return { tab: this.tab, rows: Math.max(rows.length - 1, 0), file: a.download };
  };

  // 主题号在数据里从 1 起，数组下标从 0 起，这里统一换算，对不上给 -1
  // 载荷里的主题号是 'Topic3' 这种字符串，也可能是 3 这种数字，两种都要认。
  // 返回的是展示下标：this.topics 已按占比重排，下标不等于模型主题号
  Viewer.prototype.topicIndex = function (tid) {
    var num = typeof tid === 'string' ? Number(tid.replace(/^Topic/, '')) : Number(tid);
    var i = this.topics.indexOf(num);
    if (i >= 0) { return i; }
    i = num - 1;
    return (i >= 0 && i < this.topics.length) ? i : -1;
  };

  Viewer.prototype.csv_bubble = function () {
    var co = (this.views && this.views.coherence) || null;
    var per = co && co.perTopic ? co.perTopic : null;
    // prob 由 logprob 还原，直接可读；logprob 与 loglift 保留对数原件供复算
    var head = ['term', 'category', 'freq', 'total', 'prob', 'logprob', 'loglift'];
    // 在 prepare_views 里给了 coherence 就多一列，词表能同时看出这张图值不值得信
    if (per) { head.push('coherence_' + (co.measure || 'score')); }
    var rows = [head];
    var info = this.data.tinfo || {};
    var n = (info.Term || []).length;
    // Default 行是全局视图的占位，不属于任何主题，混进来会让主题行与占位行同表异口径
    var base = Math.min.apply(null, this.topics);
    for (var i = 0; i < n; i++) {
      if (info.Category[i] === 'Default') { continue; }
      var row = [info.Term[i], info.Category[i], info.Freq[i], info.Total[i],
                 Number(Math.exp(info.logprob[i]).toFixed(6)),
                 info.logprob[i], info.loglift[i]];
      if (per) {
        // 一致性分数按模型主题号索引，主题号从 base 起，减掉才是数组下标
        var ti = this.topicIndex(info.Category[i]);
        var mid = ti >= 0 ? this.topics[ti] - base : -1;
        row.push(mid >= 0 && mid < per.length ? per[mid] : '');
      }
      rows.push(row);
    }
    var dyn = {};
    if (per) { dyn[head[head.length - 1]] = 'coherence'; }
    return this.saveCSV('topic_terms', rows, this.csvNotes('bubble', head, dyn));
  };

  // 相似度：K 行 K 列宽表，首行首列是主题号，格值是 1 减 JS 散度，对角线恒为 1
  Viewer.prototype.csv_sim = function () {
    var m = (this.views.similarity || {}).sim || [];
    var ids = this.topics.map(function (t) { return 'T' + t; });
    var rows = [['topic'].concat(ids)];
    for (var i = 0; i < m.length; i++) {
      rows.push([ids[i] || ('T' + (i + 1))].concat(m[i]));
    }
    return this.saveCSV('topic_similarity', rows, this.csvNotes('sim', rows[0]));
  };

  // 聚类：一步一行，距离是原始平均连接距离，不是图上归一化后的高度。
  // 叶子小于主题数记 T 号，内部节点从主题数起编，第几步合并出就记 C几，
  // 拿这张表可以直接在 scipy 或 R 里重建同一棵树
  Viewer.prototype.csv_cluster = function () {
    var k = this.topics.length;
    var self = this;
    var name = function (v) {
      return v < k ? 'T' + self.topics[v] : 'C' + (v - k + 1);
    };
    var merges = (this.views.cluster || {}).merges || [];
    var head = ['step', 'left', 'right', 'distance', 'size', 'members'];
    var rows = [head];
    for (var i = 0; i < merges.length; i++) {
      var m = merges[i];
      var mem = (m.members || []).map(function (v) { return 'T' + self.topics[v]; });
      rows.push([m.step, name(m.left), name(m.right), m.distance, m.size, mem.join(' ')]);
    }
    return this.saveCSV('topic_cluster', rows, this.csvNotes('cluster', head));
  };

  // 文档分布：一行一篇抽样文档，K 列主题概率，后面跟着它在图上的位置
  Viewer.prototype.csv_docmap = function () {
    var dm = (this.views.docmap || {});
    var th = dm.theta || [];
    var k = th.length ? th[0].length : 0;
    var head = ['doc_index'];
    for (var j = 0; j < k; j++) {
      head.push('T' + (this.topics[j] != null ? this.topics[j] : j + 1));
    }
    head = head.concat(['dom_topic', 'confidence', 'x', 'y']);
    var rows = [head];
    var n = th.length || (dm.index ? dm.index.length : 0);
    for (var i = 0; i < n; i++) {
      var row = [dm.index ? dm.index[i] : i].concat(th[i] || []);
      var dom = dm.topic ? dm.topic[i] : null;
      row.push(dom == null ? '' : ('T' + (this.topics[dom] != null ? this.topics[dom] : dom + 1)),
               dm.conf ? dm.conf[i] : '', dm.x ? dm.x[i] : '', dm.y ? dm.y[i] : '');
      rows.push(row);
    }
    return this.saveCSV('doc_topic', rows, this.csvNotes('docmap', head));
  };

  // 演变：一行是某段的一个主题。主题号跨段不通用，认链要看 chain，
  // 同一条链在各段的编号与占比连起来就是「主题×时间段」
  // 演变图未传标签时由载荷标记占位段名，切语言后按当前语言重写，用户标签保持原样
  Viewer.prototype.flowSliceLabel = function (fl, t) {
    var s = fl && fl.slices ? fl.slices[t] : null;
    if ((fl && fl.autoSlices) || s == null) {
      return this.lang === 'en' ? 'Stage ' + (t + 1) : '第 ' + (t + 1) + ' 段';
    }
    return s;
  };

  Viewer.prototype.csv_flow = function () {
    var fl = (this.views.flow || {});
    var nodes = fl.nodes || [];
    var cloud = (this.views.cloud && this.views.cloud.topics) || [];
    var head = ['slice_index', 'slice', 'topic_id', 'chain', 'share', 'top_terms'];
    var rows = [head];
    for (var t = 0; t < nodes.length; t++) {
      for (var i = 0; i < nodes[t].length; i++) {
        var nd = nodes[t][i];
        // 节点里的主题号是段内下标，从 0 起，导出一律换成从 1 起。
        // 短标签只有分阶段训练那一档才有，单模型档没有，取词云里该主题的前两个词顶上
        var words = nd.w;
        if (!words && cloud[nd.t]) {
          words = cloud[nd.t].slice(0, 2).map(function (x) { return x.t; }).join('·');
        }
        rows.push([t, this.flowSliceLabel(fl, t),
                   'T' + (nd.t + 1), 'C' + (nd.c + 1), nd.s, words || '']);
      }
    }
    return this.saveCSV('topic_flow', rows, this.csvNotes('flow', head));
  };

  // 共现：导下拉框当前选中的那一档。边里存的是节点下标，
  // 词名与频次要回节点表取，一张边表就要能读懂，不用再配一张节点表
  Viewer.prototype.csv_network = function () {
    var nw = (this.views.network || {});
    var hasSub = !!(nw.topics && nw.topics.length);
    var sel = this.netSel == null ? (hasSub ? '0' : 'g') : this.netSel;
    if (sel !== 'g' && !hasSub) { sel = 'g'; }
    var sub, name;
    if (sel === 'g') {
      sub = nw.global || { nodes: nw.nodes || [], edges: nw.edges || [] };
      name = 'global';
    } else {
      sub = nw.topics[Number(sel)] || { nodes: [], edges: [] };
      name = 'T' + (this.topics[Number(sel)] != null ? this.topics[Number(sel)] : Number(sel) + 1);
    }
    var nodes = sub.nodes || [];
    var edges = sub.edges || [];
    var head = ['subnet', 'source', 'target', 'npmi', 'cooccur', 'mix', 'cosine',
                'cross_topic', 'source_freq', 'target_freq'];
    var rows = [head];
    for (var i = 0; i < edges.length; i++) {
      var e = edges[i];
      var a = nodes[e[0]] || {};
      var b = nodes[e[1]] || {};
      rows.push([name, a.t, b.t, e[2], e[3], e[5], e[6],
                 e[4] ? 1 : 0, a.f, b.f]);
    }
    return this.saveCSV('topic_cooccurrence', rows, this.csvNotes('network', head));
  };

  // 词云：一行一个词，权重是该词在主题内的概率，rank 从 1 起
  Viewer.prototype.csv_cloud = function () {
    var topics = (this.views.cloud && this.views.cloud.topics) || [];
    var head = ['topic_id', 'rank', 'term', 'weight'];
    var rows = [head];
    for (var t = 0; t < topics.length; t++) {
      var tid = this.topics[t] != null ? this.topics[t] : t + 1;
      for (var i = 0; i < topics[t].length; i++) {
        rows.push([tid, i + 1, topics[t][i].t, topics[t][i].w]);
      }
    }
    return this.saveCSV('topic_words', rows, this.csvNotes('cloud', head));
  };

  global.PyldaVis = {
    render: function (selector, data, opts) {
      var el = typeof selector === 'string' ? document.querySelector(selector) : selector;
      var viewer = new Viewer(el, data, opts);
      global.__ldv = viewer;
      return viewer;
    }
  };
})(window);
