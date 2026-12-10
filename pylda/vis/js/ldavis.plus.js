/* 主题气泡图查看器
 *
 * 用 canvas 绘制，不用 SVG 逐元素建 DOM，几百个主题也能一帧画完。
 * 支持缩放、平移、拖动单个气泡、悬停提示、点击选主题、中英文切换、
 * 标题与图注直接编辑、整图导出 PNG、词表导出 CSV。
 *
 * 数据来自 pylda.vis.prepare，字段沿用 pyLDAvis 的命名以便复用现有产物。
 */
(function (global) {
  'use strict';

  var I18N = {
    zh: {
      title: 'LDA 主题模型气泡图',
      subtitle: '圆面积表示主题在语料中的占比，位置由主题间 Jensen-Shannon 距离降维得到',
      caption: '注：左侧为主题地图，点击气泡查看该主题的高频词；右侧词表随 λ 变化，λ=1 只看词频，λ=0 只看独特性',
      legendSize: '面积 ∝ 主题占比',
      legendColor: '颜色区分主题',
      legendHint: '滚轮缩放，拖空白平移，拖气泡移动单点',
      termsDefault: '全部主题的高频词',
      termsTopic: '主题 {n} 的高频词',
      lam: 'λ 相关性',
      search: '搜索词',
      png: '导出 PNG',
      csv: '导出 CSV',
      reset: '复位视图',
      zin: '放大',
      zout: '缩小',
      lang: 'EN',
      share: '占比',
      freq: '词频',
      lift: '提升度',
      empty: '没有匹配的词',
      none: '未选择主题'
    },
    en: {
      title: 'LDA Topic Bubble Map',
      subtitle: 'Bubble area encodes topic prevalence; positions come from Jensen-Shannon distance reduction',
      caption: 'Note: click a bubble to inspect its top terms. The term list follows lambda; lambda=1 ranks by frequency, lambda=0 by exclusivity',
      legendSize: 'area ∝ prevalence',
      legendColor: 'colour = topic',
      legendHint: 'wheel to zoom, drag canvas to pan, drag a bubble to move it',
      termsDefault: 'Top terms across all topics',
      termsTopic: 'Top terms of topic {n}',
      lam: 'lambda relevance',
      search: 'search terms',
      png: 'Export PNG',
      csv: 'Export CSV',
      reset: 'Reset view',
      zin: 'Zoom in',
      zout: 'Zoom out',
      lang: '中文',
      share: 'share',
      freq: 'freq',
      lift: 'lift',
      empty: 'no matching term',
      none: 'no topic selected'
    }
  };

  var PALETTE = ['#3f6fd8', '#e0663c', '#2f9e8f', '#9b59b6', '#d4a017',
                 '#5b8c3e', '#c0392b', '#2b7bba', '#8e6bbf', '#c76b1f'];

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
    this.selected = -1;
    this.hover = -1;
    this.view = { k: 1, tx: 0, ty: 0 };
    this.dirty = {};
    this.userMoved = false;
    this.hoverLegend = -1;

    this.palette = this.topics.map(function (t, i) { return PALETTE[i % PALETTE.length]; });

    this.build();
  }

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
    rows.forEach(function (r) {
      (byCat[r.cat] = byCat[r.cat] || []).push(r);
    });
    return byCat;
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
      '    <button data-act="reset" title="' + t.reset + '">复位</button>',
      '    <span class="ldv-gap"></span>',
      '    <button data-act="png">' + t.png + '</button>',
      '    <button data-act="csv">' + t.csv + '</button>',
      '    <span class="ldv-gap"></span>',
      '    <input class="ldv-search" id="ldv-search" placeholder="' + t.search + '">',
      '    <button data-act="lang" class="ldv-lang">' + t.lang + '</button>',
      '  </div>',
      '  <main class="ldv-main">',
      '    <section class="ldv-map">',
      '      <canvas id="ldv-canvas"></canvas>',
      '      <div class="ldv-tip" id="ldv-tip"></div>',
      '    </section>',
      '    <aside class="ldv-side">',
      '      <h2 class="ldv-side-title" id="ldv-terms-title">' + t.termsDefault + '</h2>',
      '      <div class="ldv-terms" id="ldv-rows"></div>',
      '      <label class="ldv-lam">' + t.lam + ' <b id="ldv-lamv">1.00</b>',
      '        <input type="range" id="ldv-lam" min="0" max="1" step="' + this.lamStep + '" value="1">',
      '      </label>',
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
    this.titleEl = this.root.querySelector('#ldv-terms-title');
    this.lamEl = this.root.querySelector('#ldv-lam');
    this.lamValEl = this.root.querySelector('#ldv-lamv');

    this.bind();
    this.resize();
    this.fitView();
    this.renderTerms();
    this.draw();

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

  Viewer.prototype.bind = function () {
    var self = this;

    this.root.querySelector('.ldv-bar').addEventListener('click', function (e) {
      var b = e.target.closest('button');
      if (!b) return;
      var act = b.getAttribute('data-act');
      if (act === 'zin') self.zoomBy(1.35);
      if (act === 'zout') self.zoomBy(1 / 1.35);
      if (act === 'reset') { self.userMoved = false; self.resize(); self.fitView(); self.draw(); }
      if (act === 'png') self.exportPNG();
      if (act === 'csv') self.exportCSV();
      if (act === 'lang') self.toggleLang();
    });

    this.root.querySelector('#ldv-search').addEventListener('input', function (e) {
      self.searchText = e.target.value.trim().toLowerCase();
      self.renderTerms();
    });

    this.lamEl.addEventListener('input', function (e) {
      self.lam = parseFloat(e.target.value);
      self.lamValEl.textContent = self.lam.toFixed(2);
      self.renderTerms();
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
      if (!dragging) {
        var lg = self.legendHit(e.offsetX, e.offsetY);
        var hit = self.hitTest(e.offsetX, e.offsetY);
        if (lg !== self.hoverLegend || hit !== self.hover) {
          self.hoverLegend = lg;
          self.hover = hit;
          self.draw();
        }
        self.cv.style.cursor = lg >= 0 ? 'pointer' : (hit >= 0 ? 'grab' : 'move');
        self.showTip(e.offsetX, e.offsetY, hit);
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
      if (self.hover !== -1 || self.hoverLegend !== -1) {
        self.hover = -1;
        self.hoverLegend = -1;
        self.draw();
      }
    });

    this.cv.addEventListener('wheel', function (e) {
      e.preventDefault();
      var factor = Math.exp(-e.deltaY * 0.0015);
      self.zoomAt(e.offsetX, e.offsetY, factor);
    }, { passive: false });

    this.cv.addEventListener('dblclick', function (e) {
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
      if (e.key === 'Escape') { self.select(-1); }
    });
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
  Viewer.prototype.legendLayout = function () {
    var pad = 14, gap = 8, rowH = 24;
    var order = this.world.map(function (p, i) { return i; });
    var self = this;
    order.sort(function (a, b) { return self.freq[b] - self.freq[a]; });
    this.ctx.font = '600 12px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
    var chips = [];
    var x = pad, row = 0;
    var maxX = this.w - pad;
    for (var n = 0; n < order.length; n++) {
      var i = order[n];
      var text = this.topics[i] + '  ' + this.shareOf(i).toFixed(1) + '%';
      var cw = 16 + this.ctx.measureText(text).width + 12;
      if (x + cw > maxX && row === 0) { row = 1; x = pad; }
      if (x + cw > maxX) { break; }
      chips.push({ i: i, x: x, y: row * rowH, w: cw, h: rowH - 5, text: text });
      x += cw + gap;
    }
    return { chips: chips, height: (row + 1) * rowH + 12 };
  };

  Viewer.prototype.drawLegend = function () {
    var L = this.L;
    if (!L) return;
    var ctx = this.ctx;
    var top = this.h - L.height;
    ctx.fillStyle = '#fbfcfe';
    ctx.fillRect(0, top, this.w, L.height);
    ctx.strokeStyle = '#e6ecf5';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, top + 0.5);
    ctx.lineTo(this.w, top + 0.5);
    ctx.stroke();

    ctx.font = '600 12px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (var n = 0; n < L.chips.length; n++) {
      var c = L.chips[n];
      var y = top + 10 + c.y;
      var on = this.selected === c.i;
      if (on || this.hoverLegend === c.i) {
        ctx.fillStyle = on ? 'rgba(63,111,216,0.12)' : 'rgba(18,36,61,0.05)';
        this.roundRect(c.x - 5, y, c.w + 4, c.h, 6);
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(c.x + 4, y + c.h / 2, 5, 0, Math.PI * 2);
      ctx.fillStyle = this.palette[c.i];
      ctx.fill();
      ctx.fillStyle = '#334158';
      ctx.fillText(c.text, c.x + 14, y + c.h / 2 + 0.5);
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
    if (sy < top) return -1;
    for (var n = 0; n < L.chips.length; n++) {
      var c = L.chips[n];
      if (sx >= c.x - 5 && sx <= c.x + c.w && sy >= top + 10 + c.y &&
          sy <= top + 10 + c.y + c.h) {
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
    var padx = (x1 - x0) * 0.10 || 1;
    var pady = (y1 - y0) * 0.10 || 1;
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
    var m = rMax + 10;
    var availW = Math.max(w - 2 * m, 60);
    var availH = Math.max(h - lh - 2 * m, 60);
    var k = Math.min(availW / (b.x1 - b.x0), availH / (b.y1 - b.y0));
    this.unit = k;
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
    var base = span * 0.085;
    // 占比极小的主题按面积会缩到看不见，给一个最小可见半径，保证仍能悬停与点击
    return Math.max(base * Math.sqrt(Math.max(this.freq[i], 0) / maxFreq) * Math.sqrt(this.view.k), 7);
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
    this.userMoved = true;
    this.draw();
  };

  Viewer.prototype.select = function (i) {
    this.selected = i;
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
    var ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.fillStyle = '#ffffff';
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

      // 主球：径向渐变加投影，比纯色圆更有体积感
      var g = ctx.createRadialGradient(p.x - r * 0.32, p.y - r * 0.38, r * 0.12,
                                       p.x, p.y, r * 1.02);
      g.addColorStop(0, this.mix(base, dim ? 0.82 : 0.42));
      g.addColorStop(1, base);
      ctx.save();
      if (!dim) {
        ctx.shadowColor = 'rgba(18,36,61,0.20)';
        ctx.shadowBlur = 12;
        ctx.shadowOffsetY = 3;
      }
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = g;
      ctx.globalAlpha = dim ? 0.20 : 1;
      ctx.fill();
      ctx.restore();
      ctx.globalAlpha = 1;

      if (this.selected === i) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 3, 0, Math.PI * 2);
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = '#12243d';
        ctx.stroke();
      } else if (this.hover === i) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 2.5, 0, Math.PI * 2);
        ctx.lineWidth = 2;
        ctx.strokeStyle = 'rgba(18,36,61,0.42)';
        ctx.stroke();
      }

      if (r >= 9) {
        var fs = clamp(r * 0.58, 9, 24);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = dim ? 'rgba(255,255,255,0.7)' : '#ffffff';
        ctx.font = '700 ' + fs.toFixed(1) + 'px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
        var ly = (r >= 26) ? p.y - fs * 0.34 : p.y;
        ctx.fillText(String(this.topics[i]), p.x, ly);
        // 球够大时把占比一并写进球里，省得每次都要看图例
        if (r >= 26) {
          ctx.font = '500 ' + (fs * 0.62).toFixed(1) + 'px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
          ctx.fillStyle = dim ? 'rgba(255,255,255,0.6)' : 'rgba(255,255,255,0.88)';
          ctx.fillText(this.shareOf(i).toFixed(1) + '%', p.x, p.y + fs * 0.66);
        }
      }
    }
    ctx.restore();

    this.drawLegend();
  };

  Viewer.prototype.rowsFor = function () {
    var t = I18N[this.lang];
    var cat = this.selected >= 0 ? 'Topic' + this.topics[this.selected] : 'Default';
    var rows = (this.tinfo[cat] || []).slice();
    var lam = this.lam;
    rows.forEach(function (r) {
      r.relevance = lam * r.logprob + (1 - lam) * r.loglift;
    });
    rows.sort(function (a, b) { return b.relevance - a.relevance; });
    if (this.searchText) {
      rows = rows.filter(function (r) {
        return String(r.term).toLowerCase().indexOf(this.searchText) >= 0;
      }, this);
    }
    return rows.slice(0, this.R);
  };

  Viewer.prototype.renderTerms = function () {
    var t = I18N[this.lang];
    var rows = this.rowsFor();
    var self = this;
    this.titleEl.textContent = this.selected >= 0
      ? t.termsTopic.replace('{n}', this.topics[this.selected]) + ' · ' + t.share + ' ' +
        this.shareOf(this.selected).toFixed(1) + '%'
      : t.termsDefault;

    if (!rows.length) {
      this.rowsEl.innerHTML = '<div class="ldv-empty">' + t.empty + '</div>';
      return;
    }
    var maxRel = Math.max.apply(null, rows.map(function (r) { return Math.abs(r.relevance); })) || 1;
    var isTopic = this.selected >= 0;
    this.rowsEl.innerHTML = rows.map(function (r) {
      var pct = Math.max(2, Math.abs(r.relevance) / maxRel * 100);
      var hot = r.loglift >= 0;
      var label = self.valueLabel(r, isTopic);
      return '<div class="ldv-row" data-term="' + r.term + '" title="' + t.freq + ' ' +
             Math.round(r.freq) + ' / ' + t.lift + ' ' + Number(r.loglift).toFixed(2) + '">' +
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
    var top = (this.tinfo['Topic' + this.topics[i]] || []).slice(0, 5).map(function (r) {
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
    this.root.querySelector('.ldv-lam').firstChild.textContent = t.lam + ' ';
    this.renderTerms();
  };

  // 词条数值口径与侧栏一致：主题视图给该主题内的词频占比，全局视图给语料出现次数
  Viewer.prototype.valueLabel = function (r, isTopic) {
    return isTopic && r.total ? (r.freq / r.total * 100).toFixed(1) + '%'
                              : String(Math.round(r.freq));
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
    var maxRel = 0;
    for (var n = 0; n < rows.length; n++) {
      maxRel = Math.max(maxRel, Math.abs(rows[n].relevance));
    }
    maxRel = maxRel || 1;

    c.textAlign = 'left';
    c.textBaseline = 'middle';
    c.fillStyle = '#33455e';
    c.font = '600 13px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
    var head = this.selected >= 0
      ? t.termsTopic.replace('{n}', this.topics[this.selected]) + ' · ' + t.share + ' ' +
        this.shareOf(this.selected).toFixed(1) + '%'
      : t.termsDefault;
    c.fillText(this.ellipsize(c, head, w), x, y + 10);

    if (!rows.length) {
      c.fillStyle = '#8494a8';
      c.font = '400 12px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
      c.fillText(t.empty, x, y + 40);
      return;
    }

    var top = y + 30;
    var rowH = clamp((h - 44) / rows.length, 15, 27);
    var numW = 44;
    var trackW = w - numW - 96;
    var trackH = Math.max(5, Math.min(7, rowH * 0.3));
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var cy = top + i * rowH + rowH / 2;
      c.font = '500 12px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
      c.fillStyle = '#33455e';
      c.textAlign = 'left';
      c.fillText(this.ellipsize(c, r.term, 90), x, cy);

      var tx = x + 96;
      c.fillStyle = '#eef2f8';
      c.fillRect(tx, cy - trackH / 2, trackW, trackH);
      var rel = Math.max(Math.abs(r.relevance) / maxRel, 0.02);
      c.fillStyle = r.loglift >= 0 ? '#4a7bf7' : '#9aa8bd';
      c.fillRect(tx, cy - trackH / 2, trackW * rel, trackH);

      c.fillStyle = '#5b6b80';
      c.textAlign = 'right';
      c.font = '400 11px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
      c.fillText(this.valueLabel(r, isTopic), x + w, cy);
    }
  };

  Viewer.prototype.exportPNG = function () {
    var t = I18N[this.lang];
    var dpr = 2;
    var pad = 28;
    var headH = 96;
    var gap = 24;
    var sideW = 340;
    var mapW = this.w;
    var mapH = this.h;
    var W = pad * 2 + mapW + gap + sideW;
    var H = headH + mapH + 96;
    var cv = document.createElement('canvas');
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    var c = cv.getContext('2d');
    c.scale(dpr, dpr);
    c.fillStyle = '#ffffff';
    c.fillRect(0, 0, W, H);

    var titleEl = this.root.querySelector('[data-key="title"]');
    var subEl = this.root.querySelector('[data-key="subtitle"]');
    var capEl = this.root.querySelector('[data-key="caption"]');

    c.textAlign = 'center';
    c.fillStyle = '#12243d';
    c.font = '700 22px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
    c.fillText(titleEl.textContent.trim(), W / 2, pad + 22);
    c.fillStyle = '#5b6b80';
    c.font = '400 13px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
    var sub = subEl.textContent.trim();
    c.fillText(sub.length > 110 ? sub.slice(0, 110) + '…' : sub, W / 2, pad + 46);

    // 左：气泡图；右：与侧栏同源、同排序的词条条形图，两边共用一套 λ 与搜索条件
    c.drawImage(this.cv, pad, headH, mapW, mapH);

    var sx = pad + mapW + gap;
    c.fillStyle = '#fbfcfe';
    c.fillRect(sx - gap / 2, headH, sideW + gap / 2, mapH);
    c.strokeStyle = '#e6ecf5';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(sx - gap / 2 + 0.5, headH);
    c.lineTo(sx - gap / 2 + 0.5, headH + mapH);
    c.stroke();

    this.drawTermsPanel(c, sx, headH + 14, sideW, mapH - 40);

    c.textAlign = 'left';
    c.fillStyle = '#5b6b80';
    c.font = '400 12px "Inter","Segoe UI","Microsoft YaHei",sans-serif';
    var cap = capEl.textContent.trim();
    var line = '';
    var y = headH + mapH + 26;
    for (var i = 0; i < cap.length; i++) {
      var test = line + cap[i];
      if (c.measureText(test).width > W - pad * 2) {
        c.fillText(line, pad, y);
        y += 20;
        line = cap[i];
      } else {
        line = test;
      }
    }
    c.fillText(line, pad, y);

    var url = cv.toDataURL('image/png');
    var a = document.createElement('a');
    a.href = url;
    a.download = (this.dirty.title || t.title) + '.png';
    a.click();
  };

  Viewer.prototype.exportCSV = function () {
    var rows = [['term', 'category', 'freq', 'total', 'logprob', 'loglift']];
    var info = this.data.tinfo || {};
    var n = (info.Term || []).length;
    for (var i = 0; i < n; i++) {
      rows.push([info.Term[i], info.Category[i], info.Freq[i], info.Total[i],
                 info.logprob[i], info.loglift[i]]);
    }
    var text = rows.map(function (r) {
      return r.map(function (v) {
        var s = String(v);
        return s.indexOf(',') >= 0 ? '"' + s + '"' : s;
      }).join(',');
    }).join('\n');
    var blob = new Blob(['\ufeff' + text], { type: 'text/csv;charset=utf-8' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'topic_terms.csv';
    a.click();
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
