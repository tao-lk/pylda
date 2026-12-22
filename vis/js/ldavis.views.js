/* 主题模型的四个补充视图：相似度矩阵、层次聚类树、文档分布散点、主题演变带状图、关键词共现网络
 *
 * 全部画在同一张 canvas 上，由主查看器按页签调用。只读主查看器暴露的公开成员
 * （ctx / w / h / S / palette / topics / fnt / mix / fontScale / views），
 * 不碰气泡图的缩放与平移状态，两边互不干扰。
 */
(function (global) {
  'use strict';

  var V = {};

  // 视图里的固定文案都过这一道，中英切换只改页面语言，不改数据
  function L(v, zh, en) { return v.lang === 'en' ? en : zh; }

  // 演变图未传标签时由 Python 生成中文占位段名，切到英文后改按序号显示英文占位
  function sliceText(v, fl, i) {
    if (fl && fl.autoSlices) {
      return L(v, '第 ' + (i + 1) + ' 段', 'Stage ' + (i + 1));
    }
    var s = fl && fl.slices ? fl.slices[i] : null;
    return s == null ? '' : String(s);
  }

  // 页签目录只管顺序，实际出哪几个看数据：演变、共现、词云都可能没算
  V.kinds = ['sim', 'cluster', 'docmap', 'flow', 'network', 'cloud'];

  // 补充视图初始上边界统一靠近画布上沿，避免打开时顶部先空出一大块
  var VIEW_TOP = 16;

  // 某类视图有没有东西可画。加新视图时这里要与 prepare_views 的字段一起改；
  // 相似度页签读的是 similarity 这一段，字段名与页签名并不一致
  function hasKind(views, kind) {
    var d = views && views[kind === 'sim' ? 'similarity' : kind];
    if (!d) { return false; }
    if (kind === 'flow') { return !!(d.nodes && d.nodes.length); }
    if (kind === 'network') { return !!(d.topics && d.topics.length); }
    if (kind === 'cloud') { return !!(d.topics && d.topics.length); }
    return true;
  }

  // 按目录顺序取有数据的页签，气泡图由主查看器自己加在最前面
  V.pickKinds = function (views) {
    var out = [];
    for (var i = 0; i < V.kinds.length; i++) {
      if (hasKind(views, V.kinds[i])) { out.push(V.kinds[i]); }
    }
    return out;
  };

  V.label = {
    zh: { bubble: '气泡图', sim: '主题相似度', cluster: '层次聚类图', docmap: '文档分布',
          flow: '主题演变', network: '关键词共现', cloud: '主题词云' },
    en: { bubble: 'Bubbles', sim: 'Similarity', cluster: 'Dendrogram', docmap: 'Documents',
          flow: 'Evolution', network: 'Co-occurrence', cloud: 'Word cloud' }
  };

  function num(v, d) {
    var s = Number(v);
    return isFinite(s) ? s.toFixed(d) : '-';
  }

  function box(v, l, t, r, b) {
    var o = { x: l, y: t, w: Math.max(v.w - l - r, 40), h: Math.max(v.h - t - b, 40) };
    v.boxRect = o;
    return o;
  }

  // 演变图的固定留白最多：段名、篇数、图例两行加图注一路排到画布底。
  // 画布被窗口压矮时，宁可把图区压薄，也不能让下面那一摞挤出画布、互相压字，
  // 所以这一张的下限只留 12 像素，不套 40 的那条通用下限
  function flowBox(v, l, t, r, b) {
    var o = { x: l, y: t, w: Math.max(v.w - l - r, 40), h: Math.max(v.h - t - b, 12) };
    v.boxRect = o;
    return o;
  }

  // 画布内的说明文字统一走这里，字号跟随主查看器的字号档位
  // 空态提示只有一行，直接写在左上角，不参与页脚排版
  function caption(v, text, x, y) {
    var ctx = v.ctx;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = v.S.muted;
    ctx.font = v.fnt('400', 11);
    ctx.fillText(text, x, y);
  }

  var CAP_GAP = 15;  // 页脚行距

  // 页脚折行：先按字号量出要占几行，视图据此在底部留够高度，文字才不会压到图上
  function capLines(v, text, x) {
    var ctx = v.ctx;
    ctx.font = v.fnt('400', 11);
    var maxW = Math.max(80, v.w - x - 24);
    var lines = [];
    var cur = '';
    for (var i = 0; i < text.length; i++) {
      var ch = text.charAt(i);
      if (cur && ctx.measureText(cur + ch).width > maxW) {
        lines.push(cur.replace(/\s+$/, ''));
        cur = ch === ' ' ? '' : ch;
      } else {
        cur += ch;
      }
    }
    if (cur) { lines.push(cur); }
    return lines;
  }

  // 页脚占位：lineH 是行距，h 是整块高度，视图把它算进底部留白
  // 导出图不带图注，这里直接返回零高度，各视图的底部留白随之收紧
  function capBox(v, text, x) {
    if (v.exportMode) { return { lines: [], lineH: 0, h: 0 }; }
    var lines = capLines(v, text, x);
    var lineH = CAP_GAP * (v.fontScale || 1);
    return { lines: lines, lineH: lineH, h: lines.length * lineH };
  }

  // 从上往下画，第一行落在 y，逐行加行距，不会往图上顶
  // 兜底：万一某个视图的底部留白算少了，这里把整块页脚上提，绝不让它越出画布
  function drawCap(v, cap, x, y) {
    if (v.exportMode || !cap || !cap.lines.length) { return; }
    var ctx = v.ctx;
    var over = y + cap.h - (v.h - 2);
    if (over > 0) { y -= over; }
    v.capRect = { x: x, y: y, w: v.w - x - 8, h: cap.h, lines: cap.lines.length };
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = v.S.muted;
    ctx.font = v.fnt('400', 11);
    for (var k = 0; k < cap.lines.length; k++) {
      ctx.fillText(cap.lines[k], x, y + cap.lineH / 2 + k * cap.lineH);
    }
  }

  function ink(v, a) {
    var m = /^#([0-9a-f]{6})$/i.exec(v.S.labelInk || '#33455e');
    if (!m) { return v.S.labelInk; }
    var n = parseInt(m[1], 16);
    return 'rgba(' + ((n >> 16) & 255) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }

  // 图例统一走这条排版：按实际字宽排成若干行，逐行居中，色块、行高与间距
  // 都按字号缩放。返回高度直接参与各视图的底部留白，导出抬档时不会溢出画布
  function legendBand(v, items, x0, x1, opts) {
    opts = opts || {};
    var ctx = v.ctx;
    var fs = v.fontScale || 1;
    var fontSize = opts.fontSize || 10;
    ctx.font = v.fnt(opts.weight || '500', fontSize);
    var swW = (opts.swatch === 'dot' ? 9 : 10) * fs;
    var textGap = (opts.textGap != null ? opts.textGap : 7) * fs;
    var gapX = (opts.gapX != null ? opts.gapX : 26) * fs;
    var rowH = (opts.rowH != null ? opts.rowH : 21) * fs;
    var padY = (opts.padY != null ? opts.padY : 7) * fs;
    var maxW = Math.max(x1 - x0, 1);
    var rows = [], cur = [], curW = 0;
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var w = swW + textGap + ctx.measureText(it.label || '').width;
      if (cur.length && curW + gapX + w > maxW) {
        rows.push({ cells: cur, w: curW });
        cur = []; curW = 0;
      }
      cur.push({ item: it, w: w });
      curW += (cur.length > 1 ? gapX : 0) + w;
    }
    if (cur.length) { rows.push({ cells: cur, w: curW }); }
    var chips = [];
    for (var r = 0; r < rows.length; r++) {
      var row = rows[r];
      var cx = x0 + Math.max(0, (maxW - row.w) / 2);
      for (var c = 0; c < row.cells.length; c++) {
        var cell = row.cells[c];
        chips.push({ item: cell.item, x: cx, w: cell.w, row: r,
                     cy: padY + r * rowH + rowH / 2 });
        cx += cell.w + gapX;
      }
    }
    return { chips: chips, rows: rows.length, rowH: rowH, padY: padY,
             swW: swW, textGap: textGap, height: padY * 2 + rows.length * rowH,
             x0: x0, x1: x1 };
  }

  function drawLegendPanel(v, band, x, y, w, h) {
    if (!band || !band.chips.length) { return; }
    var ctx = v.ctx;
    var fs = v.fontScale || 1;
    ctx.save();
    ctx.fillStyle = v.S.legendBg || '#fbfcfe';
    ctx.strokeStyle = v.S.line || 'rgba(0,0,0,0.08)';
    ctx.lineWidth = 1;
    roundPath(ctx, x + 0.5, y + 0.5, Math.max(w - 1, 1), Math.max(h - 1, 1),
              Math.min(8 * fs, Math.max(h - 2, 1) / 2));
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function drawLegendBand(v, band, yTop, opts) {
    if (!band || !band.chips.length) { return; }
    opts = opts || {};
    var ctx = v.ctx;
    ctx.save();
    ctx.font = v.fnt(opts.weight || '500', opts.fontSize || 10);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (var i = 0; i < band.chips.length; i++) {
      var chip = band.chips[i];
      var it = chip.item;
      var cy = yTop + chip.cy;
      ctx.fillStyle = it.color;
      if (opts.swatch === 'box') {
        ctx.fillRect(chip.x, cy - band.swW / 2, band.swW, band.swW);
      } else {
        ctx.beginPath();
        ctx.arc(chip.x + band.swW / 2, cy, band.swW / 2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = v.S.labelInk;
      ctx.fillText(it.label, chip.x + band.swW + band.textGap, cy);
    }
    ctx.restore();
  }

  // ---------- 交互命中区 ----------
  // 视图绘制时把可命中的几何体与提示字段存到 v 上，主查看器把指针坐标按当前
  // 缩放平移反变换后调用 hitAt 判断，再用 tipHTML 生成悬停提示。
  // 高亮状态也挂在 v 上：vHover 是悬停项 key，vSel 是点击选中项 key，
  // 各视图重绘时比对 key 决定描边或压暗。导出图不要交互痕迹，统一置空
  function liveKey(v, name) { return v.exportMode ? null : (v[name] || null); }
  function isHot(v, key) {
    return !!key && (liveKey(v, 'vHover') === key || liveKey(v, 'vSel') === key);
  }
  function isSel(v, key) { return !!key && liveKey(v, 'vSel') === key; }

  function escHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }
  function tipHtml(title, rows) {
    var out = '<b>' + escHtml(title) + '</b>';
    for (var i = 0; i < rows.length; i++) {
      if (rows[i]) { out += '<div>' + escHtml(rows[i]) + '</div>'; }
    }
    return out;
  }

  // 相似度矩阵：行是主题、列是主题，格子的颜色深浅表示 JS 距离换算出的相似度
  V.sim = function (v) {
    var ctx = v.ctx;
    var data = v.views.similarity || {};
    var d = data.dist || [];
    var s = data.sim || [];
    var n = d.length;
    if (!n) {
      caption(v, L(v, '没有可用的相似度矩阵', 'No similarity matrix available'), 20, 24);
      return;
    }
    // 页签叫相似度，格子就读相似度：对角线是同一主题，恒为 1，越大越像。
    // 距离只在数据里留着排序用，画到图上会和「越大越像」的直觉打架
    var simOf = function (i, j) {
      if (s.length && s[i] && typeof s[i][j] === 'number') { return s[i][j]; }
      // 距离是 JS 散度的平方根，补成相似度要把散度还原，开方会把近距离的差异放大
      return i === j ? 1 : 1 - d[i][j] * d[i][j];
    };
    var cap = capBox(v, L(v, '格值为 1 减 JS 散度，对角线为 1，格子越深越接近',
                          'Cell is 1 minus JS divergence; diagonal reads 1, darker means closer'), 78);
    var b = box(v, 78, VIEW_TOP + 12, 34, 40 + cap.h + 14);
    var size = Math.min(b.w, b.h);
    var cw = size / n;
    var ox = b.x + (b.w - size) / 2;
    var oy = b.y;
    var mat = [];

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = v.fnt('600', 11);
    // 列标题
    for (var c = 0; c < n; c++) {
      ctx.fillStyle = v.palette[c % v.palette.length];
      ctx.fillText(String(v.topics[c]), ox + cw * (c + 0.5), oy - 12);
    }
    for (var r = 0; r < n; r++) {
      ctx.fillStyle = v.palette[r % v.palette.length];
      ctx.textAlign = 'right';
      ctx.fillText(L(v, '主题 ', 'Topic ') + v.topics[r], ox - 10, oy + cw * (r + 0.5));
      var rowVals = [];
      for (var k = 0; k < n; k++) {
        var sim = Math.max(0, Math.min(1, simOf(r, k)));
        rowVals.push(sim);
        // 相似度越高越实，对角线永远是自己，画成整格深色并读 1
        ctx.globalAlpha = r === k ? 0.92 : (0.08 + 0.72 * sim);
        ctx.fillStyle = v.palette[r % v.palette.length];
        ctx.fillRect(ox + cw * k + 1, oy + cw * r + 1, cw - 2, cw - 2);
        ctx.globalAlpha = 1;
        // 格值随格子大小自适应：字号按边长定，量完放得下就写，放不下先退到一位小数，
        // 仍放不下才省。原先以 46 像素一刀切，K 稍大整块矩阵就不写数，读者只能按深浅猜
        var lab = num(sim, 2);
        var fsV = Math.min(13, Math.max(4.5, cw * 0.34));
        fsV = Math.min(fsV * (v.fontScale || 1), cw * 0.52);
        ctx.font = v.fntPx('500', fsV);
        var tw = ctx.measureText(lab).width;
        if (tw > cw - 2) {
          lab = num(sim, 1);
          tw = ctx.measureText(lab).width;
        }
        if (tw <= cw - 1) {
          ctx.fillStyle = r === k ? '#ffffff' : v.S.labelInk;
          ctx.textAlign = 'center';
          ctx.fillText(lab, ox + cw * (k + 0.5), oy + cw * (r + 0.5));
        }
      }
      ctx.textAlign = 'right';
      ctx.font = v.fnt('600', 11);
      mat.push(rowVals);
    }
    v.simHit = { ox: ox, oy: oy, cw: cw, n: n, mat: mat };
    // 悬停与选中的格子描边，其余格子保持原样，读数值时知道指的是哪一格
    var marks = [liveKey(v, 'vSel'), liveKey(v, 'vHover')];
    for (var mi = 0; mi < marks.length; mi++) {
      var mk = /^sim:(\d+):(\d+)$/.exec(marks[mi] || '');
      if (!mk) { continue; }
      var rr0 = parseInt(mk[1], 10), cc0 = parseInt(mk[2], 10);
      if (rr0 >= n || cc0 >= n) { continue; }
      ctx.globalAlpha = mi === 0 ? 1 : 0.62;
      ctx.strokeStyle = v.S.labelInk;
      ctx.lineWidth = mi === 0 ? 2.4 : 1.7;
      ctx.strokeRect(ox + cw * cc0 + 1.5, oy + cw * rr0 + 1.5, cw - 3, cw - 3);
      ctx.globalAlpha = 1;
    }
    drawCap(v, cap, ox, oy + size + 14);
  };

  // 层次聚类树：叶子是主题，横向是平均连接距离，越靠右说明两类主题越晚才并到一起。
  // 横排让每个主题独占一行，标签有整行宽度可用，不会像竖排那样把字挤在叶子上
  V.cluster = function (v) {
    var ctx = v.ctx;
    var cl = v.views.cluster || {};
    var segs = cl.segments || [];
    var leaves = cl.leaves || [];
    var n = leaves.length;
    if (!segs.length) {
      caption(v, L(v, '主题数不足两个，无法聚类', 'Need at least two topics to cluster'), 20, 24);
      return;
    }

    // 主题之间的 JS 距离普遍在 0.9 上下，轴若从 0 起，全部并合点会挤在最右一寸，
    // 起点改成向下取整到 0.05 的可见下界，并在页脚写明轴没从 0 起。
    // 每段取两端较高者才是这次并合的高度，叶子竖线的下端恒为 0，不能用它定下界
    var hmin = 1;
    for (var s1 = 0; s1 < segs.length; s1++) {
      hmin = Math.min(hmin, Math.max(segs[s1][1], segs[s1][3]));
    }
    var x0v = hmin > 0.4 ? Math.floor(hmin * 20) / 20 : 0;
    // 页头副标已经写了聚类方法，图内这行只在轴被截断时补一句，不重复口径
    var cap = capBox(v, x0v > 0
        ? L(v, '横轴自 ' + x0v.toFixed(2) + ' 起，越靠右越晚并合，更早的区间省略',
            'Horizontal axis starts at ' + x0v.toFixed(2) + '; earlier merges are not plotted')
        : L(v, '平均连接层次聚类，横轴为归一化合并高度，纵轴为主题',
            'Average-linkage tree; horizontal axis is normalised merge height'), 30);
    var area = box(v, 30, VIEW_TOP, 30, 24 + cap.h + 10);

    // 标签取主题号加前两词，量最长一条决定左侧留白，上限占三成宽
    ctx.font = v.fnt('600', 11);
    var rows = [], maxw = 0;
    for (var i0 = 0; i0 < n; i0++) {
      var ti = leaves[i0];
      var ws = (v.topTerms && v.topTerms[ti]) ? v.topTerms[ti].slice(0, 2) : [];
      var row = {
        num: 'T' + v.topics[ti],
        color: v.palette[ti % v.palette.length]
      };
      row.label = row.num + (ws.length ? ' ' + ws.join(' ') : '');
      row.w = ctx.measureText(row.label).width;
      maxw = Math.max(maxw, row.w);
      rows.push(row);
    }
    var labelW = Math.min(maxw + 24, area.w * 0.36);
    var b = { x: area.x + labelW, y: area.y + 4, w: area.w - labelW - 16, h: area.h - 4 };
    // 行距封顶，主题少的时候不把几条枝拉到满屏，但整块从上沿起排，避免顶部留白
    var rowH = Math.min(52 * (v.fontScale || 1), b.h / n);
    var th = rowH * n;
    var ty = b.y;
    // 行距撑不住 11 号字时收小字号，宁可字小也不让上下行叠在一起
    var fs = rowH < 15 ? Math.max(8, Math.floor(rowH * 0.72)) : 11;
    // 低于起点的坐标一律压到左基线，叶子的长横线不会越出绘图区盖住标签
    var pxH = function (h) { return b.x + b.w * Math.max(0, h - x0v) / (1 - x0v); };
    var pyL = function (x) { return ty + th * x; };

    ctx.strokeStyle = ink(v, 0.10);
    ctx.lineWidth = 1;
    ctx.font = v.fnt('400', 10);
    ctx.fillStyle = v.S.muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (var g = 0; g <= 4; g++) {
      var hh = x0v + (1 - x0v) * g / 4;
      ctx.beginPath();
      ctx.moveTo(pxH(hh), ty);
      ctx.lineTo(pxH(hh), ty + th);
      ctx.stroke();
      // 截断后跨度往往只有 0.05，两位小数会标出重复刻度，统一给三位
      ctx.fillText(hh.toFixed(3), pxH(hh), ty + th + 6);
    }

    ctx.lineWidth = 4.2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (var s = 0; s < segs.length; s++) {
      var q = segs[s];
      // 第五个字段是该簇最左叶子的序号，用它取主题配色，分支之间才有颜色区分
      var li = q.length > 4 ? q[4] : 0;
      ctx.strokeStyle = v.palette[leaves[li] % v.palette.length];
      ctx.beginPath();
      ctx.moveTo(pxH(q[1]), pyL(q[0]));
      ctx.lineTo(pxH(q[3]), pyL(q[2]));
      ctx.stroke();
    }
    v.clHit = { pxH: pxH, pyL: pyL, bx: b.x, rows: rows, segs: segs, leaves: leaves,
                n: n, rowH: rowH };
    // 悬停或选中的枝在外侧垫一圈半透明墨色，原枝颜色保持可见
    if (!v.exportMode) {
      for (var hs = 0; hs < segs.length; hs++) {
        if (!isHot(v, 'cl-seg:' + hs)) { continue; }
        var qh = segs[hs];
        ctx.globalAlpha = 0.30;
        ctx.strokeStyle = v.S.labelInk;
        ctx.lineWidth = 9;
        ctx.beginPath();
        ctx.moveTo(pxH(qh[1]), pyL(qh[0]));
        ctx.lineTo(pxH(qh[3]), pyL(qh[2]));
        ctx.stroke();
        ctx.globalAlpha = 0.9;
        ctx.lineWidth = 3;
        ctx.strokeStyle = v.S.labelInk;
        ctx.beginPath();
        ctx.moveTo(pxH(qh[1]), pyL(qh[0]));
        ctx.lineTo(pxH(qh[3]), pyL(qh[2]));
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    for (var i = 0; i < n; i++) {
      var r = rows[i];
      var cy = pyL((i + 0.5) / n);
      ctx.fillStyle = r.color;
      ctx.beginPath();
      ctx.arc(b.x - 10, cy, 3.4, 0, Math.PI * 2);
      ctx.fill();
      var rk = 'cl-leaf:' + i;
      if (isHot(v, rk)) {
        ctx.strokeStyle = v.S.labelInk;
        ctx.lineWidth = isSel(v, rk) ? 2 : 1.5;
        ctx.globalAlpha = isSel(v, rk) ? 1 : 0.7;
        ctx.beginPath();
        ctx.arc(b.x - 10, cy, 6.4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      ctx.font = v.fnt('600', fs);
      ctx.fillStyle = v.S.labelInk;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      // 超宽退回主题号，宁可短也不压到枝上
      var shown = r.w > labelW - 24 ? r.num : r.label;
      ctx.fillText(shown, b.x - 18, cy);
    }
    drawCap(v, cap, area.x, ty + th + 26);
  };

  // 文档分布：文档主题向量灌进 UMAP 降到二维，颜色取该文档最可能的主题
  V.docmap = function (v) {
    var ctx = v.ctx;
    var dm = v.views.docmap || {};
    var xs = dm.x || [];
    var n = xs.length;
    if (!n) {
      caption(v, L(v, '没有可用的文档向量，或文档数太少',
                     'No document vectors, or too few documents'), 20, 24);
      return;
    }
    var b, minx = 1e9, maxx = -1e9, miny = 1e9, maxy = -1e9;
    for (var i = 0; i < n; i++) {
      minx = Math.min(minx, xs[i]); maxx = Math.max(maxx, xs[i]);
      miny = Math.min(miny, dm.y[i]); maxy = Math.max(maxy, dm.y[i]);
    }
    // 图例按可用宽度排成居中行，高度回填到底部留白；主题多时会折行，
    // 固定底边会让第二行压到画布外，这里先量再留
    var counts = {};
    for (var q0 = 0; q0 < n; q0++) { counts[dm.topic[q0]] = (counts[dm.topic[q0]] || 0) + 1; }
    var legendItems = [];
    for (var ci0 = 0; ci0 < v.topics.length; ci0++) {
      legendItems.push({
        label: L(v, '主题 ' + v.topics[ci0] + '  ' + (counts[ci0] || 0) + ' 篇',
                   'Topic ' + v.topics[ci0] + '  ' + (counts[ci0] || 0) + ' docs'),
        i: ci0,
        color: v.palette[ci0 % v.palette.length]
      });
    }
    var legend = legendBand(v, legendItems, 34, v.w - 34,
                            { swatch: 'dot', fontSize: 11, gapX: 24, rowH: 22, padY: 7 });
    var fsDm = v.fontScale || 1;
    var legGapDm = 12 * fsDm;
    var capGapDm = 10 * fsDm;
    var cap = capBox(v, L(v, 'UMAP 降维后的文档分布，共 ' + (dm.total || n) + ' 篇'
                            + (dm.total && dm.total > n ? '，随机抽样 ' + n + ' 篇绘制' : '')
                            + '，颜色为主题归属，透明度为归属置信度',
                            'UMAP projection of ' + (dm.total || n) + ' documents'
                            + (dm.total && dm.total > n ? ', ' + n + ' sampled for drawing' : '')
                            + '; colour is the dominant topic, alpha the confidence'), 34);
    var b = box(v, 34, VIEW_TOP, 34,
                legGapDm + legend.height + capGapDm + cap.h + 12);
    var spanx = Math.max(maxx - minx, 1e-6);
    var spany = Math.max(maxy - miny, 1e-6);
    var k = Math.min((b.w - 24) / spanx, (b.h - 24) / spany);
    var ox = b.x + (b.w - spanx * k) / 2 - minx * k;
    // 纵向不居中，点云最高处贴近绘图区上沿，空白留在下方也不占顶部
    var oy = b.y + 12 + maxy * k;
    var rad = Math.max(1.6, Math.min(4.2, 2.4 * v.fontScale));

    // 先按占比从大到小画，小主题的点浮在上面，不会被大团遮住
    var order = v.topics.map(function (t, i) { return i; });
    var freq = v.freq || [];
    order.sort(function (a, b2) { return (freq[a] || 0) - (freq[b2] || 0); });
    // 画点顺序同时就是命中优先级：后画的点在上层，悬停时先命中它
    var prio = [], stepNo = 0;
    for (var oi = 0; oi < order.length; oi++) {
      var t = order[oi];
      ctx.fillStyle = v.palette[t % v.palette.length];
      for (var d = 0; d < n; d++) {
        if (dm.topic[d] !== t) { continue; }
        prio[d] = stepNo++;
        ctx.globalAlpha = 0.34 + 0.42 * Math.min(1, dm.conf[d] || 0);
        ctx.beginPath();
        ctx.arc(ox + xs[d] * k, oy - dm.y[d] * k, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    v.dmHit = { ox: ox, oy: oy, k: k, rad: rad, xs: xs, dm: dm, n: n, prio: prio };
    // 悬停或选中的文档点描一圈墨色外环并补实一次，免得被周围同类点淹没
    if (!v.exportMode) {
      for (var hd = 0; hd < n; hd++) {
        var dk = 'doc:' + hd;
        if (!isHot(v, dk)) { continue; }
        var dx0 = ox + xs[hd] * k, dy0 = oy - dm.y[hd] * k;
        var dt = dm.topic[hd];
        ctx.globalAlpha = 1;
        ctx.fillStyle = v.palette[dt % v.palette.length];
        ctx.beginPath();
        ctx.arc(dx0, dy0, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = v.S.labelInk;
        ctx.lineWidth = isSel(v, dk) ? 2 : 1.5;
        ctx.globalAlpha = isSel(v, dk) ? 1 : 0.72;
        ctx.beginPath();
        ctx.arc(dx0, dy0, rad + 3.2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    // 底部图例：独立底板与图区隔开，每个主题一个色点加样本数
    var lTop = b.y + b.h + legGapDm;
    drawLegendPanel(v, legend, b.x, lTop, b.w, legend.height);
    drawLegendBand(v, legend, lTop, { swatch: 'dot', fontSize: 11 });
    drawCap(v, cap, b.x, lTop + legend.height + capGapDm);
  };

  // 主题演变图例按实际字宽排成居中行，行高与色块随字号缩放，
  // 行数回填给底部留白，窄画布折行时不会压到图注
  function flowLegend(v, last, k, x0, x1) {
    var items = [];
    for (var j = 0; j < k; j++) {
      var nd = (last || [])[j] || {};
      var code = 'T' + (nd.p === undefined ? j : nd.p);
      var pct = (nd.s || 0) * 100;
      var shown = pct >= 10 ? String(Math.round(pct)) : String(Math.round(pct * 10) / 10);
      items.push({ label: code + ' ' + shown + '%',
                   color: v.palette[((nd.c === undefined ? j : nd.c) % v.palette.length)] });
    }
    return legendBand(v, items, x0, x1,
                      { swatch: 'box', fontSize: 10, gapX: 28, rowH: 21, padY: 7 });
  }

  // 主题演变按口径分派：单模型切成色带河流，分阶段对齐画成桑基
  // 导出图区固定 3:2，屏幕画布却跟着窗口与侧栏走，宽扁得多，同一张河流图在线看与导出的比例
  // 对不上，带子被压塌、上下留白也不一样。这里只改在线：内容画进居中的 3:2 卡片，
  // 卡片以外留白，导出路径本来就是 3:2，原样直出
  var FLOW_ASPECT = 1.5;
  // 卡片顶端贴近父容器上框，剩余空间留在下方
  var FLOW_CARD_TOP = 10;
  // 卡片高度低于此值就不再外套 3:2，段名、篇数、图例加图注根本排不开
  var FLOW_CARD_MIN_H = 340;

  function flowCard(v) {
    if (v.exportMode) { return null; }
    var ch = Math.min(v.h - FLOW_CARD_TOP, v.w / FLOW_ASPECT);
    // 卡片矮到放不下段名与图例时不再往外框：三百像素以下的卡片只剩一条色带，
    // 读者什么也读不出来，此时退回整张画布，比例仍接近导出
    if (ch < FLOW_CARD_MIN_H) { return null; }
    var cw0 = ch * FLOW_ASPECT;
    // 画布本身已经贴着 3:2 时按整张画，不给自己多围一圈边
    if (Math.abs(v.w / Math.max(v.h, 1) - FLOW_ASPECT) < 0.01) { return null; }
    return { x: (v.w - cw0) / 2, y: FLOW_CARD_TOP, w: cw0, h: ch,
             keepW: v.w, keepH: v.h };
  }

  // 在线画布上演变图套了 3:2 卡片，图内画在卡片的局部坐标里，
  // 命中区要用画布全局坐标查，出图后统一把登记的几何体平移过去
  function shiftFlowHits(v, dx, dy) {
    if (!dx && !dy) { return; }
    var fs = v.fsHit;
    if (fs) {
      if (fs.single) {
        fs.bx += dx; fs.top += dy;
      } else {
        fs.x0 += dx; fs.x1 += dx; fs.top += dy; fs.bot += dy;
      }
    }
    var sk = v.skHit;
    if (sk) {
      for (var i = 0; i < sk.xs.length; i++) { sk.xs[i] += dx; }
      for (var c = 0; c < sk.nodes.length; c++) {
        for (var t = 0; t < sk.nodes[c].length; t++) {
          sk.nodes[c][t].x += dx;
          sk.nodes[c][t].y += dy;
        }
      }
      for (var e = 0; e < sk.links.length; e++) {
        var ln = sk.links[e];
        ln.x0 += dx; ln.x1 += dx; ln.ya += dy; ln.yb += dy;
      }
    }
  }

  V.flow = function (v) {
    var card = flowCard(v);
    // 没有卡片但画布本身很矮时，页脚同样要收紧：省掉图注，只留段名与图例
    v.flowTight = card ? false : (v.h < 340);
    if (!card) {
      try { return V.flowInner(v); } finally { delete v.flowTight; }
    }
    var ctx = v.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.rect(card.x, card.y, card.w, card.h);
    ctx.clip();
    ctx.translate(card.x, card.y);
    v.w = card.w;
    v.h = card.h;
    try {
      V.flowInner(v);
      shiftFlowHits(v, card.x, card.y);
    } finally {
      v.w = card.keepW;
      v.h = card.keepH;
      delete v.flowTight;
      ctx.restore();
    }
    // 卡片边框最后画，不参与裁剪，读者一眼能看出这块就是导出图的图区
    ctx.strokeStyle = v.S.line || 'rgba(0,0,0,0.08)';
    ctx.lineWidth = 1;
    ctx.strokeRect(card.x + 0.5, card.y + 0.5, card.w - 1, card.h - 1);
  };

  V.flowInner = function (v) {
    var fl = v.views.flow || {};
    if ((fl.mode || 'aligned') === 'single') { return V.flowStream(v); }
    return V.flowSankey(v);
  };

  // 单模型口径：同一组主题按切片重算占比，画成连续色带堆叠的河流
  V.flowStream = function (v) {
    var ctx = v.ctx;
    var fl = v.views.flow || {};
    var nodes = fl.nodes || [];
    var slices = fl.slices || [];
    var n = slices.length;
    if (!n || !nodes.length) {
      caption(v, L(v, '没有传入分片数据，河流图需要同一模型的各段占比',
                     'No slice data; the stream needs per-slice shares from one model'), 20, 24);
      return;
    }
    var tight = !!v.flowTight;
    // 矮卡片上页脚只留段名、篇数与图例，图注整块省掉，否则色带会被压成一条线
    var cap = tight ? { lines: [], lineH: 0, h: 0 }
                    : capBox(v, L(v, '单模型口径：色带宽度是该主题在该段的平均占比，各段之和恒为1，只有强弱迁移，没有生灭',
                                   'One model; ribbon width is the topic mean share per slice, '
                                   + 'each slice sums to 1, so there are no births or deaths'), 66);
    var k = nodes[0].length;
    var fsFlow = v.fontScale || 1;
    // 图例先按实际字宽排出落点，高度回填给底部留白
    var pad = Math.min(26, Math.max(v.w - 102, 40) * 0.035);
    var x0 = 56 + pad, x1 = v.w - 46 - pad;
    var legend = flowLegend(v, nodes[n - 1], k, x0, x1);
    // 横轴下面先排段名与篇数，再留一段空隙和图例底板，最后才是图注
    var axisH = 10 + 25 * fsFlow;
    var legGap = 10 * fsFlow;
    var capGap = 12 * fsFlow;
    var legTop = 0;
    var labH = axisH + legGap + legend.height + capGap;
    var area = flowBox(v, 56, VIEW_TOP, 46, (tight ? 30 : 46) + labH + 32 + cap.h);
    var top = area.y + 4, bot = area.y + area.h * 0.94;
    legTop = bot + axisH + legGap;
    var hgt = bot - top;
    var col = function (i, j) {
      var nd = (nodes[i] || [])[j] || {};
      var c = (nd.c === undefined ? j : nd.c) % v.palette.length;
      return v.palette[c];
    };

    // 只有一段时没有时间维度，退化成一根竖条
    if (n === 1) {
      var bw = Math.min(96, area.w * 0.24), bx = area.x + (area.w - bw) / 2;
      var yy = top;
      var singleCum = [top];
      for (var q1 = 0; q1 < k; q1++) {
        var s1 = (nodes[0][q1] || {}).s || 0, hh1 = s1 * hgt;
        var g1 = ctx.createLinearGradient(bx, 0, bx + bw, 0);
        g1.addColorStop(0, shade(col(0, q1), 0.10));
        g1.addColorStop(1, shade(col(0, q1), -0.08));
        ctx.fillStyle = g1;
        ctx.fillRect(bx, yy, bw, Math.max(hh1, 0.6));
        if (q1 > 0) {
          ctx.strokeStyle = 'rgba(255,255,255,0.55)';
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(bx, yy);
          ctx.lineTo(bx + bw, yy);
          ctx.stroke();
        }
        yy += hh1;
        singleCum.push(yy);
      }
      v.fsHit = { single: true, bx: bx, bw: bw, top: top, hgt: hgt, k: k,
                  nodes: nodes[0], cum: singleCum };
      if (!v.exportMode) {
        for (var hq = 0; hq < k; hq++) {
          var hkq = 'fs:' + hq;
          if (!isHot(v, hkq)) { continue; }
          ctx.strokeStyle = v.S.labelInk;
          ctx.lineWidth = isSel(v, hkq) ? 2.2 : 1.6;
          ctx.globalAlpha = 0.9;
          ctx.strokeRect(bx + 1, singleCum[hq] + 1, bw - 2,
                         Math.max(singleCum[hq + 1] - singleCum[hq] - 2, 1));
          ctx.globalAlpha = 1;
        }
      }
      ctx.fillStyle = v.S.labelInk;
      ctx.font = v.fnt('500', 11);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(sliceText(v, fl, 0), bx + bw / 2, bot + 10);
      drawLegendPanel(v, legend, x0 - 10 * fsFlow, legTop,
                      (x1 - x0) + 20 * fsFlow, legend.height);
      drawLegendBand(v, legend, legTop, { swatch: 'box', fontSize: 10 });
      drawCap(v, cap, area.x, legTop + legend.height + capGap);
      return;
    }

    var xi = function (i) { return x0 + (x1 - x0) * i / (n - 1); };
    var xs = [], bounds = [];
    for (var b1 = 0; b1 <= k; b1++) { bounds.push([]); }
    // 占比低到看不见的主题当成这一段还没起来：宽度记 0，其余主题按比例补回 1。
    // 否则每段都有一条几乎透明的细带，看着像主题从头到尾都在
    var MIN_SHARE = 0.01;
    for (var i = 0; i < n; i++) {
      xs.push(xi(i));
      var vals = [], vsum = 0;
      for (var j = 0; j < k; j++) {
        var sv = Math.max((nodes[i][j] || {}).s || 0, 0);
        if (sv < MIN_SHARE) { sv = 0; }
        vals.push(sv);
        vsum += sv;
      }
      var acc = 0;
      bounds[0][i] = 0;
      for (var jb0 = 0; jb0 < k; jb0++) {
        acc += vsum > 0 ? vals[jb0] / vsum : 0;
        bounds[jb0 + 1][i] = Math.min(acc, 1);
      }
      bounds[k][i] = 1;
    }

    // 累计边界天然不减，用单调三次插值平滑后仍然不交叉，也不会冲出色带顺序
    var curve = function (ys) {
      var m = ys.length, hh = [], dd = [], tt = [], pts = [];
      for (var a = 0; a < m - 1; a++) { hh[a] = xs[a + 1] - xs[a]; dd[a] = (ys[a + 1] - ys[a]) / hh[a]; }
      tt[0] = dd[0]; tt[m - 1] = dd[m - 2];
      for (var b2 = 1; b2 < m - 1; b2++) {
        if (dd[b2 - 1] * dd[b2] <= 0) { tt[b2] = 0; }
        else {
          var w1 = 2 * hh[b2] + hh[b2 - 1], w2 = hh[b2] + 2 * hh[b2 - 1];
          tt[b2] = (w1 + w2) / (w1 / dd[b2 - 1] + w2 / dd[b2]);
        }
      }
      var S = 12;
      for (var c = 0; c < m - 1; c++) {
        for (var s = 0; s < S; s++) {
          var u = s / S, u2 = u * u, u3 = u2 * u;
          var h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u;
          var h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
          var yv = h00 * ys[c] + h10 * hh[c] * tt[c] + h01 * ys[c + 1] + h11 * hh[c] * tt[c + 1];
          pts.push([xs[c] + hh[c] * u, top + hgt * (1 - yv)]);
        }
      }
      pts.push([xs[m - 1], top + hgt * (1 - ys[m - 1])]);
      return pts;
    };

    var lines = [];
    for (var j2 = 0; j2 <= k; j2++) { lines.push(curve(bounds[j2])); }
    v.fsHit = { single: false, x0: x0, x1: x1, top: top, bot: bot, hgt: hgt, xs: xs,
                bounds: bounds, n: n, k: k, nodes: nodes, slices: slices,
                autoSlices: fl.autoSlices };
    // 悬停或选中的色带保持原饱和度，其余色带压淡，窄带叠在一起时也能认出哪条亮着
    var hotFs = -1, hotFsSel = false;
    if (!v.exportMode) {
      var mfs = /^fs:(\d+)$/;
      var hm = mfs.exec(v.vHover || '') || mfs.exec(v.vSel || '');
      if (hm) { hotFs = Math.min(k - 1, parseInt(hm[1], 10)); }
      if (hotFs >= 0 && v.vSel === 'fs:' + hotFs) { hotFsSel = true; }
    }

    ctx.save();
    roundPath(ctx, x0, top, x1 - x0, hgt, 7);
    ctx.clip();

    for (var j3 = 0; j3 < k; j3++) {
      var up = lines[j3 + 1], lo = lines[j3];
      var base = col(0, j3);
      // 斜向明度渐变，左上提亮、右下压暗，色带才有厚度，不像硬色卡
      var g2 = ctx.createLinearGradient(x0, top, x1, bot);
      g2.addColorStop(0, shade(base, 0.26));
      g2.addColorStop(0.5, shade(base, 0.04));
      g2.addColorStop(1, shade(base, -0.18));
      ctx.beginPath();
      ctx.moveTo(up[0][0], up[0][1]);
      for (var p = 1; p < up.length; p++) { ctx.lineTo(up[p][0], up[p][1]); }
      for (var q = lo.length - 1; q >= 0; q--) { ctx.lineTo(lo[q][0], lo[q][1]); }
      ctx.closePath();
      ctx.globalAlpha = (hotFs >= 0 && j3 !== hotFs) ? 0.28 : 1;
      ctx.fillStyle = g2;
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    // 内部边界描一道极细白线，代替把下边界压半像素的硬拼接
    ctx.strokeStyle = 'rgba(255,255,255,0.38)';
    ctx.lineWidth = 0.8;
    for (var jb = 1; jb < k; jb++) {
      var ln = lines[jb];
      ctx.beginPath();
      ctx.moveTo(ln[0][0], ln[0][1]);
      for (var pb = 1; pb < ln.length; pb++) { ctx.lineTo(ln[pb][0], ln[pb][1]); }
      ctx.stroke();
    }
    ctx.restore();

    // 高亮色带沿上下边界描一道墨线，颜色本身已经在填充阶段保持原样
    if (hotFs >= 0 && hotFs < k) {
      var upH = lines[hotFs + 1], loH = lines[hotFs];
      ctx.beginPath();
      ctx.moveTo(upH[0][0], upH[0][1]);
      for (var ph1 = 1; ph1 < upH.length; ph1++) { ctx.lineTo(upH[ph1][0], upH[ph1][1]); }
      for (var ph2 = loH.length - 1; ph2 >= 0; ph2--) { ctx.lineTo(loH[ph2][0], loH[ph2][1]); }
      ctx.closePath();
      ctx.globalAlpha = 0.85;
      ctx.strokeStyle = v.S.labelInk;
      ctx.lineWidth = hotFsSel ? 2.2 : 1.6;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    // 段间竖线很淡，只用来读数，不与色带抢视觉
    ctx.strokeStyle = ink(v, 0.12);
    ctx.lineWidth = 1;
    for (var sd = 1; sd < n - 1; sd++) {
      ctx.beginPath();
      ctx.moveTo(xi(sd), top);
      ctx.lineTo(xi(sd), bot);
      ctx.stroke();
    }

    // 色带是占比堆叠，左侧标三个端点，读者不必自己估高度
    ctx.fillStyle = v.S.muted;
    ctx.font = v.fnt('400', 9);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    var tickName = ['0', '50%', '100%'];
    var tickY = [bot, (top + bot) / 2, top];
    for (var yt = 0; yt < 3; yt++) {
      ctx.fillText(tickName[yt], x0 - 8, tickY[yt]);
    }

    // 占比不再写进色带：窄带上会缺项，宽带上又随色带漂移，
    // 统一挪到轴下图例，色块加主题号与末段占比。
    // 每条色带都要在图例里有对应项，省略任何一条都会让读者对不上号；
    // 占比不足一成的给一位小数，否则一堆主题都显示 0%。
    // 图例放在独立底板里，和横轴段名、篇数拉开层次
    drawLegendPanel(v, legend, x0 - 10 * fsFlow, legTop,
                    (x1 - x0) + 20 * fsFlow, legend.height);
    drawLegendBand(v, legend, legTop, { swatch: 'box', fontSize: 10 });

    // 时间轴：一条细线加每段短刻度，段名挂在刻度下方
    ctx.strokeStyle = ink(v, 0.22);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, bot + 0.5);
    ctx.lineTo(x1, bot + 0.5);
    ctx.stroke();
    for (var st = 0; st < n; st++) {
      ctx.beginPath();
      ctx.moveTo(xi(st), bot + 0.5);
      ctx.lineTo(xi(st), bot + 4.5);
      ctx.stroke();
    }

    ctx.font = v.fnt('500', 11);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    // 横轴标签按固定最小间距抽稀，在线按画布宽度算一次并记下来；
    // 导出图区更宽，沿用在线的步长，否则导出会退回成每段都写，标签挤在一起
    var every = Math.max(1, Math.ceil(n / Math.max(1, Math.floor(area.w / 64))));
    if (v.exportMode) {
      if (v.flowTickStep) { every = v.flowTickStep; }
    } else {
      v.flowTickStep = every;
    }
    for (var si = 0; si < n; si++) {
      if (si % every !== 0 && si !== n - 1) { continue; }
      var nm = sliceText(v, fl, si);
      if (nm.length > 10) { nm = nm.slice(0, 10); }
      ctx.fillStyle = v.S.labelInk;
      ctx.font = v.fnt('500', 11);
      ctx.fillText(nm, xi(si), bot + 10);
      var cnt = fl.counts && fl.counts[si];
      if (cnt !== undefined && cnt !== null) {
        ctx.fillStyle = v.S.muted;
        ctx.font = v.fnt('400', 10);
        ctx.fillText(L(v, cnt + ' 篇', cnt + ' docs'), xi(si), bot + 10 + 15 * v.fontScale);
      }
    }
    drawCap(v, cap, area.x, legTop + legend.height + capGap);
  };

  // 分阶段对齐：每个阶段一列节点，节点高为占比，相邻阶段按匹配关系连成带
  V.flowSankey = function (v) {
    var ctx = v.ctx;
    var fl = v.views.flow || {};
    var nodes = fl.nodes || [];
    var slices = fl.slices || [];
    var n = slices.length;
    if (!n || !nodes.length) {
      caption(v, L(v, '没有传入分阶段模型，演变图需要每段各训练一个模型',
                     'No stage models supplied; the evolution view needs one model per stage'), 20, 24);
      return;
    }
    var th = (fl.threshold || 0).toFixed(2);
    // 柱下两行标签：片段名与篇数；页脚接在标签之后，先把两块高度算出来再定柱高
    var capText = L(v, '分阶段各训一个模型，按主题高频词余弦对齐，相似度≥' + th + '才连线；'
                       + '柱内是占比，柱外是主题前两词；无入边为新生，无出边为消亡，虚线框标出',
                      'Stages trained separately, topics aligned by cosine over top terms; '
                      + 'no incoming link is a birth, no outgoing link a death, dashed boxes mark both');
    var cap = v.flowTight ? { lines: [], lineH: 0, h: 0 } : capBox(v, capText, 66);
    var labH = 15 * v.fontScale + 16;
    // 右边界留出短标签的位置，最后一列的标签也挂右侧，五列口径一致
    // 矮卡片省掉图注，底部留白随之收紧，柱体才不至于只剩一条缝
    var area = flowBox(v, 34, VIEW_TOP, v.flowTight ? 74 : 116,
                       labH + 12 + cap.h + 10);
    // 分阶段对齐的列比等分切片多，贴顶排布并把原先分给上方的空隙让给柱体
    var b = { x: area.x, y: area.y + 2, w: area.w, h: area.h * 0.90 - 2 };
    var colW = Math.max(14, Math.min(42, b.w / (n * 2.6)));
    var span = b.w - colW;
    var xi = function (i) { return n === 1 ? b.x : b.x + span * i / (n - 1); };
    // 每列按传入顺序堆叠，节点高按占比，两端各记一个已用高度，带宽从这里往下切
    var cols = [];
    for (var i = 0; i < n; i++) {
      var y = b.y, list = [];
      for (var j = 0; j < nodes[i].length; j++) {
        var nd = nodes[i][j];
        var slot = nd.s * b.h;
        list.push({ y: y, h: Math.max(slot - 1, 0.6), s: nd.s, c: nd.c,
                    w: nd.w || '', t: nd.t, p: nd.p, outUse: 0, inUse: 0 });
        y += slot;
      }
      cols.push(list);
    }
    // 每列已经放过的标签纵坐标，用来避让，柱窄的时候标签比柱多
    var lane = [];
    for (var lz = 0; lz < n; lz++) { lane.push([]); }
    // 没有匹配到相邻段落的主题没有带子，用虚线框标出来
    var marks = {}, bornM = {}, diedM = {};
    var mark = function (arr, tag) {
      for (var m = 0; m < (arr || []).length; m++) {
        var ky = arr[m][0] + ':' + arr[m][1];
        marks[ky] = 1;
        if (tag) { tag[ky] = 1; }
      }
    };
    mark(fl.died, diedM); mark(fl.born, bornM);

    // 先画带子再画柱子，柱子的实色压住带子的毛边
    var links = fl.links || [];
    // 两端各自排序再切高度：源侧按目标节点的纵坐标排，目标侧按源节点的
    // 纵坐标排。按边的原始顺序切会让去上方目标的带子占到源柱下沿，
    // 与去下方的带子交叉，同源分流看起来互相压住
    var cy = function (col, idx) {
      var nd = cols[col] && cols[col][idx];
      return nd ? nd.y + nd.h / 2 : 0;
    };
    var strand = [];
    for (var e0 = 0; e0 < links.length; e0++) {
      var lk0 = links[e0];
      var A0 = cols[lk0[0]] && cols[lk0[0]][lk0[1]];
      var B0 = cols[lk0[0] + 1] && cols[lk0[0] + 1][lk0[2]];
      if (!A0 || !B0) { continue; }
      strand.push({ e: e0, lk: lk0, A: A0, B: B0, ya: 0, yb: 0, w: 0 });
    }
    strand.sort(function (p, q) {
      if (p.lk[0] !== q.lk[0]) { return p.lk[0] - q.lk[0]; }
      if (p.lk[1] !== q.lk[1]) { return p.lk[1] - q.lk[1]; }
      var d = cy(p.lk[0] + 1, p.lk[2]) - cy(q.lk[0] + 1, q.lk[2]);
      return d || p.e - q.e;
    });
    // 两端各自铺满自己的柱子。源端按源占比切，目标端要先按入边合计
    // 归一再切：同一目标可能收到远大于自身占比的流入，若沿用源侧带宽，
    // 目标柱装不下，带子会从柱底越出去压住下一个主题
    var inTotal = {};
    for (var q0 = 0; q0 < strand.length; q0++) {
      var keyB = strand[q0].lk[0] + ':' + strand[q0].lk[2];
      inTotal[keyB] = (inTotal[keyB] || 0) + strand[q0].lk[3];
    }
    var drawn = [];
    for (var s1 = 0; s1 < strand.length; s1++) {
      var it = strand[s1];
      var w1 = Math.min(it.lk[3] * b.h, it.A.h - it.A.outUse);
      if (w1 <= 0.3) { continue; }
      it.w = w1;
      it.ya = it.A.y + it.A.outUse;
      it.A.outUse += w1;
      drawn.push(it);
    }
    drawn.sort(function (p, q) {
      if (p.lk[0] !== q.lk[0]) { return p.lk[0] - q.lk[0]; }
      if (p.lk[2] !== q.lk[2]) { return p.lk[2] - q.lk[2]; }
      var d = cy(p.lk[0], p.lk[1]) - cy(q.lk[0], q.lk[1]);
      return d || p.e - q.e;
    });
    for (var s2 = 0; s2 < drawn.length; s2++) {
      var it2 = drawn[s2];
      var k2 = it2.lk[0] + ':' + it2.lk[2];
      var tot2 = inTotal[k2] || it2.lk[3];
      var remain = Math.max(it2.B.h - it2.B.inUse, 0);
      var wb2 = Math.min(it2.lk[3] / tot2 * it2.B.h, remain);
      if (wb2 < 0.6) { wb2 = Math.min(0.6, remain); }
      it2.wb = wb2;
      it2.yb = it2.B.y + it2.B.inUse;
      it2.B.inUse += wb2;
    }
    var hotN = null, hotL = -1, hotLsel = false;
    if (!v.exportMode) {
      var mn = /^sk-n:(\d+):(\d+)$/;
      var nm = mn.exec(v.vHover || '') || mn.exec(v.vSel || '');
      if (nm) { hotN = { c: parseInt(nm[1], 10), t: parseInt(nm[2], 10) }; }
      var ml = /^sk-l:(\d+)$/;
      var lm = ml.exec(v.vHover || '') || ml.exec(v.vSel || '');
      if (lm) { hotL = parseInt(lm[1], 10); hotLsel = v.vSel === 'sk-l:' + hotL; }
    }
    var linkHits = [], endHot = {};
    if (hotL >= 0) {
      for (var te = 0; te < drawn.length; te++) {
        if (te !== hotL) { continue; }
        var tlk = drawn[te].lk;
        endHot[tlk[0] + ':' + tlk[1]] = 1;
        endHot[(tlk[0] + 1) + ':' + tlk[2]] = 1;
      }
    }
    for (var e = 0; e < drawn.length; e++) {
      var st = drawn[e];
      var A = st.A;
      var lk = st.lk;
      var x0 = xi(lk[0]) + colW, x1 = xi(lk[0] + 1);
      var ya = st.ya;
      var yb = st.yb;
      var wa = st.w;
      var wb = st.wb;
      var mx = (x0 + x1) / 2;
      // 悬停的节点或带子保持醒目，与它无关的带子压到很淡，密集处也能顺着看走向
      var strong = false, dimmed = false;
      if (hotL >= 0) { strong = e === hotL; dimmed = !strong; }
      else if (hotN) {
        strong = (lk[0] === hotN.c && lk[1] === hotN.t) ||
                 (lk[0] + 1 === hotN.c && lk[2] === hotN.t);
        dimmed = !strong;
      }
      ctx.beginPath();
      ctx.moveTo(x0, ya);
      ctx.bezierCurveTo(mx, ya, mx, yb, x1, yb);
      ctx.lineTo(x1, yb + wb);
      ctx.bezierCurveTo(mx, yb + wb, mx, ya + wa, x0, ya + wa);
      ctx.closePath();
      // 带宽合计等于源柱高度，透明度过低时整根柱子像空的，看不出流向
      ctx.globalAlpha = dimmed ? 0.10 : 0.46;
      ctx.fillStyle = v.palette[A.c % v.palette.length];
      ctx.fill();
      ctx.globalAlpha = strong ? 0.95 : (dimmed ? 0.14 : 0.55);
      ctx.lineWidth = strong ? (hotLsel ? 1.9 : 1.5) : 0.8;
      ctx.strokeStyle = strong ? v.S.labelInk : v.palette[A.c % v.palette.length];
      ctx.stroke();
      ctx.globalAlpha = 1;
      linkHits.push({ e: e, x0: x0, x1: x1, ya: ya, wa: wa, yb: yb, wb: wb,
                      c: lk[0], i: lk[1], j: lk[2], weight: lk[3], sim: lk[4] });
    }
    for (var c = 0; c < n; c++) {
      var x = xi(c);
      for (var t3 = 0; t3 < cols[c].length; t3++) {
        var seg = cols[c][t3];
        ctx.fillStyle = v.palette[seg.c % v.palette.length];
        ctx.fillRect(x, seg.y, colW, Math.max(seg.h, 0.6));
        if (marks[c + ':' + t3]) {
          ctx.strokeStyle = v.S.labelInk;
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 2]);
          ctx.strokeRect(x + 0.5, seg.y + 0.5, colW - 1, Math.max(seg.h - 1, 1));
          ctx.setLineDash([]);
        }
        var nKey = c + ':' + t3;
        var isHotNode = (hotN && hotN.c === c && hotN.t === t3) || endHot[nKey];
        if (isHotNode) {
          var nodeSel = v.vSel === 'sk-n:' + nKey;
          ctx.strokeStyle = v.S.labelInk;
          ctx.lineWidth = nodeSel ? 2.2 : 1.5;
          ctx.globalAlpha = nodeSel ? 1 : 0.85;
          ctx.strokeRect(x + 1, seg.y + 1, colW - 2, Math.max(seg.h - 2, 1));
          ctx.globalAlpha = 1;
        }
        if (seg.h >= 18 * v.fontScale && colW >= 18) {
          // 百分比压在色块上会跟底色糊在一起，先垫一层 80% 黑底再写字
          var pct = Math.round(seg.s * 100) + '%';
          ctx.font = v.fnt('600', 10);
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          var tw = ctx.measureText(pct).width;
          var bh = 13 * v.fontScale;
          ctx.globalAlpha = 0.8;
          ctx.fillStyle = '#000000';
          ctx.fillRect(x + colW / 2 - tw / 2 - 3, seg.y + seg.h / 2 - bh / 2, tw + 6, bh);
          ctx.globalAlpha = 1;
          ctx.fillStyle = '#ffffff';
          ctx.fillText(pct, x + colW / 2, seg.y + seg.h / 2);
        }
        // 短标签挂在柱子外侧：柱宽只有十几像素，字放不进去；
        // 最右列改挂左侧，否则会顶到画布边缘
        if (seg.w && seg.h >= 9 * v.fontScale) {
          var cy2 = seg.y + Math.max(seg.h / 2, 6);
          var free2 = true;
          for (var q3 = 0; q3 < lane[c].length; q3++) {
            if (Math.abs(lane[c][q3] - cy2) < 13 * v.fontScale) { free2 = false; break; }
          }
          if (free2) {
            lane[c].push(cy2);
            var tx2 = x + colW + 6;
            ctx.font = v.fnt('500', 10);
            ctx.textAlign = 'left';
            ctx.textBaseline = 'middle';
            ctx.lineJoin = 'round';
            ctx.lineWidth = 3;
            ctx.strokeStyle = v.S.pageBg;
            ctx.strokeText(seg.w, tx2, cy2);
            ctx.fillStyle = v.S.labelInk;
            ctx.fillText(seg.w, tx2, cy2);
          }
        }
      }
      ctx.fillStyle = v.S.labelInk;
      ctx.font = v.fnt('500', 11);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(sliceText(v, fl, c), x + colW / 2, b.y + b.h + 8);
      var cnt = fl.counts && fl.counts[c];
      if (cnt !== undefined && cnt !== null) {
        ctx.fillStyle = v.S.muted;
        ctx.font = v.fnt('400', 10);
        ctx.fillText(L(v, cnt + ' 篇', cnt + ' docs'), x + colW / 2, b.y + b.h + 8 + 15 * v.fontScale);
      }
    }
    var skNodes = [], skXs = [];
    for (var sc = 0; sc < n; sc++) {
      skXs.push(xi(sc));
      var sl = [];
      for (var stt = 0; stt < cols[sc].length; stt++) {
        var sg = cols[sc][stt];
        sl.push({ x: xi(sc), y: sg.y, w: colW, h: Math.max(sg.h, 0.6),
                  s: sg.s, c: sg.c, wd: sg.w, t: sg.t, p: sg.p });
      }
      skNodes.push(sl);
    }
    v.skHit = { xs: skXs, nodes: skNodes, links: linkHits, slices: slices,
                autoSlices: fl.autoSlices,
                born: bornM, died: diedM };
    drawCap(v, cap, b.x, b.y + b.h + labH + 10);
  };

  // 关键词共现网络：边权是文档级 NPMI，不是共现次数。
  // 主题视图只画该主题的高概率词，桥接视图按排他度选词、只留跨主题的边
  V.network = function (v) {
    var ctx = v.ctx;
    var nw = v.views.network;
    var hasSub = nw && nw.topics && nw.topics.length;
    if (!nw || (!hasSub && !(nw.nodes && nw.nodes.length))) {
      caption(v, L(v, '没有提供语料，无法统计共现',
                     'No corpus supplied, co-occurrence cannot be counted'), 20, 24);
      return;
    }
    var sel = v.netSel == null ? (hasSub ? '0' : 'g') : v.netSel;
    if (sel !== 'g' && !hasSub) { sel = 'g'; }
    var sub, tint;
    if (sel === 'g') {
      sub = nw.global || { nodes: nw.nodes, edges: nw.edges };
      tint = -1;
    } else {
      sub = nw.topics[Math.max(0, Math.min(parseInt(sel, 10) || 0, nw.topics.length - 1))];
      tint = parseInt(sel, 10) || 0;
    }
    var nodes = sub.nodes || [];
    var edges = sub.edges || [];
    if (!nodes.length) {
      caption(v, L(v, '这一档筛完没有词剩下，调低最小共现次数或换一档',
                     'Nothing left after filtering; lower the minimum count or switch the view'), 20, 24);
      return;
    }
    var dens = sub.density != null ? sub.density.toFixed(2) : '0.00';
    var crossN = 0, semOn = false;
    for (var ci = 0; ci < edges.length; ci++) {
      if (edges[ci][4]) { crossN += 1; }
      if (edges[ci].length > 5) { semOn = true; }
    }
    var semMin = (nw.semantic && nw.semantic.min != null) ? nw.semantic.min : 0.1;
    var cap = sel === 'g'
      ? capBox(v, L(v, '按频次与排他度取 ' + nodes.length + ' 词，' + edges.length
                     + ' 条边，其中跨主题 ' + crossN + ' 条，密度 ' + dens
                     + '，线宽为 NPMI 与语义余弦的融合'
                     + (semOn ? '，余弦低于 ' + semMin + ' 的边已略去' : ''),
                     'Top ' + nodes.length + ' terms by frequency and exclusivity, '
                     + edges.length + ' edges, ' + crossN + ' cross-topic, density ' + dens
                     + '; width blends NPMI with semantic cosine'), 40)
      : capBox(v, L(v, '主题 ' + (tint + 1) + ' 的 ' + nodes.length + ' 个高概率词，'
                     + edges.length + ' 条边，密度 ' + dens + '，线宽是 NPMI',
                     'Top ' + nodes.length + ' terms of topic ' + (tint + 1) + ', '
                     + edges.length + ' edges, density ' + dens + '; width is NPMI'), 40);
    // 全局网络按词的最强主题上色，底部补一块颜色图例；只列实际出现在网里的主题，
    // 把没进图的主题也写上去会让读者以为颜色空着是渲染漏了
    var legend = null;
    if (sel === 'g') {
      var seenT = {}, tOrder = [];
      for (var lt = 0; lt < nodes.length; lt++) {
        var kk = nodes[lt].k;
        if (!seenT[kk]) { seenT[kk] = 1; tOrder.push(kk); }
      }
      tOrder.sort(function (a, b3) { return a - b3; });
      var legendItems = [];
      for (var li = 0; li < tOrder.length; li++) {
        var tid = tOrder[li];
        var tName = (v.topics[tid] !== undefined) ? v.topics[tid] : (tid + 1);
        legendItems.push({
          label: L(v, '主题 ', 'Topic ') + tName,
          k: tid,
          color: v.palette[tid % v.palette.length]
        });
      }
      if (legendItems.length) {
        legend = legendBand(v, legendItems, 40, v.w - 40,
                            { swatch: 'dot', fontSize: 10, gapX: 22, rowH: 22, padY: 7 });
      }
    }
    var fsNw = v.fontScale || 1;
    var legGapNw = 12 * fsNw;
    var capGapNw = 10 * fsNw;
    var legH = legend ? legend.height : 0;
    var b = box(v, 40, VIEW_TOP, 40,
                (legend ? legGapNw + legH + capGapNw : 12 * fsNw) + cap.h + 12);
    // 网坐标由 Python 端的力导向布局给出，中心不落在原点，跨度也不定。
    // 原来按原点居中、半径取半短边，小语料的图会缩在角落里，导出成静态图后
    // 四周全是空白，也没法再滚轮拉近。这里改成按节点包围盒适配，
    // 两维用同一个缩放系数，词与词的相对位置不会被拉歪
    var minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
    for (var pi = 0; pi < nodes.length; pi++) {
      minX = Math.min(minX, nodes[pi].x); maxX = Math.max(maxX, nodes[pi].x);
      minY = Math.min(minY, nodes[pi].y); maxY = Math.max(maxY, nodes[pi].y);
    }
    var spanX = Math.max(maxX - minX, 1e-6);
    var spanY = Math.max(maxY - minY, 1e-6);
    // 标签最长六七个字，四周留 28 像素；缩放上限沿用半短边，
    // 只有两三个词时不能把它们放大成撑满画布的大圆点
    var k = Math.min((b.w - 56) / spanX, (b.h - 56) / spanY,
                     Math.min(b.w, b.h) / 2 - 6);
    var cx = b.x + b.w / 2 - (minX + maxX) / 2 * k;
    // 纵向贴顶而不是整网居中，节点最高处留在上沿附近
    var cy = b.y + 28 - minY * k;
    var px = function (x) { return cx + x * k; };
    var py = function (y) { return cy + y * k; };
    // 节点大小读语料频次，和文献计量的共现图谱同一口径：越大越是热点词。
    // 主题内概率只用于决定谁进这张网，不再改半径，否则同一批词换个视角就变大小
    var maxF = 1;
    for (var i = 0; i < nodes.length; i++) {
      maxF = Math.max(maxF, nodes[i].f);
    }
    var rad = function (n) {
      return 5 + 16 * Math.sqrt(Math.max(n.f, 0) / maxF);
    };
    // 主题档整网同色；全局档跨主题的边用深墨色，同主题的边压淡，桥接关系才跳出来
    var edgeColor = function (a, cross) {
      if (tint >= 0) { return v.palette[tint % v.palette.length]; }
      return cross ? v.S.labelInk : v.palette[a.k % v.palette.length];
    };

    // 点击选中的节点与它的邻居保持原色，其余节点和边压灰；悬停只加亮不加灰
    var selNode = -1, selEdge = -1, hovNode = -1, hovEdge = -1;
    if (!v.exportMode) {
      var mSelN = /^net-n:(\d+)$/.exec(v.vSel || '');
      if (mSelN) { selNode = parseInt(mSelN[1], 10); }
      var mSelE = /^net-e:(\d+)$/.exec(v.vSel || '');
      if (mSelE) { selEdge = parseInt(mSelE[1], 10); }
      var mHovN = /^net-n:(\d+)$/.exec(v.vHover || '');
      if (mHovN) { hovNode = parseInt(mHovN[1], 10); }
      var mHovE = /^net-e:(\d+)$/.exec(v.vHover || '');
      if (mHovE) { hovEdge = parseInt(mHovE[1], 10); }
    }
    if (selNode >= nodes.length) { selNode = -1; }
    if (hovNode >= nodes.length) { hovNode = -1; }
    var nbr = null, incEdge = {}, hovInc = {};
    if (selNode >= 0) {
      nbr = {}; nbr[selNode] = 1;
      for (var se0 = 0; se0 < edges.length; se0++) {
        var ee0 = edges[se0];
        if (ee0[0] === selNode || ee0[1] === selNode) {
          nbr[ee0[0]] = 1; nbr[ee0[1]] = 1; incEdge[se0] = 1;
        }
      }
    }
    if (hovNode >= 0) {
      for (var he0 = 0; he0 < edges.length; he0++) {
        var eh0 = edges[he0];
        if (eh0[0] === hovNode || eh0[1] === hovNode) { hovInc[he0] = 1; }
      }
    }

    ctx.lineCap = 'round';
    var edgeGeo = [];
    for (var e = 0; e < edges.length; e++) {
      var ed = edges[e];
      var A = nodes[ed[0]], B = nodes[ed[1]];
      if (!A || !B) { continue; }
      // 全局档的线宽读融合权重，即 NPMI 与语义余弦按五成五、四成五合成的那一列，
      // 主题档没有这一列，退回 NPMI 本身
      var base = ed.length > 5 ? ed[5] : ed[2];
      var wgt = Math.sqrt(Math.max(0, Math.min(1, base)));
      var cross = ed[4] ? 1 : 0;
      var a0, w0;
      if (tint >= 0) {
        a0 = 0.15 + 0.52 * wgt;
        w0 = 0.7 + 5.0 * wgt;
      } else if (cross) {
        // 桥接边穿越大半个画布，线宽再大就糊成一片，压到能看出走向为止
        a0 = 0.14 + 0.34 * wgt;
        w0 = 0.7 + 3.4 * wgt;
      } else {
        // 全局档的同主题边只作背景，压淡以免盖住跨主题的桥
        a0 = 0.05 + 0.26 * wgt;
        w0 = 0.5 + 3.5 * wgt;
      }
      var dimE = (selNode >= 0 && !incEdge[e]) || (selEdge >= 0 && selEdge !== e);
      if (dimE) {
        ctx.strokeStyle = ink(v, 0.055);
        ctx.globalAlpha = 1;
        ctx.lineWidth = 0.6;
      } else if (selEdge === e || hovEdge === e) {
        ctx.strokeStyle = v.S.labelInk;
        ctx.globalAlpha = 0.9;
        ctx.lineWidth = Math.max(w0, 2.2);
      } else if (selNode >= 0 && incEdge[e]) {
        ctx.strokeStyle = edgeColor(A, cross);
        ctx.globalAlpha = Math.min(0.95, a0 + 0.25);
        ctx.lineWidth = Math.max(w0, 1.8);
      } else if (hovInc[e]) {
        ctx.strokeStyle = edgeColor(A, cross);
        ctx.globalAlpha = Math.min(0.92, a0 * 1.7 + 0.16);
        ctx.lineWidth = Math.max(w0, 1.4);
      } else {
        ctx.strokeStyle = edgeColor(A, cross);
        ctx.globalAlpha = a0;
        ctx.lineWidth = w0;
      }
      var ax = px(A.x), ay = py(A.y), bx2 = px(B.x), by2 = py(B.y);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx2, by2);
      ctx.stroke();
      edgeGeo.push({ e: e, x1: ax, y1: ay, x2: bx2, y2: by2 });
    }
    ctx.globalAlpha = 1;

    // 词标签按频次从大到小摆放，先右后左再上下，与已有标签或节点相撞就换位置，
    // 四个方向都放不下就留白，宁可少标几个也不叠成一团。
    // 标签一律晚于节点绘制，圆不会切掉半截笔画；用白色描边代替白底矩形，
    // 相邻标签靠得近时不会互相切边
    ctx.font = v.fnt('500', 11);
    ctx.textBaseline = 'middle';
    var placed = [];
    var fontH = 12 * v.fontScale;
    function hits(rect) {
      // 外扩几像素再判碰撞，两个标签不重叠但贴边，读起来也是一团
      var f = { x: rect.x - 3, y: rect.y - 2, w: rect.w + 6, h: rect.h + 4 };
      for (var q = 0; q < placed.length; q++) {
        var o = placed[q];
        if (!(f.x + f.w < o.x || o.x + o.w < f.x ||
              f.y + f.h < o.y || o.y + o.h < f.y)) { return true; }
      }
      for (var q2 = 0; q2 < nodes.length; q2++) {
        var nn = nodes[q2];
        var nX = px(nn.x), nY = py(nn.y);
        var dx = nX - Math.max(f.x, Math.min(nX, f.x + f.w));
        var dy = nY - Math.max(f.y, Math.min(nY, f.y + f.h));
        if (dx * dx + dy * dy < (rad(nn) + 3) * (rad(nn) + 3)) { return true; }
      }
      return false;
    }
    var drawLabels = function () {
      var seq = nodes.map(function (n, i) { return i; });
      seq.sort(function (a, b) { return nodes[b].f - nodes[a].f; });
      for (var s = 0; s < seq.length; s++) {
        var node = nodes[seq[s]];
        var nx = px(node.x), ny = py(node.y), rr = rad(node);
        var tw = ctx.measureText(node.t).width;
        var cand = [
          { x: nx + rr + 6, y: ny - fontH / 2, w: tw, h: fontH },
          { x: nx - rr - 6 - tw, y: ny - fontH / 2, w: tw, h: fontH },
          { x: nx - tw / 2, y: ny - rr - 3 - fontH, w: tw, h: fontH },
          { x: nx - tw / 2, y: ny + rr + 3, w: tw, h: fontH }
        ];
        for (var c2 = 0; c2 < cand.length; c2++) {
          var r = cand[c2];
          if (r.x < b.x || r.x + r.w > b.x + b.w) { continue; }
          if (r.y < b.y || r.y + r.h > b.y + b.h) { continue; }
          if (hits(r)) { continue; }
          placed.push(r);
          var faded = selNode >= 0 && !nbr[seq[s]];
          ctx.textAlign = 'left';
          ctx.lineJoin = 'round';
          ctx.lineWidth = 3;
          ctx.strokeStyle = v.S.pageBg;
          if (!faded) { ctx.strokeText(node.t, r.x, r.y + r.h / 2); }
          ctx.fillStyle = faded ? ink(v, 0.28) : v.S.labelInk;
          ctx.fillText(node.t, r.x, r.y + r.h / 2);
          break;
        }
      }
    };
    var pts = [];
    for (var n3 = 0; n3 < nodes.length; n3++) {
      // 主题视图整张网就属于一个主题，统一用该主题色；全局视图按词的最强主题上色
      var nd3 = nodes[n3];
      var lone3 = nd3.d === 0;
      var dimN = selNode >= 0 && !nbr[n3];
      var nx3 = px(nd3.x), ny3 = py(nd3.y);
      var rr3 = rad(nd3) * (lone3 ? 0.78 : 1);
      ctx.fillStyle = dimN ? ink(v, 0.17)
                    : (tint >= 0 ? v.palette[tint % v.palette.length]
                                 : v.palette[nd3.k % v.palette.length]);
      // 没连边的词淡一些、小一圈，读者先看网，再看边缘的散点
      ctx.globalAlpha = dimN ? 0.75 : (lone3 ? 0.42 : 0.9);
      ctx.beginPath();
      ctx.arc(nx3, ny3, rr3, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
      // 选中节点、它的邻居与悬停节点各描一圈，选中环最实
      if (!v.exportMode) {
        var ringR = 0, ringA = 0, ringW = 0;
        if (selNode === n3) { ringR = rr3 + 3.4; ringA = 1; ringW = 2.4; }
        else if (selNode >= 0 && nbr[n3]) { ringR = rr3 + 2.4; ringA = 0.55; ringW = 1.4; }
        else if (hovNode === n3) { ringR = rr3 + 2.6; ringA = 0.68; ringW = 1.8; }
        if (ringR > 0) {
          ctx.globalAlpha = ringA;
          ctx.strokeStyle = v.S.labelInk;
          ctx.lineWidth = ringW;
          ctx.beginPath();
          ctx.arc(nx3, ny3, ringR, 0, Math.PI * 2);
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      }
      pts.push({ x: nx3, y: ny3, r: rr3, idx: n3 });
    }
    v.nwHit = { pts: pts, nodes: nodes, edges: edges, edgeGeo: edgeGeo,
                hasSem: semOn, globalView: sel === 'g', topic: tint };
    drawLabels();
    if (legend) {
      var lTopNw = b.y + b.h + legGapNw;
      drawLegendPanel(v, legend, b.x, lTopNw, b.w, legend.height);
      drawLegendBand(v, legend, lTopNw, { swatch: 'dot', fontSize: 10 });
      drawCap(v, cap, b.x, lTopNw + legend.height + capGapNw);
    } else {
      drawCap(v, cap, b.x, b.y + b.h + 12 * fsNw);
    }
  };

  // ---------- 词云 ----------

  // 形状只决定词的落点能不能放，词本身永远水平排，中文竖排或斜排都读不了
  V.shapeNames = ['circle', 'square', 'rounded', 'star', 'heart', 'triangle', 'cloud'];
  V.shapeLabel = {
    zh: { circle: '圆形', square: '方形', rounded: '圆角方', star: '星形',
          heart: '心形', triangle: '三角形', cloud: '云朵' },
    en: { circle: 'Circle', square: 'Square', rounded: 'Rounded', star: 'Star',
          heart: 'Heart', triangle: 'Triangle', cloud: 'Cloud' }
  };

  function inPoly(pts, x, y) {
    var inside = false;
    for (var i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      var xi = pts[i][0], yi = pts[i][1], xj = pts[j][0], yj = pts[j][1];
      if (((yi > y) !== (yj > y)) &&
          (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) { inside = !inside; }
    }
    return inside;
  }

  function polygon(n, phase) {
    var pts = [];
    for (var i = 0; i < n; i++) {
      var a = phase + i * 2 * Math.PI / n;
      pts.push([Math.cos(a), Math.sin(a)]);
    }
    return pts;
  }

  var STAR = (function () {
    var pts = [];
    for (var i = 0; i < 10; i++) {
      var a = -Math.PI / 2 + i * Math.PI / 5;
      var rr = i % 2 ? 0.44 : 1;
      pts.push([Math.cos(a) * rr, Math.sin(a) * rr]);
    }
    return pts;
  })();

  var TRI = [[0, -1], [0.92, 0.72], [-0.92, 0.72]];
  var HEX = polygon(6, Math.PI / 6);

  // u、v 已按正方形归一化到 [-1,1]，y 轴向下
  function inShape(name, u, v) {
    if (name === 'square') { return Math.abs(u) <= 1 && Math.abs(v) <= 1; }
    if (name === 'rounded') {
      if (Math.abs(u) > 1 || Math.abs(v) > 1) { return false; }
      var qx = Math.max(Math.abs(u) - 0.6, 0), qy = Math.max(Math.abs(v) - 0.6, 0);
      return qx * qx + qy * qy <= 0.16;
    }
    if (name === 'star') { return inPoly(STAR, u, v); }
    if (name === 'triangle') { return inPoly(TRI, u, v); }
    if (name === 'cloud') {
      // 五个鼓包拼一朵云，底部留一条平边
      var puffs = [[-0.52, -0.18, 0.42], [0.0, -0.42, 0.52], [0.5, -0.16, 0.44],
                   [-0.28, 0.26, 0.4], [0.3, 0.28, 0.4]];
      for (var i = 0; i < puffs.length; i++) {
        var dx = u - puffs[i][0], dy = v - puffs[i][1];
        if (dx * dx + dy * dy <= puffs[i][2] * puffs[i][2]) { return true; }
      }
      return Math.abs(u) <= 0.9 && v >= 0.1 && v <= 0.66;
    }
    if (name === 'heart') {
      // 心形隐函数 (x²+y²-1)³ ≤ x²y³ 的包围盒是 x∈[-1.14,1.14]、y∈[-1.10,1.24]，
      // 直接按单位正方形取会切掉两个顶瓣，看着像个尖朝下的水滴
      var x = u * 1.14, y = 0.07 - v * 1.17;
      var t = x * x + y * y - 1;
      return t * t * t - x * x * y * y * y <= 0;
    }
    if (name === 'hex') { return inPoly(HEX, u, v); }
    return u * u + v * v <= 1;
  }

  // 一个词云的全部落位：按权重从大到小，从中心一圈圈往外找空位。
  // 命中判定用 4 像素的占位网格，形状外的格子先标成占用，放过的词再把框覆盖的格子标上，
  // 逐对比较矩形在中文短词上也能用，但词一多就慢，网格一次查一片格子更快也更稳
  function layoutCloud(v, terms, area, shapeName, maxFs, minFs) {
    var ctx = v.ctx;
    var cx = area.x + area.w / 2, cy = area.y + area.h / 2;
    var R = Math.min(area.w, area.h) / 2 * 0.99;
    var placed = [];
    if (!terms || !terms.length) { return placed; }

    var G = 4;
    var gw = Math.max(8, Math.ceil(2 * R / G));
    var ox = cx - gw * G / 2, oy = cy - gw * G / 2;
    var grid = new Uint8Array(gw * gw);
    for (var gy = 0; gy < gw; gy++) {
      for (var gx = 0; gx < gw; gx++) {
        var px = ox + (gx + 0.5) * G, py = oy + (gy + 0.5) * G;
        var u = (px - cx) / R, w = (py - cy) / R;
        if (!inShape(shapeName, u, w)) { grid[gy * gw + gx] = 1; }
      }
    }
    function cellRange(rect) {
      var x0 = Math.floor((rect.x - ox) / G), x1 = Math.floor((rect.x + rect.w - ox) / G);
      var y0 = Math.floor((rect.y - oy) / G), y1 = Math.floor((rect.y + rect.h - oy) / G);
      if (x0 < 0 || y0 < 0 || x1 >= gw || y1 >= gw) { return null; }
      return [x0, y0, x1, y1];
    }
    function isFree(rect) {
      var r = cellRange(rect);
      if (!r) { return false; }
      for (var y = r[1]; y <= r[3]; y++) {
        for (var x = r[0]; x <= r[2]; x++) {
          if (grid[y * gw + x]) { return false; }
        }
      }
      return true;
    }
    function occupy(rect) {
      var r = cellRange(rect);
      if (!r) { return; }
      for (var y = r[1]; y <= r[3]; y++) {
        for (var x = r[0]; x <= r[2]; x++) { grid[y * gw + x] = 1; }
      }
    }

    var wmax = terms[0].w || 1;
    var wmin = terms[terms.length - 1].w || wmax;
    var lmin = Math.log(Math.max(wmin, wmax * 1e-4));
    var lmax = Math.log(wmax);
    var span = Math.max(lmax - lmin, 1e-9);
    for (var i = 0; i < terms.length; i++) {
      var it = terms[i];
      var t = 1 - (Math.log(Math.max(it.w, wmax * 1e-4)) - lmin) / span;
      var fs = minFs + (maxFs - minFs) * Math.pow(Math.max(1 - t, 0), 1.25);
      // 字号按格子尺寸定，不再乘界面字号档位：词云的大小本身在编码权重，
      // 跟着档位再放大会把格子挤爆。fnt 内部会乘 fontScale，先除回去
      ctx.font = v.fnt('700', fs / (v.fontScale || 1));
      var tw = ctx.measureText(it.t).width;
      var bh = fs * 1.02;
      var pad = Math.max(1.4, fs * 0.08);
      var bw = tw + pad * 2, bhh = bh + pad * 2;
      if (bw > 2 * R || bhh > 2 * R) { continue; }
      var spot = null;
      // 半径步长按词高走，角度步长按周长走，外圈自动变密，不会在大半径处漏掉空位
      var rStep = Math.max(2.5, bhh * 0.55);
      for (var rr = 0; rr <= R * 1.02 && !spot; rr += rStep) {
        var steps = rr < 1e-6 ? 1 : Math.max(8, Math.ceil(2 * Math.PI * rr / Math.max(6, bw * 0.42)));
        var phase = i * 0.7;
        for (var s = 0; s < steps; s++) {
          var ang = phase + s * 2 * Math.PI / steps;
          var x = cx + Math.cos(ang) * rr;
          var y = cy + Math.sin(ang) * rr * 0.92;
          var rect = { x: x - bw / 2, y: y - bhh / 2, w: bw, h: bhh };
          if (!isFree(rect)) { continue; }
          spot = { x: x, y: y, rect: rect };
          break;
        }
      }
      if (!spot) { continue; }
      occupy(spot.rect);
      placed.push({ t: it.t, x: spot.x, y: spot.y, fs: fs, w: it.w, rect: spot.rect });
    }
    return placed;
  }

  // 一个主题一格的词云，画在给定矩形里，导出单主题时也走这条
  V.inShape = inShape;
  V.layoutCloud = layoutCloud;
  V.drawCloudCell = function (v, ctx, topic, cell, shapeName, opts) {
    var data = (v.views.cloud && v.views.cloud.topics) || [];
    var terms = data[topic] || [];
    var area = { x: cell.x, y: cell.y + (opts && opts.header ? 22 : 0),
                 w: cell.w, h: cell.h - (opts && opts.header ? 22 : 0) };
    var maxFs = Math.min(area.w, area.h) * (opts && opts.maxScale ? opts.maxScale : 0.24);
    var minFs = Math.max(8, maxFs * 0.11);
    // 格子小的时候，把 60 个词硬塞进去每个都只有八九像素，等于谁也读不出来；
    // 按面积定上限，一格里大约每 1600 平方像素一个词，最少留 12 个
    var cap = Math.round(area.w * area.h / 1600);
    cap = Math.max(12, Math.min(cap, terms.length));
    terms = terms.slice(0, cap);
    // 词少了字号下限跟着抬，最小的那几个也还看得清
    if (cap < 30) { minFs = Math.max(minFs, maxFs * 0.26); }
    var placed = layoutCloud(v, terms, area, shapeName || 'circle', maxFs, minFs);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    var color = v.palette[topic % v.palette.length];
    for (var i = 0; i < placed.length; i++) {
      var p = placed[i];
      var t = i / Math.max(placed.length - 1, 1);
      ctx.font = v.fnt('700', p.fs / (v.fontScale || 1));
      // 大词取主题色，小词往墨色退化，一格里颜色深浅本身也带出权重
      ctx.fillStyle = i === 0 ? color : mixInk(v, color, Math.min(0.75, 0.12 + t * 0.7));
      ctx.fillText(p.t, p.x, p.y);
    }
    return placed;
  };

  function mixInk(v, hex, t) {
    var a = parseHex(hex), b = parseHex(v.S.labelInk || '#33455e');
    if (!a || !b) { return hex; }
    var f = function (i) { return Math.round(a[i] + (b[i] - a[i]) * t); };
    return 'rgb(' + f(0) + ',' + f(1) + ',' + f(2) + ')';
  }

  function parseHex(h) {
    var m = /^#([0-9a-f]{6})$/i.exec(h || '');
    if (!m) { return null; }
    var n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  // amt 为正往白走，为负往黑走，用来给色带做纵向明度渐变
  function shade(hex, amt) {
    var c = parseHex(hex);
    if (!c) { return hex; }
    var to = amt >= 0 ? 255 : 0, p = Math.abs(amt);
    var f = function (i) { return Math.round(c[i] + (to - c[i]) * p); };
    return 'rgb(' + f(0) + ',' + f(1) + ',' + f(2) + ')';
  }

  // 圆角路径，用来把整块色带裁成圆角卡片，canvas 自带的 roundRect 旧内核没有
  function roundPath(ctx, x, y, w, h, r) {
    var rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  // 多主题同屏：按主题数切格子，每格一个词云，格头写主题号与占比
  V.cloud = function (v) {
    var ctx = v.ctx;
    var data = (v.views.cloud && v.views.cloud.topics) || [];
    var n = data.length;
    if (!n) {
      caption(v, L(v, '没有可用的主题词分布', 'No topic-term distribution available'), 20, 24);
      return;
    }
    var cap = capBox(v, L(v, '字号按该词在主题内的概率非线性映射，权重越大越靠中心；'
                            + '形状由工具栏下拉框切换，导出时每个主题单独出一张',
                            'Font size follows term probability; heavier terms sit nearer the centre; '
                            + 'export writes one PNG per topic'), 26);
    var b = box(v, 26, VIEW_TOP, 26, cap.h + 30);
    var cols = Math.ceil(Math.sqrt(n));
    var rows = Math.ceil(n / cols);
    var cw = b.w / cols, ch = b.h / rows;
    var gap = Math.min(14, cw * 0.06);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (var i = 0; i < n; i++) {
      var col = i % cols, row = Math.floor(i / cols);
      var cell = { x: b.x + col * cw + gap / 2, y: b.y + row * ch + gap / 2,
                   w: cw - gap, h: ch - gap };
      ctx.strokeStyle = ink(v, 0.10);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cell.x, cell.y);
      ctx.lineTo(cell.x + cell.w, cell.y);
      ctx.lineTo(cell.x + cell.w, cell.y + cell.h);
      ctx.lineTo(cell.x, cell.y + cell.h);
      ctx.closePath();
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.fillStyle = v.palette[i % v.palette.length];
      ctx.beginPath();
      ctx.arc(cell.x + 9, cell.y + 12, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = v.S.labelInk;
      ctx.font = v.fnt('600', 11);
      ctx.fillText(L(v, '主题 ', 'Topic ') + v.topics[i] + '  '
                   + v.shareOf(i).toFixed(1) + '%', cell.x + 18, cell.y + 13);

      V.drawCloudCell(v, ctx, i, { x: cell.x, y: cell.y + 34, w: cell.w, h: cell.h - 34 },
                      v.shapeName, { maxScale: 0.24 });
    }
    drawCap(v, cap, b.x, b.y + b.h + 12);
  };

  // ---------- 命中检测与提示 ----------
  // 指针位置已由主查看器反变换回画布坐标，这里按当前页签读对应视图登记的数据
  function distSeg(px0, py0, x1, y1, x2, y2) {
    var dx = x2 - x1, dy = y2 - y1;
    var len2 = dx * dx + dy * dy;
    var t = len2 > 0 ? ((px0 - x1) * dx + (py0 - y1) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    var qx = x1 + t * dx, qy = y1 + t * dy;
    return Math.sqrt((px0 - qx) * (px0 - qx) + (py0 - qy) * (py0 - qy));
  }

  function topicName(v, idx) {
    return (v.topics && v.topics[idx] !== undefined) ? v.topics[idx] : (idx + 1);
  }

  V.hitAt = function (v, x, y) {
    var kind = v.viewKind;
    if (kind === 'sim') {
      var hs = v.simHit;
      if (!hs || !hs.n) { return null; }
      var c = Math.floor((x - hs.ox) / hs.cw), r = Math.floor((y - hs.oy) / hs.cw);
      if (c < 0 || r < 0 || c >= hs.n || r >= hs.n) { return null; }
      var val = hs.mat[r][c];
      var tr = L(v, '主题 ', 'Topic ') + v.topics[r];
      var tc = L(v, '主题 ', 'Topic ') + v.topics[c];
      return { key: 'sim:' + r + ':' + c,
               html: tipHtml(tr + ' × ' + tc,
                 [L(v, '相似度 ', 'Similarity ') + num(val, 4),
                  L(v, 'JS 散度 ', 'JS divergence ') + num(Math.max(0, 1 - val), 4)]) };
    }
    if (kind === 'cluster') {
      var hc = v.clHit;
      if (!hc) { return null; }
      for (var i = 0; i < hc.n; i++) {
        var cy = hc.pyL((i + 0.5) / hc.n);
        var ddx = x - (hc.bx - 10), ddy = y - cy;
        var row = hc.rows[i];
        var inLabel = x >= hc.bx - 18 - row.w && x <= hc.bx - 4 && Math.abs(y - cy) <= 8;
        if (ddx * ddx + ddy * ddy <= 81 || inLabel) {
          var ti = hc.leaves[i];
          var terms = (v.topTerms && v.topTerms[ti]) ? v.topTerms[ti] : [];
          return { key: 'cl-leaf:' + i,
                   html: tipHtml(row.label,
                     [L(v, '占比 ', 'Share ') + v.shareOf(ti).toFixed(1) + '%',
                      terms.length ? terms.join(' · ') : '']) };
        }
      }
      var bs = -1, bd = 7;
      for (var s = 0; s < hc.segs.length; s++) {
        var q = hc.segs[s];
        var dd = distSeg(x, y, hc.pxH(q[1]), hc.pyL(q[0]), hc.pxH(q[3]), hc.pyL(q[2]));
        if (dd < bd) { bd = dd; bs = s; }
      }
      if (bs >= 0) {
        var qq = hc.segs[bs];
        return { key: 'cl-seg:' + bs,
                 html: tipHtml(L(v, '层次合并枝', 'Dendrogram branch'),
                   [L(v, '并合高度 ', 'Merge height ') + Math.max(qq[1], qq[3]).toFixed(3)]) };
      }
      return null;
    }
    if (kind === 'docmap') {
      var hd = v.dmHit;
      if (!hd || !hd.n) { return null; }
      var best = -1, bestP = -1;
      var reach = hd.rad + 4;
      for (var d = 0; d < hd.n; d++) {
        var dx0 = x - (hd.ox + hd.xs[d] * hd.k);
        var dy0 = y - (hd.oy - hd.dm.y[d] * hd.k);
        if (dx0 * dx0 + dy0 * dy0 <= reach * reach && hd.prio[d] > bestP) {
          bestP = hd.prio[d]; best = d;
        }
      }
      if (best < 0) { return null; }
      var dm = hd.dm;
      var docNo = (dm.index && dm.index[best] !== undefined) ? dm.index[best] + 1 : best + 1;
      var rows = [L(v, '主题 ', 'Topic ') + topicName(v, dm.topic[best]) +
                  ' · ' + L(v, '置信度 ', 'confidence ') + (dm.conf[best] * 100).toFixed(1) + '%'];
      if (dm.theta && dm.theta[best]) {
        var th = dm.theta[best];
        var ord = th.map(function (p, ti) { return { p: p, t: ti }; });
        ord.sort(function (a, b) { return b.p - a.p; });
        var parts = [];
        for (var oi = 0; oi < Math.min(3, ord.length); oi++) {
          if (ord[oi].p <= 0.0005) { continue; }
          parts.push('T' + topicName(v, ord[oi].t) + ' ' + (ord[oi].p * 100).toFixed(1) + '%');
        }
        if (parts.length) { rows.push(L(v, '分布 ', 'Mix ') + parts.join(' · ')); }
      }
      return { key: 'doc:' + best,
               html: tipHtml(L(v, '文档 #', 'Document #') + docNo, rows) };
    }
    if (kind === 'flow' && v.fsHit) {
      var fs = v.fsHit;
      if (fs.single) {
        if (x < fs.bx - 6 || x > fs.bx + fs.bw + 6) { return null; }
        if (y < fs.top - 4 || y > fs.cum[fs.cum.length - 1] + 6) { return null; }
        for (var j = 0; j < fs.k; j++) {
          if (y >= fs.cum[j] - 2 && y <= fs.cum[j + 1] + 2) {
            var nd = (fs.nodes && fs.nodes[j]) || {};
            var code = (nd.p === undefined ? j : nd.p);
            return { key: 'fs:' + j,
                     html: tipHtml('T' + code,
                       [L(v, '占比 ', 'Share ') + ((nd.s || 0) * 100).toFixed(1) + '%']) };
          }
        }
        return null;
      }
      if (x < fs.x0 - 6 || x > fs.x1 + 6 || y < fs.top - 4 || y > fs.bot + 4) { return null; }
      var pos = (x - fs.x0) / Math.max(fs.x1 - fs.x0, 1e-6) * (fs.n - 1);
      pos = Math.max(0, Math.min(fs.n - 1, pos));
      var i0 = Math.min(Math.floor(pos), fs.n - 2), fr = fs.n > 1 ? pos - i0 : 0;
      for (var j2 = 0; j2 < fs.k; j2++) {
        var b0 = fs.bounds[j2][i0] * (1 - fr) + fs.bounds[j2][i0 + 1] * fr;
        var b1 = fs.bounds[j2 + 1][i0] * (1 - fr) + fs.bounds[j2 + 1][i0 + 1] * fr;
        var yTop = fs.top + fs.hgt * (1 - b1), yBot = fs.top + fs.hgt * (1 - b0);
        if (yBot - yTop < 0.4) { continue; }
        if (y >= yTop - 1.5 && y <= yBot + 1.5) {
          var si = Math.max(0, Math.min(fs.n - 1, Math.round(pos)));
          var nd2 = (fs.nodes[si] && fs.nodes[si][j2]) || {};
          var code2 = (nd2.p === undefined ? j2 : nd2.p);
          return { key: 'fs:' + j2,
                   html: tipHtml('T' + code2,
                     [sliceText(v, fs, si) + L(v, ' 占比 ', ' share ') +
                      ((nd2.s || 0) * 100).toFixed(1) + '%']) };
        }
      }
      return null;
    }
    if (kind === 'network') {
      var nw = v.nwHit;
      if (!nw) { return null; }
      var bn = -1;
      for (var p = 0; p < nw.pts.length; p++) {
        var pt = nw.pts[p];
        var rx0 = x - pt.x, ry0 = y - pt.y;
        var rr = pt.r + 4;
        if (rx0 * rx0 + ry0 * ry0 <= rr * rr && p > bn) { bn = p; }
      }
      if (bn >= 0) {
        var ndn = nw.nodes[bn];
        var rowsN = [];
        if (nw.globalView) {
          rowsN.push(L(v, '主题 ', 'Topic ') + topicName(v, ndn.k));
        } else {
          rowsN.push(L(v, '当前主题', 'Current topic ') + topicName(v, nw.topic));
          if (ndn.k !== nw.topic) {
            rowsN.push(L(v, '全模型最强主题', 'Strongest topic overall ') +
                       topicName(v, ndn.k));
          }
        }
        rowsN.push(L(v, '频次 ', 'Frequency ') + ndn.f,
                   L(v, '连边 ', 'Degree ') + ndn.d);
        return { key: 'net-n:' + bn, html: tipHtml(ndn.t, rowsN) };
      }
      var be = -1, bed = 6;
      for (var ge = 0; ge < nw.edgeGeo.length; ge++) {
        var eg = nw.edgeGeo[ge];
        if (x < Math.min(eg.x1, eg.x2) - 6 || x > Math.max(eg.x1, eg.x2) + 6 ||
            y < Math.min(eg.y1, eg.y2) - 6 || y > Math.max(eg.y1, eg.y2) + 6) { continue; }
        var de = distSeg(x, y, eg.x1, eg.y1, eg.x2, eg.y2);
        if (de < bed) { bed = de; be = eg.e; }
      }
      if (be >= 0) {
        var edg = nw.edges[be];
        var na = nw.nodes[edg[0]], nb = nw.nodes[edg[1]];
        if (na && nb) {
          var rowsE = [L(v, 'NPMI ', 'NPMI ') + Number(edg[2]).toFixed(3),
                       L(v, '共现 ', 'Co-occurrence ') + edg[3] + L(v, ' 篇', ' docs')];
          if (edg.length > 5) {
            rowsE.push(L(v, '融合权重 ', 'Blended ') + Number(edg[5]).toFixed(3));
          }
          if (edg.length > 6 && Number(edg[6]) > 0) {
            rowsE.push(L(v, '语义余弦 ', 'Semantic cosine ') + Number(edg[6]).toFixed(3));
          }
          if (edg[4]) { rowsE.push(L(v, '跨主题边', 'Cross-topic edge')); }
          return { key: 'net-e:' + be, html: tipHtml(na.t + ' — ' + nb.t, rowsE) };
        }
      }
      return null;
    }
    if (kind === 'flow' && v.skHit) {
      var sk = v.skHit;
      for (var c2 = 0; c2 < sk.nodes.length; c2++) {
        for (var t3 = 0; t3 < sk.nodes[c2].length; t3++) {
          var sn = sk.nodes[c2][t3];
          if (x >= sn.x - 2 && x <= sn.x + sn.w + 2 &&
              y >= sn.y - 2 && y <= sn.y + sn.h + 2) {
            var ky = c2 + ':' + t3;
            var rowsS = [L(v, '占比 ', 'Share ') + (sn.s * 100).toFixed(1) + '%'];
            if (sk.born[ky]) { rowsS.push(L(v, '本段新生', 'Born in this stage')); }
            else if (sk.died[ky]) { rowsS.push(L(v, '下段消亡', 'Ends after this stage')); }
            else if (c2 > 0) { rowsS.push(L(v, '延续自上一段', 'Continued from previous stage')); }
            return { key: 'sk-n:' + c2 + ':' + t3,
                     html: tipHtml(sliceText(v, sk, c2) + ' · ' + L(v, '主题 ', 'Topic ') +
                                   (sn.t + 1) + (sn.wd ? ' ' + sn.wd : ''), rowsS) };
          }
        }
      }
      for (var le = 0; le < sk.links.length; le++) {
        var lk = sk.links[le];
        if (x < lk.x0 - 2 || x > lk.x1 + 2) { continue; }
        var tt = (x - lk.x0) / Math.max(lk.x1 - lk.x0, 1e-6);
        var ss = tt * tt * (3 - 2 * tt);
        var topY = lk.ya + (lk.yb - lk.ya) * ss;
        var botY = topY + lk.wa + (lk.wb - lk.wa) * ss;
        if (y >= topY - 2 && y <= botY + 2) {
          var src = sk.nodes[lk.c] && sk.nodes[lk.c][lk.i];
          var dst = sk.nodes[lk.c + 1] && sk.nodes[lk.c + 1][lk.j];
          var stxt = src ? ('T' + (src.t + 1) + (src.wd ? ' ' + src.wd : '')) : ('T' + (lk.i + 1));
          var dtxt = dst ? ('T' + (dst.t + 1) + (dst.wd ? ' ' + dst.wd : '')) : ('T' + (lk.j + 1));
          return { key: 'sk-l:' + lk.e,
                   html: tipHtml(stxt + ' → ' + dtxt,
                     [sliceText(v, sk, lk.c) + ' → ' + sliceText(v, sk, lk.c + 1),
                      L(v, '流量占比 ', 'Band share ') + (lk.weight * 100).toFixed(1) + '%',
                      L(v, '对齐相似度 ', 'Alignment similarity ') + Number(lk.sim).toFixed(3)]) };
        }
      }
      return null;
    }
    return null;
  };

  V.render = function (v, kind) {
    v.capRect = null;
    v.viewHits = [];
    v.viewKind = kind;
    v.simHit = null; v.clHit = null; v.dmHit = null; v.fsHit = null;
    v.skHit = null; v.nwHit = null;
    if (kind === 'sim') { return V.sim(v); }
    if (kind === 'cluster') { return V.cluster(v); }
    if (kind === 'docmap') { return V.docmap(v); }
    if (kind === 'flow') { return V.flow(v); }
    if (kind === 'network') { return V.network(v); }
    if (kind === 'cloud') { return V.cloud(v); }
  };

  // 页头与页脚的文案：每张图各说各的，切页签整组替换，避免把气泡图的说明带到别的图
  V.head = function (kind, lang, views) {
    var zh = lang !== 'en';
    if (kind === 'sim') {
      return zh
        ? { title: '主题相似度', subtitle: '格值为 1 减主题词分布的 JS 散度，对角线为 1',
            caption: '注：行列都是主题，1 表示同一分布，0 表示两主题用词完全不重叠' }
        : { title: 'Topic Similarity', subtitle: 'Cell is 1 minus the JS divergence of the two topic-term distributions',
            caption: 'Note: rows and columns are topics; 1 means the same distribution, 0 means disjoint wording' };
    }
    if (kind === 'cluster') {
      return zh
        ? { title: '层次聚类图', subtitle: '平均连接层次聚类，横轴是归一化合并高度',
            caption: '注：每行是一个主题，越靠右才并到一起，说明两者用词越不像' }
        : { title: 'Topic Dendrogram', subtitle: 'Average-linkage dendrogram over topic-term distributions',
            caption: 'Note: one row per topic; a merge further right means less similar wording' };
    }
    if (kind === 'docmap') {
      return zh
        ? { title: '文档主题分布', subtitle: '每篇文档的主题向量经UMAP降到二维，颜色是它最可能的主题',
            caption: '注：点的透明度是归属置信度，越透说明该文档的主题归属越含糊' }
        : { title: 'Document Map', subtitle: 'Documents projected by UMAP; colour is the dominant topic',
            caption: 'Note: opacity is assignment confidence' };
    }
    if (kind === 'flow') {
      var single = ((views && views.flow && views.flow.mode) || 'aligned') === 'single';
      if (single) {
        return zh
          ? { title: '主题演变', subtitle: '单模型口径的色带河流，色带宽度是该主题在该段的平均占比，各段之和恒为一',
              caption: '注：横轴是时间切片，从下到上按主题堆叠，只有强弱迁移，没有生灭' }
          : { title: 'Topic Evolution', subtitle: 'Stream chart from one model; ribbon width is the topic share per slice',
              caption: 'Note: slices run along x; the stack keeps the topic order; no births or deaths' };
      }
      return zh
        ? { title: '主题演变', subtitle: '每段单独训练一个模型，按主题高频词的余弦相似度跨段对齐',
            caption: '注：节点是某段的一个主题，连线是跨段匹配，虚线框标出新生与消亡' }
        : { title: 'Topic Evolution', subtitle: 'One model per stage, topics realigned by cosine similarity',
            caption: 'Note: nodes are stage topics; dashed boxes mark births and deaths' };
    }
    if (kind === 'network') {
      return zh
        ? { title: '关键词共现', subtitle: '边权由文档级 NPMI 与词向量余弦融合，只画正相关',
            caption: '注：默认看单个主题内部的词网，切到全局网络看跨主题桥接；线宽不读出现次数' }
        : { title: 'Term Co-occurrence', subtitle: 'Edge weight blends document-level NPMI with semantic cosine',
            caption: 'Note: default is one topic network; switch to the global view for cross-topic bridges' };
    }
    if (kind === 'cloud') {
      return zh
        ? { title: '主题词云', subtitle: '一格一个主题，字号是词在该主题内的权重',
            caption: '注：格头写主题号与占比，格子按主题数自动切分' }
        : { title: 'Topic Clouds', subtitle: 'One cell per topic; font size is the term weight within the topic',
            caption: 'Note: each cell header gives the topic number and share' };
    }
    return null;
  };

  // 右侧说明栏的文字：每个视图讲清看什么、口径是什么
  V.note = function (kind, lang, views) {
    var zh = lang !== 'en';
    var meta = (views && views.meta) || {};
    if (kind === 'sim') {
      return zh ? '格子数值是 1 减去两主题词分布的 JS 散度，对角线是同一主题，恒为 1。'
                + '载荷里存的距离是散度的平方根，图上先平方还原成散度。散度越小两个主题越像，'
                + '自然对数下上限约 0.693，所以格子值不会低于约 0.307。'
                + '散度对概率分布定义，只看方向不看配比的余弦不适合这里。'
                : 'Cell value is 1 minus the Jensen-Shannon divergence of two topic-term distributions; '
                + 'the payload stores its square root, so the grid squares it back. With natural logs '
                + 'the divergence tops out near 0.693, hence cells never fall below about 0.307. '
                + 'Larger cells mean closer wording on the whole probability vector.';
    }
    if (kind === 'cluster') {
      return zh ? '平均连接层次聚类，横轴是归一化合并高度。并合点越靠右，说明两类主题'
                + '要到很晚才归为一支，彼此越不像。'
                : 'Average-linkage dendrogram; a merge further right means the branches stayed apart longer.';
    }
    if (kind === 'docmap') {
      var n = (views && views.docmap && views.docmap.total) || meta.docs || 0;
      return zh ? '共 ' + n + ' 篇文档的主题向量经 UMAP 降到二维，每个点是一篇文档，'
                + '颜色是它最可能的主题，透明度是归属置信度。'
                : n + ' documents projected by UMAP; colour is the dominant topic.';
    }
    if (kind === 'flow') {
      var fm = (views && views.flow && views.flow.mode) || 'aligned';
      if (fm === 'single') {
        return zh ? '单模型口径画成色带河流：横轴是切片，色带宽度是该主题在该段的平均占比，'
                  + '各段之和恒为1，所以一条变宽必然挤压其余。主题身份固定，只有强弱迁移，没有生灭。'
                  + '要看主题内容的出现与消失，得换成分阶段训练再对齐的口径，那张画成桑基。'
                  : 'Single-model mode is drawn as a stream: ribbon width is the topic share, '
                  + 'each slice sums to 1, so a widening band squeezes the rest. No births or deaths.';
      }
      var th = (((views && views.meta && views.meta.threshold) || 0)).toFixed(2);
      return zh ? '每段单独训练一个模型，主题号跨段没有意义，所以按主题高频词的余弦相似度重新对齐，'
                + '相似度≥' + th + '才连线。没有入边的主题是本段新生，没有出边的主题到此消亡，'
                + '虚线框标出这两类；一个主题连出两条线是分裂，两条并进一条是合并。'
                : 'Each stage is a separate model; topics are realigned by cosine similarity over their top terms. '
                + 'No incoming link means a birth, no outgoing link a death; dashed boxes mark both.';
    }
    if (kind === 'network') {
      var nw = views && views.network;
      var nT = nw && nw.topics ? nw.topics.length : 0;
      var nG = nw && nw.global ? nw.global.nodes.length : 0;
      return zh ? '共 ' + nT + ' 个主题子网，每网取该主题的高概率词；全局网络取 ' + nG + ' 词，'
                + '其中七成按频次与排他度的混合分，混合分是频次乘 0.4 加排他度乘 0.6，'
                + '其余位置按纯频次补齐，跨主题的边加深，用来找桥接词。节点大小按语料频次，'
                + '图注里的密度是实际边数除以可能边数，越低说明这个词网越松。'
                + '边权先算文档级 NPMI，即实际同现比独立假设多多少取对数，再除以 -log p(a,b) 归一；'
                + '全局网络再叠一层 PPMI-SVD 词向量余弦，按共现五成五、语义四成五融合，'
                + '余弦低于门限的边直接略去。共现只说明一起出现，余弦才说明意思是否相近。'
                : nT + ' topic subnets plus one global view. The global net keeps ' + nG + ' terms: '
                + 'seventy percent by a frequency-exclusivity mix, the rest by pure frequency. '
                + 'Node size follows corpus frequency; density is edges over possible edges; '
                + 'global edge width blends NPMI with PPMI-SVD cosine.';
    }
    if (kind === 'cloud') {
      var terms = (views && views.cloud && views.cloud.terms) || 0;
      return zh ? '每个主题一格，最多取主题内概率最高的 ' + terms + ' 个词；屏上还会按格子面积与排版'
                + '再截一次，画布越小显示的词越少。字号由概率经对数换算，'
                + '权重越大字越大、也越靠中心；形状在工具栏下拉框切换。'
                + '导出时每个主题单独出一张图，不是拼在一起。'
                : 'One cell per topic, up to ' + terms + ' terms by probability, further trimmed '
                + 'to fit the cell area and layout. Size follows weight; export writes one PNG per topic.';
    }
    return '';
  };

  // 词云导出：一个主题一张，标题写这张图自己的名字，不沿用整页文档标题
  V.exportClouds = function (v) {
    var topics = (v.views.cloud && v.views.cloud.topics) || [];
    if (!topics.length) { return 0; }
    // 画布取正方，正文方格才能真正铺满。原来用 1400 乘 980 的横画布，
    // 方格只能缩到 844 见方，左右各空 278 像素，一张图四成是空白
    var W = 1000, H = 1000, dpr = 2;
    var lang = v.lang === 'en' ? 'en' : 'zh';
    for (var i = 0; i < topics.length; i++) {
      (function (idx) {
        setTimeout(function () {
          var cv = document.createElement('canvas');
          cv.width = Math.round(W * dpr);
          cv.height = Math.round(H * dpr);
          var c = cv.getContext('2d');
          c.scale(dpr, dpr);
          c.fillStyle = v.S.pageBg;
          c.fillRect(0, 0, W, H);
          c.textAlign = 'center';
          c.textBaseline = 'middle';
          c.fillStyle = v.S.labelInk;
          c.font = v.fnt('700', 20);
          c.fillText(lang === 'en' ? 'Topic ' + v.topics[idx] + ' Word Cloud'
                                   : '主题 ' + v.topics[idx] + ' 词云图', W / 2, 46);
          c.fillStyle = v.S.muted;
          c.font = v.fnt('400', 12);
          c.fillText((lang === 'en' ? 'top terms by weight · share '
                                    : '高频词按权重排布 · 占比 ')
                     + v.shareOf(idx).toFixed(1) + '%', W / 2, 74);
          // 单主题出图，方格比整张画布更配形状：宽高取同一个边长，否则圆、心、星
          // 这些形状只能缩在中间一小块，两侧留大片空白
          // 导出不带页脚说明，方格往下多吃一段，透明度与形状靠图形本身表达
          var side = Math.min(W - 144, H - 152);
          V.drawCloudCell(v, c, idx, { x: (W - side) / 2, y: 88,
                                       w: side, h: side },
                          v.shapeName, { maxScale: 0.30 });
          var a = document.createElement('a');
          a.href = cv.toDataURL('image/png');
          a.download = 'topic_' + v.topics[idx] + '_wordcloud.png';
          a.click();
        }, i * 300);
      })(i);
    }
    v.lastCloudExport = { W: W, H: H, count: topics.length, shape: v.shapeName };
    return topics.length;
  };

  global.LDV_VIEWS = V;
})(window);



