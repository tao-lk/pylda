/* 主题模型的四个补充视图：相似度矩阵、层次聚类树、文档分布散点、主题演变带状图、关键词共现网络
 *
 * 全部画在同一张 canvas 上，由主查看器按页签调用。只读主查看器暴露的公开成员
 * （ctx / w / h / S / palette / topics / fnt / mix / fontScale / views），
 * 不碰气泡图的缩放与平移状态，两边互不干扰。
 */
(function (global) {
  'use strict';

  var V = {};

  V.kinds = ['sim', 'cluster', 'docmap', 'flow', 'network'];

  V.label = {
    zh: { bubble: '气泡图', sim: '主题相似度', cluster: '主题聚类', docmap: '文档分布',
          flow: '主题演变', network: '关键词共现' },
    en: { bubble: 'Bubbles', sim: 'Similarity', cluster: 'Cluster', docmap: 'Documents',
          flow: 'Evolution', network: 'Co-occurrence' }
  };

  function num(v, d) {
    var s = Number(v);
    return isFinite(s) ? s.toFixed(d) : '-';
  }

  function box(v, l, t, r, b) {
    return { x: l, y: t, w: Math.max(v.w - l - r, 40), h: Math.max(v.h - t - b, 40) };
  }

  // 画布内的说明文字统一走这里，字号跟随主查看器的字号档位
  function caption(v, text, x, y) {
    var ctx = v.ctx;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = v.S.muted;
    ctx.font = v.fnt('400', 11);
    ctx.fillText(text, x, y);
  }

  function ink(v, a) {
    var m = /^#([0-9a-f]{6})$/i.exec(v.S.labelInk || '#33455e');
    if (!m) { return v.S.labelInk; }
    var n = parseInt(m[1], 16);
    return 'rgba(' + ((n >> 16) & 255) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }

  // 相似度矩阵：行是主题、列是主题，格子的颜色深浅表示 JS 距离换算出的相似度
  V.sim = function (v) {
    var ctx = v.ctx;
    var data = v.views.similarity || {};
    var d = data.dist || [];
    var n = d.length;
    if (!n) { caption(v, '没有可用的相似度矩阵', 20, 24); return; }
    var b = box(v, 78, 46, 34, 62);
    var size = Math.min(b.w, b.h);
    var cw = size / n;
    var maxd = 1e-9;
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) { maxd = Math.max(maxd, d[i][j]); }
    }
    var ox = b.x + (b.w - size) / 2;
    var oy = b.y;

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
      ctx.fillText('主题 ' + v.topics[r], ox - 10, oy + cw * (r + 0.5));
      for (var k = 0; k < n; k++) {
        var dist = d[r][k];
        // 距离越近越实，对角线永远是自己，画成整格深色但读数是 0
        var t = 1 - dist / maxd;
        ctx.globalAlpha = r === k ? 0.92 : (0.08 + 0.72 * t);
        ctx.fillStyle = v.palette[r % v.palette.length];
        ctx.fillRect(ox + cw * k + 1, oy + cw * r + 1, cw - 2, cw - 2);
        ctx.globalAlpha = 1;
        if (cw >= 46) {
          ctx.fillStyle = r === k ? '#ffffff' : v.S.labelInk;
          ctx.font = v.fnt('500', 10);
          ctx.textAlign = 'center';
          ctx.fillText(num(dist, 2), ox + cw * (k + 0.5), oy + cw * (r + 0.5));
        }
      }
      ctx.textAlign = 'right';
      ctx.font = v.fnt('600', 11);
    }
    caption(v, 'Jensen-Shannon 距离，格子越深越相似，对角线为 0', ox, oy + size + 24);
  };

  // 层次聚类树：叶子是主题，纵向是平均连接距离，越高说明两类主题越晚才并到一起
  V.cluster = function (v) {
    var ctx = v.ctx;
    var cl = v.views.cluster || {};
    var segs = cl.segments || [];
    var leaves = cl.leaves || [];
    var n = leaves.length;
    var b = box(v, 84, 44, 40, 96);
    if (!segs.length) { caption(v, '主题数不足两个，无法聚类', 20, 24); return; }

    var px = function (x) { return b.x + b.w * x; };
    var py = function (h) { return b.y + b.h * (1 - h); };

    ctx.strokeStyle = ink(v, 0.10);
    ctx.lineWidth = 1;
    ctx.font = v.fnt('400', 10);
    ctx.fillStyle = v.S.muted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (var g = 0; g <= 4; g++) {
      var hh = g / 4;
      ctx.beginPath();
      ctx.moveTo(b.x, py(hh));
      ctx.lineTo(b.x + b.w, py(hh));
      ctx.stroke();
      ctx.fillText(hh.toFixed(2), b.x - 10, py(hh));
    }

    ctx.strokeStyle = ink(v, 0.55);
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    for (var s = 0; s < segs.length; s++) {
      var q = segs[s];
      ctx.beginPath();
      ctx.moveTo(px(q[0]), py(q[1]));
      ctx.lineTo(px(q[2]), py(q[3]));
      ctx.stroke();
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (var i = 0; i < n; i++) {
      var cx = px((i + 0.5) / n);
      var top = py(0);
      ctx.strokeStyle = ink(v, 0.45);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, top);
      ctx.lineTo(cx, top + 8);
      ctx.stroke();
      ctx.fillStyle = v.palette[leaves[i] % v.palette.length];
      ctx.beginPath();
      ctx.arc(cx, top + 13, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = v.fnt('600', 11);
      ctx.fillStyle = v.S.labelInk;
      ctx.fillText(String(v.topics[leaves[i]]), cx, top + 21);
    }
    caption(v, '平均连接层次聚类，纵轴为归一化合并高度，横轴为聚类后的主题次序',
            b.x, b.y + b.h + 56);
  };

  // 文档分布：文档主题向量灌进 UMAP 降到二维，颜色取该文档最可能的主题
  V.docmap = function (v) {
    var ctx = v.ctx;
    var dm = v.views.docmap || {};
    var xs = dm.x || [];
    var n = xs.length;
    var b = box(v, 34, 34, 34, 76);
    if (!n) { caption(v, '没有可用的文档向量，或文档数太少', 20, 24); return; }
    var minx = 1e9, maxx = -1e9, miny = 1e9, maxy = -1e9;
    for (var i = 0; i < n; i++) {
      minx = Math.min(minx, xs[i]); maxx = Math.max(maxx, xs[i]);
      miny = Math.min(miny, dm.y[i]); maxy = Math.max(maxy, dm.y[i]);
    }
    var spanx = Math.max(maxx - minx, 1e-6);
    var spany = Math.max(maxy - miny, 1e-6);
    var k = Math.min((b.w - 24) / spanx, (b.h - 24) / spany);
    var ox = b.x + (b.w - spanx * k) / 2 - minx * k;
    var oy = b.y + (b.h - spany * k) / 2 + maxy * k;
    var rad = Math.max(1.6, Math.min(4.2, 2.4 * v.fontScale));

    // 先按占比从大到小画，小主题的点浮在上面，不会被大团遮住
    var order = v.topics.map(function (t, i) { return i; });
    var freq = v.freq || [];
    order.sort(function (a, b2) { return (freq[a] || 0) - (freq[b2] || 0); });
    for (var oi = 0; oi < order.length; oi++) {
      var t = order[oi];
      ctx.fillStyle = v.palette[t % v.palette.length];
      for (var d = 0; d < n; d++) {
        if (dm.topic[d] !== t) { continue; }
        ctx.globalAlpha = 0.34 + 0.42 * Math.min(1, dm.conf[d] || 0);
        ctx.beginPath();
        ctx.arc(ox + xs[d] * k, oy - dm.y[d] * k, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;

    // 底部图例：每个主题一个色点加样本数
    var counts = {};
    for (var q = 0; q < n; q++) { counts[dm.topic[q]] = (counts[dm.topic[q]] || 0) + 1; }
    var lx = b.x, ly = b.y + b.h + 26;
    ctx.font = v.fnt('500', 11);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (var ci = 0; ci < v.topics.length; ci++) {
      var label = '主题 ' + v.topics[ci] + '  ' + (counts[ci] || 0) + ' 篇';
      var wlab = ctx.measureText(label).width + 26;
      if (lx + wlab > b.x + b.w) { lx = b.x; ly += 20 * v.fontScale; }
      ctx.fillStyle = v.palette[ci % v.palette.length];
      ctx.beginPath();
      ctx.arc(lx + 5, ly, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = v.S.labelInk;
      ctx.fillText(label, lx + 14, ly);
      lx += wlab;
    }
    var tail = (dm.total && dm.total > n) ? '，随机抽样 ' + n + ' 篇绘制' : '';
    caption(v, 'UMAP 降维后的文档分布，共 ' + (dm.total || n) + ' 篇' + tail +
               '，颜色为主题归属，透明度为归属置信度',
            b.x, b.y + b.h + 26 + 26);
  };

  // 主题演变：每个时间片一条竖柱，柱内按主题占比分段，相邻片段用同主题的带状连接
  V.flow = function (v) {
    var ctx = v.ctx;
    var fl = v.views.flow || {};
    var shares = fl.shares || [];
    var slices = fl.slices || [];
    var n = slices.length;
    if (!n || !shares.length) { caption(v, '没有可用的时间切片', 20, 24); return; }
    var kk = shares[0].length;
    var b = box(v, 66, 40, 66, 74);
    var colW = Math.max(14, Math.min(30, b.w / (n * 3.2)));
    var span = b.w - colW;
    var xi = function (i) { return n === 1 ? b.x : b.x + span * i / (n - 1); };
    var stack = function (i) {
      var out = [], y = b.y;
      for (var t = 0; t < kk; t++) {
        var h = shares[i][t] * b.h;
        out.push({ y: y, h: h });
        y += h;
      }
      return out;
    };
    var gaps = [];
    for (var i = 0; i < n; i++) { gaps.push(stack(i)); }

    // 先画带子再画柱子，柱子的实色压住带子的毛边
    for (var t2 = 0; t2 < kk; t2++) {
      for (var a = 0; a < n - 1; a++) {
        var A = gaps[a][t2], B = gaps[a + 1][t2];
        if (!A || !B || A.h < 0.6 || B.h < 0.6) { continue; }
        var x0 = xi(a) + colW, x1 = xi(a + 1);
        var mx = (x0 + x1) / 2;
        ctx.beginPath();
        ctx.moveTo(x0, A.y);
        ctx.bezierCurveTo(mx, A.y, mx, B.y, x1, B.y);
        ctx.lineTo(x1, B.y + B.h);
        ctx.bezierCurveTo(mx, B.y + B.h, mx, A.y + A.h, x0, A.y + A.h);
        ctx.closePath();
        ctx.globalAlpha = 0.26;
        ctx.fillStyle = v.palette[t2 % v.palette.length];
        ctx.fill();
        ctx.globalAlpha = 1;
      }
    }
    for (var c = 0; c < n; c++) {
      var x = xi(c);
      for (var t3 = 0; t3 < kk; t3++) {
        var seg = gaps[c][t3];
        ctx.fillStyle = v.palette[t3 % v.palette.length];
        ctx.fillRect(x, seg.y, colW, Math.max(seg.h - 1, 0.6));
        if (seg.h >= 18 * v.fontScale && colW >= 20) {
          ctx.fillStyle = '#ffffff';
          ctx.font = v.fnt('600', 10);
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(Math.round(shares[c][t3] * 100) + '%', x + colW / 2, seg.y + seg.h / 2);
        }
      }
      ctx.fillStyle = v.S.labelInk;
      ctx.font = v.fnt('500', 11);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(slices[c], x + colW / 2, b.y + b.h + 10);
      ctx.fillStyle = v.S.muted;
      ctx.font = v.fnt('400', 10);
      ctx.fillText((fl.counts && fl.counts[c] !== undefined ? fl.counts[c] : '') + ' 篇',
                   x + colW / 2, b.y + b.h + 10 + 15 * v.fontScale);
    }
    caption(v, (v.views.meta && v.views.meta.timeGiven)
              ? '按文档时间标签切片，带状宽度为相邻片段的同主题延续量'
              : '语料无时间戳，按文档顺序等分四段，带宽为同主题延续量',
            b.x, b.y + b.h + 10 + 34 * v.fontScale);
  };

  // 关键词共现网络：节点是高频词，连线宽度是同一文档内的共现次数，颜色取该词最偏的主题
  V.network = function (v) {
    var ctx = v.ctx;
    var nw = v.views.network;
    var b = box(v, 40, 36, 40, 56);
    if (!nw || !nw.nodes || !nw.nodes.length) {
      caption(v, '没有提供语料，无法统计共现', 20, 24);
      return;
    }
    var nodes = nw.nodes;
    var k = Math.min(b.w, b.h) / 2 - 6;
    var cx = b.x + b.w / 2, cy = b.y + b.h / 2;
    var px = function (x) { return cx + x * k; };
    var py = function (y) { return cy + y * k; };
    var maxF = 1;
    for (var i = 0; i < nodes.length; i++) { maxF = Math.max(maxF, nodes[i].f); }
    var rad = function (n) { return 4 + 13 * Math.sqrt(n.f / maxF); };

    ctx.lineCap = 'round';
    for (var e = 0; e < nw.edges.length; e++) {
      var ed = nw.edges[e];
      var A = nodes[ed[0]], B = nodes[ed[1]];
      if (!A || !B) { continue; }
      ctx.strokeStyle = v.palette[A.k % v.palette.length];
      ctx.globalAlpha = 0.08 + 0.34 * ed[2];
      ctx.lineWidth = 0.6 + 4.2 * ed[2];
      ctx.beginPath();
      ctx.moveTo(px(A.x), py(A.y));
      ctx.lineTo(px(B.x), py(B.y));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // 词标签按频次从大到小摆放，先右后左再上下，与已有标签或节点相撞就换位置，
    // 四个方向都放不下就留白，宁可少标几个也不叠成一团
    ctx.font = v.fnt('500', 11);
    ctx.textBaseline = 'middle';
    var placed = [];
    var fontH = 12 * v.fontScale;
    function hits(rect) {
      for (var q = 0; q < placed.length; q++) {
        var o = placed[q];
        if (!(rect.x + rect.w < o.x || o.x + o.w < rect.x ||
              rect.y + rect.h < o.y || o.y + o.h < rect.y)) { return true; }
      }
      for (var q2 = 0; q2 < nodes.length; q2++) {
        var nn = nodes[q2];
        var nX = px(nn.x), nY = py(nn.y);
        var dx = nX - Math.max(rect.x, Math.min(nX, rect.x + rect.w));
        var dy = nY - Math.max(rect.y, Math.min(nY, rect.y + rect.h));
        if (dx * dx + dy * dy < (rad(nn) + 2) * (rad(nn) + 2)) { return true; }
      }
      return false;
    }
    var seq = nodes.map(function (n, i) { return i; });
    seq.sort(function (a, b) { return nodes[b].f - nodes[a].f; });
    for (var s = 0; s < seq.length; s++) {
      var node = nodes[seq[s]];
      var nx = px(node.x), ny = py(node.y), rr = rad(node);
      var tw = ctx.measureText(node.t).width;
      var cand = [
        { x: nx + rr + 4, y: ny - fontH / 2, w: tw, h: fontH },
        { x: nx - rr - 4 - tw, y: ny - fontH / 2, w: tw, h: fontH },
        { x: nx - tw / 2, y: ny - rr - 2 - fontH, w: tw, h: fontH },
        { x: nx - tw / 2, y: ny + rr + 2, w: tw, h: fontH }
      ];
      for (var c2 = 0; c2 < cand.length; c2++) {
        var r = cand[c2];
        if (r.x < b.x || r.x + r.w > b.x + b.w) { continue; }
        if (r.y < b.y || r.y + r.h > b.y + b.h) { continue; }
        if (hits(r)) { continue; }
        placed.push(r);
        ctx.globalAlpha = 0.86;
        ctx.fillStyle = v.S.pageBg;
        ctx.fillRect(r.x - 2, r.y, r.w + 4, r.h);
        ctx.globalAlpha = 1;
        ctx.textAlign = 'left';
        ctx.fillStyle = v.S.labelInk;
        ctx.fillText(node.t, r.x, r.y + r.h / 2);
        break;
      }
    }
    for (var n3 = 0; n3 < nodes.length; n3++) {
      ctx.fillStyle = v.palette[nodes[n3].k % v.palette.length];
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.arc(px(nodes[n3].x), py(nodes[n3].y), rad(nodes[n3]), 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    }
    caption(v, '取语料频次前 ' + nodes.length + ' 词，共 ' + nw.edges.length + ' 条共现边，节点颜色为最偏向的主题',
            b.x, b.y + b.h + 26);
  };

  V.render = function (v, kind) {
    if (kind === 'sim') { return V.sim(v); }
    if (kind === 'cluster') { return V.cluster(v); }
    if (kind === 'docmap') { return V.docmap(v); }
    if (kind === 'flow') { return V.flow(v); }
    if (kind === 'network') { return V.network(v); }
  };

  // 右侧说明栏的文字：每个视图讲清看什么、口径是什么
  V.note = function (kind, lang, views) {
    var zh = lang !== 'en';
    var meta = (views && views.meta) || {};
    if (kind === 'sim') {
      return zh ? '格子颜色是两主题词分布之间的 Jensen-Shannon 距离换来的相似度，'
                + '对角线是自己，读数为 0。距离越小越同义，越大越互斥。'
                : 'Cell shade is similarity from Jensen-Shannon distance between topic-term distributions.';
    }
    if (kind === 'cluster') {
      return zh ? '平均连接层次聚类，纵轴是归一化合并高度。并合得越高，说明两类主题'
                + '要到很晚才归为一支，彼此越不像。'
                : 'Average-linkage dendrogram; higher merges mean the branches stayed apart longer.';
    }
    if (kind === 'docmap') {
      var n = (views && views.docmap && views.docmap.total) || meta.docs || 0;
      return zh ? '共 ' + n + ' 篇文档的主题向量经 UMAP 降到二维，每个点是一篇文档，'
                + '颜色是它最可能的主题，透明度是归属置信度。'
                : n + ' documents projected by UMAP; colour is the dominant topic.';
    }
    if (kind === 'flow') {
      var gt = views && views.meta && views.meta.timeGiven;
      return zh ? (gt ? '按你给的时间标签切片。' : '语料没有时间字段，这里按文档顺序等分四段，只反映批次差异。')
                + '柱内高度是各主题在该片段的平均占比，带子是同主题在相邻片段的延续量。'
                : 'Topic share per slice; ribbons carry the same topic between slices.';
    }
    if (kind === 'network') {
      var nw = views && views.network;
      return zh ? '取语料频次前 ' + (nw ? nw.nodes.length : 0) + ' 词做节点，'
                + '两个词出现在同一文档里就记一条边，线宽是共现次数的相对大小，'
                + '颜色是这个词最偏向的主题。'
                : 'Top terms as nodes; an edge means co-occurrence in the same document.';
    }
    return '';
  };

  global.LDV_VIEWS = V;
})(window);
