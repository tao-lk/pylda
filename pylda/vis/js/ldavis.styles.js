/* 视觉风格插件
 *
 * 查看器的绘制代码只认这张表：加一种风格在这里补一条，页面上的「风格」下拉框自动出现，
 * 不用改 ldavis.plus.js。同理加一套配色在 palettes 里补一条，「配色」下拉框自动出现。
 *
 * 想要完全换一套观感，把这个文件整体替换成自己的实现即可，只要仍然暴露
 * window.LDV_STYLE_PLUGINS = { styles: {...}, palettes: {...} }。
 *
 * 一条风格包含的字段：
 *   label     {zh, en} 下拉框里显示的名字
 *   bubble    'gradient' 径向渐变 | 'flat' 纯色 | 'hollow' 浅色填充加同色描边
 *   shadow    气泡投影，null 为不画
 *   ring      气泡内圈描边色，null 为不画
 *   numInk    球心主题号的颜色
 *   numHalo   主题号的描边光晕，null 为不描边
 *   shareInk  球心占比的颜色
 *   labelInk  气泡下方短标签的字色
 *   labelChip 短标签是否加底色块
 *   chipBg    底色块颜色
 *   labelHalo 短标签的白色描边，用于压在深色块上
 *   legendInk / legendBg  图例文字与底色
 *   pageBg    导出 PNG 的画布底色
 *   muted     次要文字色
 *   track / bar  右栏词频条的轨道色与填充色
 *   line      图例分线色
 *   hl / hl2  图例选中与悬停的底色
 *   font      画布字体族
 *   cls       加在根节点上的类名，CSS 里同名类负责页面配色
 */
(function (global) {
  'use strict';

  var SANS = '"Inter","Segoe UI","Microsoft YaHei",sans-serif';
  var SERIF = '"Times New Roman","SimSun","Songti SC",serif';

  global.LDV_STYLE_PLUGINS = {
    styles: {
      // 气泡：默认观感，渐变加投影，适合网页与交互演示
      bubble: {
        label: { zh: '气泡', en: 'Bubble' },
        bubble: 'gradient',
        shadow: 'rgba(18,36,61,0.20)',
        ring: null,
        numInk: '#ffffff',
        numHalo: 'rgba(18,36,61,0.28)',
        shareInk: 'rgba(255,255,255,0.95)',
        labelInk: '#33455e',
        labelChip: false,
        labelHalo: 'rgba(255,255,255,0.92)',
        chipBg: '#ffffff',
        legendInk: '#334158',
        legendBg: '#fbfcfe',
        pageBg: '#ffffff',
        muted: '#5b6b80',
        track: '#eef2f8',
        bar: '#4a7bf7',
        line: '#e6ecf5',
        hl: 'rgba(63,111,216,0.12)',
        hl2: 'rgba(18,36,61,0.05)',
        font: SANS,
        cls: 's-bubble'
      },
      // 报告：扁平色块加白描边，去掉投影与渐变，投屏和贴进 Word 都不糊
      report: {
        label: { zh: '报告', en: 'Report' },
        bubble: 'flat',
        shadow: null,
        ring: 'rgba(255,255,255,0.92)',
        numInk: '#ffffff',
        numHalo: null,
        shareInk: 'rgba(255,255,255,0.92)',
        labelInk: '#1f2b3a',
        labelChip: true,
        labelHalo: 'rgba(255,255,255,0.95)',
        chipBg: '#edf2fa',
        legendInk: '#1f2b3a',
        legendBg: '#ffffff',
        pageBg: '#ffffff',
        muted: '#4c5966',
        track: '#e9edf4',
        bar: '#2f5faa',
        line: '#e3e8ef',
        hl: 'rgba(47,95,170,0.13)',
        hl2: 'rgba(31,43,58,0.05)',
        font: SANS,
        cls: 's-report'
      },
      // 学术：空心圈加衬线字，低饱和也能黑白打印，适合论文插图
      academic: {
        label: { zh: '学术', en: 'Academic' },
        bubble: 'hollow',
        shadow: null,
        ring: null,
        numInk: '#1a1a1a',
        numHalo: null,
        shareInk: '#3a3a3a',
        labelInk: '#1a1a1a',
        labelChip: false,
        labelHalo: 'rgba(255,255,255,0.95)',
        chipBg: '#ffffff',
        legendInk: '#1a1a1a',
        legendBg: '#ffffff',
        pageBg: '#ffffff',
        muted: '#4a4a4a',
        track: '#ececec',
        bar: '#1a1a1a',
        line: '#d6d6d6',
        hl: 'rgba(0,0,0,0.09)',
        hl2: 'rgba(0,0,0,0.04)',
        font: SERIF,
        cls: 's-academic'
      },
      // 深色：深底亮球，投影加重，适合投影仪与夜间查看
      dark: {
        label: { zh: '深色', en: 'Dark' },
        bubble: 'gradient',
        shadow: 'rgba(0,0,0,0.55)',
        ring: null,
        numInk: '#101827',
        numHalo: 'rgba(255,255,255,0.42)',
        shareInk: 'rgba(16,24,39,0.88)',
        labelInk: '#e8eef7',
        labelChip: true,
        labelHalo: 'rgba(10,14,20,0.65)',
        chipBg: '#222c3b',
        legendInk: '#dbe4f0',
        legendBg: '#171d27',
        pageBg: '#161c26',
        muted: '#9aa8bd',
        track: '#232c3a',
        bar: '#6f9bff',
        line: '#2a3240',
        hl: 'rgba(111,155,255,0.18)',
        hl2: 'rgba(255,255,255,0.07)',
        font: SANS,
        cls: 's-dark'
      }
    },

    palettes: {
      vivid: {
        label: { zh: '鲜明', en: 'Vivid' },
        colors: ['#3f6fd8', '#e0663c', '#2f9e8f', '#9b59b6', '#d4a017',
                 '#5b8c3e', '#c0392b', '#2b7bba', '#8e6bbf', '#c76b1f']
      },
      muted: {
        label: { zh: '柔和', en: 'Muted' },
        colors: ['#6f8fbe', '#d99b7c', '#7fb0a6', '#a894bd', '#cbb27a',
                 '#93a986', '#bd8f8f', '#7fa2bf', '#a49ac1', '#c2a488']
      },
      // Okabe-Ito：色弱友好的经典配色，学术图里最常用的一套
      okabe: {
        label: { zh: '色弱友好', en: 'CVD-safe' },
        colors: ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00',
                 '#56b4e9', '#8c564b', '#7f7f7f', '#b79f00', '#5b8fd6']
      },
      cool: {
        label: { zh: '冷色', en: 'Cool' },
        colors: ['#1f4e79', '#2e7d9a', '#3aa6a0', '#4f7fb8', '#6b5b95',
                 '#2b6f77', '#3c6e9e', '#5a8f7b', '#4a5f8f', '#35708c']
      },
      warm: {
        label: { zh: '暖色', en: 'Warm' },
        colors: ['#b5442f', '#d9772b', '#c9a227', '#8f4a3a', '#a05a2c',
                 '#c2603f', '#8c6239', '#b78132', '#7d4a35', '#cf8b4a']
      }
    }
  };
})(window);
