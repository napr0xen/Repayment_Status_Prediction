"""Custom interactive elements for the dashboard (inline Streamlit v2 components, no build step).

Each script builds its DOM once and only updates it on later runs, so CSS transitions play between
states. Text from report files is set with textContent, never as HTML.
"""
import streamlit as st

_BASE = """
:host { --ink: var(--st-text-color, #222); --accent: var(--st-primary-color, #2370cd);
  --soft: color-mix(in srgb, var(--accent) 48%, var(--paper)); --paper: var(--st-background-color, #fff);
  --quiet: color-mix(in srgb, var(--ink) 34%, var(--paper)); --faint: color-mix(in srgb, var(--ink) 9%, var(--paper));
  --line: color-mix(in srgb, var(--ink) 12%, transparent); --ease: cubic-bezier(.22,1,.36,1); }
* { box-sizing: border-box; }
.root { font-family: var(--st-font, system-ui); color: var(--ink); font-variant-numeric: tabular-nums; }
button { font: inherit; color: inherit; cursor: pointer; background: none; border: 0; padding: 0; }
button:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.seg { display: inline-flex; flex-wrap: wrap; gap: 4px; padding: 4px; border-radius: 12px; background: var(--faint); }
.seg button { padding: 6px 12px; border-radius: 8px; transition: background-color .2s var(--ease), color .2s var(--ease); }
.seg button:hover { background: color-mix(in srgb, var(--ink) 8%, transparent); }
.seg button[aria-pressed="true"] { background: color-mix(in srgb, var(--accent) 20%, var(--paper)); font-weight: 600; }
.dots { display: grid; grid-template-columns: repeat(10, 1fr); gap: 6px; width: 100%; max-width: 300px; }
.dots i { aspect-ratio: 1; border-radius: 50%; background: var(--faint);
  transition: background-color .5s var(--ease), transform .25s var(--ease), opacity .25s var(--ease); }
.key { display: grid; grid-template-columns: 12px 1fr auto; align-items: center; gap: 12px; width: 100%; text-align: left;
  padding: 12px 8px; border-bottom: 1px solid var(--line); transition: background-color .2s var(--ease); }
.key:hover, .key:focus-visible { background: var(--faint); }
.key s { width: 12px; height: 12px; border-radius: 50%; }
.key b { font-size: 1.75rem; font-weight: 500; line-height: 1; min-width: 2ch; text-align: right; }
.muted { color: color-mix(in srgb, var(--ink) 68%, var(--paper)); font-size: .875rem; }
.split { display: flex; flex-wrap: wrap; gap: 32px; align-items: center; margin-top: 16px; }
.split > .dots { flex: 1 1 220px; }
.split > .keys { flex: 1 1 240px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

_HELPERS = """
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text; return n; };
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
function tween(node, to, format) {
  const from = node._v ?? 0; node._v = to; cancelAnimationFrame(node._raf);
  if (calm()) { node.textContent = format(to); return; }
  const start = performance.now();
  const step = now => { const t = Math.min(1, (now - start) / 600), k = 1 - Math.pow(1 - t, 4);
    node.textContent = format(from + (to - from) * k); if (t < 1) node._raf = requestAnimationFrame(step); };
  node._raf = requestAnimationFrame(step);
}
// largest remainders: whole dots that always add up to 100
function hundred(values) {
  const total = values.reduce((a, b) => a + b, 0) || 1, exact = values.map(v => v * 100 / total);
  const whole = exact.map(Math.floor);
  exact.map((v, i) => [v - whole[i], i]).sort((a, b) => b[0] - a[0])
    .slice(0, 100 - whole.reduce((a, b) => a + b, 0)).forEach(([, i]) => whole[i]++);
  return whole;
}
function dots(box, counts, colors) {
  if (!box.children.length) for (let i = 0; i < 100; i++) box.append(el('i'));
  const paint = counts.flatMap((n, g) => Array(n).fill(g));
  [...box.children].forEach((d, i) => { d.dataset.g = paint[i]; d.style.transitionDelay = i * 4 + 'ms';
    d.style.backgroundColor = colors[paint[i]]; });
}
function highlight(box, group) {
  [...box.children].forEach(d => { const on = group === null || +d.dataset.g === group; d.style.transitionDelay = '0ms';
    d.style.opacity = on ? 1 : .18; d.style.transform = on && group !== null ? 'scale(1.18)' : 'none'; });
}
"""

_COHORT_JS = _HELPERS + """
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root'); root._data = data;
  if (!root._built) {
    root._built = true; root._actual = 0; root._model = data.selected;
    const bar = el('div', 'seg'); bar.setAttribute('role', 'group'); bar.setAttribute('aria-label', 'What customers really did');
    data.labels.forEach((name, i) => { const b = el('button', '', name);
      b.onclick = () => { root._actual = i; draw(); }; bar.append(b); });
    const pick = el('div', 'seg'); pick.setAttribute('role', 'group'); pick.setAttribute('aria-label', 'Model');
    data.models.forEach((m, i) => { const b = el('button', '', m.short);
      b.onclick = () => { root._model = i; draw(); }; pick.append(b); });
    const title = el('h3'); title.setAttribute('aria-live', 'polite');
    const split = el('div', 'split'), grid = el('div', 'dots'), keys = el('div', 'keys');
    data.labels.forEach((name, i) => { const b = el('button', 'key');
      b.append(el('s'), el('span'), el('b'));
      b.onmouseenter = b.onfocus = () => highlight(grid, i);
      b.onmouseleave = b.onblur = () => highlight(grid, null); keys.append(b); });
    split.append(grid, keys);
    root.append(el('div', 'muted', 'Customers who really'), bar, title, split,
                el('div', 'muted models', 'Compare models'), pick);
  }
  function draw() {
    const d = root._data, a = root._actual, model = d.models[root._model] || d.models[0];
    const [bar, pick] = root.querySelectorAll('.seg'), row = model.cm[a], counts = hundred(row);
    [...bar.children].forEach((b, i) => b.setAttribute('aria-pressed', i === a));
    [...pick.children].forEach((b, i) => b.setAttribute('aria-pressed', d.models[i] === model));
    root.querySelector('h3').textContent = 'Of every 100 customers who ' + d.verbs[a] + ', ' + model.name + ' says:';
    const colors = d.labels.map((_, i) => i === a ? 'var(--accent)' : (i === 2 || a === 2 && i === 0 ? 'var(--quiet)' : 'var(--soft)'));
    if (a === 2) { colors[0] = 'var(--ink)'; colors[1] = 'var(--soft)'; }
    dots(root.querySelector('.dots'), counts, colors);
    root.querySelectorAll('.key').forEach((k, i) => {
      k.querySelector('s').style.background = colors[i];
      k.querySelector('span').textContent = d.labels[i] + (i === a ? ' (correct)' : '');
      tween(k.querySelector('b'), counts[i], v => Math.round(v));
      k.title = row[i].toLocaleString() + ' of ' + row.reduce((x, y) => x + y, 0).toLocaleString() + ' customers in the test set';
    });
  }
  draw();
}
"""

_THRESHOLD_JS = _HELPERS + """
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root'); root._data = data;
  if (!root._built) {
    root._built = true;
    const head = el('label', 'head'), big = el('b'), range = el('input');
    head.append(el('span', '', 'Flag a customer when the predicted probability is at least '), big);
    range.type = 'range'; range.setAttribute('aria-label', 'Threshold'); range.min = 0;
    range.oninput = () => { root._at = +range.value; draw(false); };
    const split = el('div', 'split'), grid = el('div', 'dots'), keys = el('div', 'keys');
    ['Caught: flagged and it happened', 'False alarm: flagged, it did not', 'Missed: not flagged, it happened',
     'Correctly left alone'].forEach((name, i) => { const b = el('button', 'key');
      b.append(el('s'), el('span', '', name), el('b'));
      b.onmouseenter = b.onfocus = () => highlight(grid, i);
      b.onmouseleave = b.onblur = () => highlight(grid, null); keys.append(b); });
    split.append(grid, keys);
    const note = el('p', 'muted'); note.setAttribute('aria-live', 'polite');
    root.append(head, range, split, note);
  }
  const d = root._data, range = root.querySelector('input');
  range.max = d.rows.length - 1;
  if (root._target !== d.key) { root._target = d.key; root._at = d.start; }
  function draw(stagger) {
    const r = d.rows[root._at], caught = d.prevalence * r.recall;
    const parts = [caught, Math.max(0, r.flagged - caught), Math.max(0, d.prevalence - caught),
                   Math.max(0, 1 - r.flagged - d.prevalence + caught)];
    const counts = hundred(parts), grid = root.querySelector('.dots');
    const colors = ['var(--accent)', 'var(--soft)', 'var(--ink)', 'var(--faint)'];
    range.value = root._at;
    dots(grid, counts, colors);
    if (!stagger) [...grid.children].forEach(c => c.style.transitionDelay = '0ms');
    root.querySelector('.head b').textContent = Math.round(r.threshold * 100) + '%';
    root.querySelectorAll('.key').forEach((k, i) => { k.querySelector('s').style.background = colors[i];
      tween(k.querySelector('b'), counts[i], v => Math.round(v)); });
    root.querySelector('p').textContent = r.precision === null ? 'Nobody is flagged at this threshold.'
      : 'Out of 100 customers. ' + Math.round(r.precision * 100) + '% of flags are right and '
        + Math.round(r.recall * 100) + '% of real cases are caught.';
  }
  draw(true);
}
"""

_MATRIX_JS = _HELPERS + """
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root'); root._data = data;
  const n = data.labels.length;
  if (!root._built) {
    root._built = true;
    const grid = el('div', 'matrix');
    grid.append(el('span', 'muted', 'Really \\u2193  Predicted \\u2192'));
    data.labels.forEach(l => grid.append(el('span', 'col', l)));
    data.labels.forEach((l, i) => { grid.append(el('span', 'row', l));
      data.labels.forEach((_, j) => { const c = el('button', 'cell'); c.dataset.i = i; c.dataset.j = j;
        c.append(el('b'), el('small')); grid.append(c); }); });
    const note = el('p', 'note'); note.setAttribute('aria-live', 'polite');
    root.append(grid, note);
    const focus = c => { const d = root._data, i = +c.dataset.i, j = +c.dataset.j, row = d.cm[i];
      root.querySelectorAll('.cell').forEach(o => o.classList.toggle('dim', o.dataset.i != i && o.dataset.j != j));
      note.textContent = row[j].toLocaleString() + ' of the ' + row.reduce((a, b) => a + b, 0).toLocaleString()
        + ' customers who ' + d.verbs[i] + ' were predicted ' + d.labels[j] + (i === j ? ', which is correct.' : ', which is wrong.'); };
    const rest = () => { root.querySelectorAll('.cell').forEach(o => o.classList.remove('dim'));
      note.textContent = 'Point at or tab to a square to read it. The diagonal is what the model got right.'; };
    root.querySelectorAll('.cell').forEach(c => { c.onmouseenter = c.onfocus = c.onclick = () => focus(c);
      c.onmouseleave = c.onblur = rest; });
    rest();
  }
  root.querySelectorAll('.cell').forEach(c => { const i = +c.dataset.i, j = +c.dataset.j, row = data.cm[i];
    const share = row[j] / (row.reduce((a, b) => a + b, 0) || 1);
    const fill = Math.round(8 + share * 92);
    c.style.backgroundColor = 'color-mix(in srgb, var(--accent) ' + fill + '%, var(--paper))';
    c.style.color = fill > 52 ? '#fff' : 'var(--ink)';
    c.classList.toggle('hit', i === j);
    tween(c.querySelector('b'), row[j], v => Math.round(v).toLocaleString());
    c.querySelector('small').textContent = Math.round(share * 100) + '% of row'; });
}
"""

_GAUGE_JS = _HELPERS + """
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root');
  if (!root._built) {
    root._built = true;
    const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 240 136'); svg.setAttribute('aria-hidden', 'true');
    const add = (tag, attrs) => { const s = document.createElementNS(NS, tag);
      for (const k in attrs) s.setAttribute(k, attrs[k]); svg.append(s); return s; };
    for (let i = 0; i <= 50; i++) { const a = Math.PI * (1 - i / 50);
      add('line', { x1: 120 + 92 * Math.cos(a), y1: 122 - 92 * Math.sin(a), x2: 120 + 110 * Math.cos(a),
                    y2: 122 - 110 * Math.sin(a), class: 'tick' }); }
    add('line', { x1: 0, y1: 0, x2: 0, y2: 0, class: 'base' });
    const needle = add('g', { class: 'needle' }), arm = document.createElementNS(NS, 'path');
    arm.setAttribute('d', 'M 40 122 L 118 118 L 118 126 Z'); needle.append(arm);
    add('circle', { cx: 120, cy: 122, r: 7, class: 'hub' });
    const dial = el('div', 'dial'), value = el('b', 'value');
    dial.append(svg, value, el('div', 'muted', 'chance of paying late or defaulting'), el('div', 'muted typical'));
    const side = el('div', 'side'), verdict = el('h3'), bars = el('div');
    verdict.setAttribute('aria-live', 'polite');
    side.append(verdict, bars); root.append(dial, side);
    data.labels.forEach(l => { const r = el('div', 'bar'), track = el('span'), fill = el('i');
      track.append(fill); r.append(el('span', '', l), track, el('b')); bars.append(r); });
    const moves = el('div', 'moves'); root.append(moves);
  }
  const risk = data.risk, ticks = root.querySelectorAll('.tick');
  ticks.forEach((t, i) => { t.style.transitionDelay = i * 6 + 'ms'; t.classList.toggle('on', i / 50 <= risk); });
  root.querySelector('.needle').style.transform = 'rotate(' + (risk * 180) + 'deg)';
  const a = Math.PI * (1 - data.average), base = root.querySelector('.base');
  [['x1', 84], ['x2', 118]].forEach(([k, r]) => base.setAttribute(k, 120 + r * Math.cos(a)));
  [['y1', 84], ['y2', 118]].forEach(([k, r]) => base.setAttribute(k, 122 - r * Math.sin(a)));
  root.querySelector('.typical').textContent = 'Black mark: ' + Math.round(data.average * 100) + '% across all test customers';
  tween(root.querySelector('.value'), risk * 100, v => v.toFixed(1) + '%');
  root.querySelector('h3').textContent = 'Predicted class: ' + data.predicted;
  root.querySelectorAll('.bar').forEach((r, i) => { r.querySelector('i').style.transform = 'scaleX(' + data.proba[i] + ')';
    tween(r.querySelector('b'), data.proba[i] * 100, v => v.toFixed(1) + '%'); });
  const moves = root.querySelector('.moves');
  if (!moves.children.length) { moves.append(el('h3', '', 'What moves this estimate'));
    data.effects.forEach(() => { const r = el('div', 'move'), track = el('span'); track.append(el('i'));
      r.append(el('span'), track, el('b')); moves.append(r); });
    moves.append(el('p', 'muted')); }
  const most = Math.max(0.05, ...data.effects.map(e => Math.abs(e[1])));
  moves.querySelectorAll('.move').forEach((r, i) => { const [name, change] = data.effects[i], f = r.querySelector('i');
    r.querySelector('span').textContent = name;
    f.style.transform = 'scaleX(' + (change / most) + ')';
    f.style.background = change > 0 ? 'var(--accent)' : 'var(--quiet)';
    r.querySelector('b').textContent = Math.abs(change) < .0005 ? 'no change' : (change > 0 ? '+' : '') + (change * 100).toFixed(1) + ' pts'; });
  moves.querySelector('p').textContent = 'Each row compares your value with a typical customer for that one input. '
    + 'Blue raises the estimate, grey lowers it. Effects do not add up and do not show cause.';
}
"""


def _component(name, css, js):
    return st.components.v2.component(name, html='<div class="root"></div>', css=_BASE + css, js=js)


cohort_view = _component("cohort", """
h3 { font-size: 1.25rem; font-weight: 600; margin: 24px 0 0; }
.models { margin: 24px 0 8px; }
""", _COHORT_JS)

threshold_view = _component("threshold", """
.head b { font-size: 1.5rem; font-weight: 600; margin-left: 4px; }
input { width: 100%; margin: 16px 0 0; accent-color: var(--accent); height: 24px; cursor: ew-resize; }
.key b { font-size: 1.5rem; }
""", _THRESHOLD_JS)

matrix_view = _component("matrix", """
.matrix { display: grid; grid-template-columns: minmax(84px, .8fr) repeat(3, 1fr); gap: 6px; align-items: center; }
.col { text-align: center; font-size: .875rem; } .row { font-size: .875rem; }
.cell { min-height: 92px; border-radius: 12px; display: grid; place-content: center; text-align: center;
  transition: opacity .2s var(--ease), transform .2s var(--ease), background-color .5s var(--ease); }
.cell b { font-size: 1.5rem; font-weight: 500; } .cell small { opacity: .85; }
.cell.hit { box-shadow: inset 0 0 0 2px var(--ink); }
.cell:hover, .cell:focus-visible { transform: translateY(-2px); }
.cell.dim { opacity: .28; }
.note { margin: 16px 0 0; min-height: 3em; }
""", _MATRIX_JS)

gauge_view = _component("gauge", """
.root { display: flex; flex-wrap: wrap; gap: 24px 32px; }
.dial { flex: 1 1 220px; text-align: center; } svg { width: 100%; max-width: 300px; }
.tick { stroke: var(--faint); stroke-width: 3.5; stroke-linecap: round; transition: stroke .3s var(--ease); }
.tick.on { stroke: var(--accent); }
.base { stroke: var(--ink); stroke-width: 3; }
.needle { fill: var(--ink); transform-origin: 120px 122px; transition: transform .8s var(--ease); }
.hub { fill: var(--ink); }
.value { display: block; font-size: 3rem; font-weight: 500; line-height: 1.1; }
.side { flex: 1 1 260px; } h3 { font-size: 1.25rem; font-weight: 600; margin: 0 0 12px; }
.bar, .move { display: grid; grid-template-columns: 120px 1fr 72px; gap: 12px; align-items: center; min-height: 32px; font-size: .875rem; }
.bar b, .move b { text-align: right; font-weight: 500; }
.bar > span:nth-child(2) { height: 8px; border-radius: 4px; background: var(--faint); overflow: hidden; }
.bar i { display: block; height: 100%; background: var(--accent); transform-origin: left; transition: transform .7s var(--ease); }
.moves { flex: 1 1 100%; }
.move > span:nth-child(2) { position: relative; height: 12px; border-left: 0; }
.move > span:nth-child(2)::before { content: ''; position: absolute; left: 50%; top: -6px; bottom: -6px; width: 1px; background: var(--line); }
.move i { position: absolute; left: 50%; width: 50%; height: 100%; border-radius: 0 4px 4px 0; transform-origin: left;
  transition: transform .7s var(--ease); }
""", _GAUGE_JS)
