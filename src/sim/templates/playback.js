// Interpolate only between departure and the next arrival; stay still at stops.
function tripState(arrivals, departures, holds, time) {
  const last = departures.length - 1;
  if (time < departures[0] || time > departures[last]) return null;
  for (let n = 1; n <= last; n++) {
    if (time < arrivals[n]) {
      const duration = arrivals[n] - departures[n - 1];
      const fraction = duration > 0 ? (time - departures[n - 1]) / duration : 1;
      return {position: n - 1 + Math.max(0, Math.min(1, fraction)), holding: false};
    }
    if (time <= departures[n]) {
      return {position: n, holding: holds[n] > 0 && time >= departures[n] - holds[n]};
    }
  }
  return {position: last, holding: false};
}
if (typeof module !== 'undefined') module.exports = {tripState};

if (typeof document !== 'undefined') (() => {
  const data = JSON.parse(document.getElementById('playback-data').textContent);
  const root = document.getElementById('playback');
  const svg = document.getElementById('bus-strip');
  const select = document.getElementById('bus-policy');
  const button = document.getElementById('bus-play');
  const speed = document.getElementById('bus-speed');
  const scrub = document.getElementById('bus-time');
  const clock = document.getElementById('bus-clock');
  const description = document.getElementById('bus-strategy');
  const ns = 'http://www.w3.org/2000/svg';
  function element(tag, attrs, text) {
    const node = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    svg.appendChild(node);
    return node;
  }
  let width = Math.max(250, svg.clientWidth);
  const x = i => 18 + i * (width - 36) / (data.stops.length - 1);
  const track = element('line', {y1: 65, y2: 65, stroke: 'black'});
  const marks = data.stops.map((stop, i) => {
    const tick = element('line', {y1: 60, y2: 70, stroke: 'black'});
    const label = element('text', {'font-size': 12, y: 95, 'text-anchor': i === 0 ? 'start' : i === data.stops.length - 1 ? 'end' : 'middle'},
      i === 0 || i === data.stops.length - 1 || stop.startsWith('IU:') ? stop.split(':')[0] : '');
    const title = document.createElementNS(ns, 'title');
    title.textContent = stop;
    tick.appendChild(title);
    return {tick, label};
  });
  Object.entries(data.policies).forEach(([key, policy]) => {
    const option = document.createElement('option');
    option.value = key;
    option.textContent = policy.name;
    select.appendChild(option);
  });
  const buses = data.policies[select.value].departures.map((_, i) => {
    const rect = element('rect', {width: 14, height: 8, y: 61, fill: 'black', stroke: 'black'});
    const title = document.createElementNS(ns, 'title');
    title.textContent = 'Trip ' + (i + 1);
    rect.appendChild(title);
    return rect;
  });
  const all = Object.values(data.policies);
  const start = Math.min(...all.flatMap(p => p.departures.map(row => row[0])));
  const end = Math.max(...all.flatMap(p => p.departures.map(row => row[row.length - 1])));
  scrub.min = start;
  scrub.max = end;
  let t = start, previous = null, frameId = null, visible = true;
  description.textContent = data.policies[select.value].description;
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  button.textContent = playing ? 'Pause' : 'Play';
  button.setAttribute('aria-pressed', String(playing));
  function draw() {
    const p = data.policies[select.value];
    buses.forEach((rect, m) => {
      const dep = p.departures[m], arr = p.arrivals[m];
      const state = tripState(arr, dep, p.holds[m], t);
      rect.style.display = state ? '' : 'none';
      if (!state) return;
      const {position, holding} = state;
      rect.setAttribute('x', x(position) - 7);
      rect.setAttribute('fill', holding ? 'white' : 'black');
      rect.firstChild.textContent = 'Trip ' + (m + 1) + (holding ? ' holding' : '');
    });
    const hours = Math.floor(t / 3600), minutes = Math.floor(t / 60) % 60, seconds = Math.floor(t) % 60;
    clock.textContent = String(hours).padStart(2, '0') + ':' + String(minutes).padStart(2, '0') + ':' + String(seconds).padStart(2, '0');
    scrub.value = t;
    scrub.setAttribute('aria-valuetext', clock.textContent);
  }
  function schedule() {
    if (playing && visible && !document.hidden && frameId === null) frameId = requestAnimationFrame(frame);
  }
  function resetFrame() {
    if (frameId !== null) cancelAnimationFrame(frameId);
    frameId = previous = null;
  }
  function setPlaying(value) {
    playing = value;
    button.textContent = playing ? 'Pause' : 'Play';
    button.setAttribute('aria-pressed', String(playing));
    resetFrame();
    schedule();
  }
  function frame(now) {
    frameId = null;
    if (previous !== null) t = Math.min(end, t + Math.min((now - previous) / 1000, 0.1) * Number(speed.value));
    previous = now;
    draw();
    if (t >= end) setPlaying(false);
    else schedule();
  }
  button.addEventListener('click', () => {
    if (!playing && t >= end) t = start;
    setPlaying(!playing);
    draw();
  });
  select.addEventListener('change', () => {
    setPlaying(false);
    description.textContent = data.policies[select.value].description;
    draw();
  });
  speed.addEventListener('change', () => { previous = null; });
  scrub.addEventListener('input', () => { setPlaying(false); t = Number(scrub.value); draw(); });
  document.addEventListener('visibilitychange', () => { resetFrame(); schedule(); });
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    resetFrame();
    schedule();
  }).observe(root);
  new ResizeObserver(() => {
    width = Math.max(250, svg.clientWidth);
    svg.setAttribute('viewBox', `0 0 ${width} 150`);
    track.setAttribute('x1', x(0));
    track.setAttribute('x2', x(data.stops.length - 1));
    marks.forEach(({tick, label}, i) => {
      tick.setAttribute('x1', x(i)); tick.setAttribute('x2', x(i)); label.setAttribute('x', x(i));
    });
    draw();
  }).observe(svg);
  draw();
  schedule();
})();
