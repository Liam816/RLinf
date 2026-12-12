"use strict";

const el = id => document.getElementById(id);
const video = el("source");
const seek = el("seek");
const graph = el("graph");
const plot = el("plot");
const tip = el("tooltip");
const frameInput = el("frame");
const views = el("views");
const cameraNames = ["俯视", "左腕", "右腕"];
const cameras = cameraNames.map((label, index) => {
  const node = el("cameraTemplate").content.firstElementChild.cloneNode(true);
  node.querySelector(".cameraLabel span").textContent = label;
  node.setAttribute("aria-label", "放大或还原" + label + "相机");
  node.onclick = () => focusView(index);
  views.insertBefore(node, el("status"));
  return {node, canvas: node.querySelector("canvas"), ctx: node.querySelector("canvas").getContext("2d")};
});
const svgNS = "http://www.w3.org/2000/svg";
const create = (parent, tag, attrs, text) => {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
};
const fmt = v => v.toFixed(4);
const signed = (v, digits = 6) => (v > 0 ? "+" : "") + v.toFixed(digits);
const polarity = v => v > 0 ? "positive" : v < 0 ? "negative" : "";
const seconds = i => (i / run.fps).toFixed(3);
const clamp = i => Math.max(0, Math.min(last, Math.round(i)));
const delta = (ep, i) => Math.abs(ep.prediction[i] - ep.target[i]);
let run, episode, order, chart, current = 0, last = 0;
let sorted = false, errorMode = false, focused = -1, ready = false;
let dragging = false, animation = 0, waitingFor = null;

function focusView(index) {
  focused = index === focused ? -1 : index;
  views.classList.toggle("focused", focused !== -1);
  cameras.forEach(({node}, i) => {
    node.classList.toggle("selected", i === focused);
    node.setAttribute("aria-pressed", i === focused);
    node.querySelector(".zoom use").setAttribute("href", i === focused ? "#close" : "#expand");
  });
}

function series(values, x, y) {
  return values.map((v, i) => x(i).toFixed(2) + "," + y(v).toFixed(2)).join(" ");
}

function renderList() {
  order = [...run.episodes].sort((a, b) => sorted ? b.mae - a.mae || a.id - b.id : a.id - b.id);
  el("sortButton").querySelector("span").textContent = sorted ? "按误差 ↓" : "按编号";
  el("sortButton").setAttribute("aria-pressed", sorted);
  const list = el("episodes");
  list.replaceChildren();
  for (const ep of order) {
    const button = document.createElement("button");
    button.className = "row";
    button.dataset.id = ep.id;
    button.onclick = () => selectEpisode(ep);
    button.setAttribute("aria-label", "Episode " + ep.id + "，MAE " + fmt(ep.mae));
    const label = document.createElement("span");
    label.textContent = ep.id;
    button.append(label);
    const spark = create(button, "svg", {viewBox:"0 0 80 24", preserveAspectRatio:"none", "aria-hidden":true});
    const lo = Math.min(...ep.prediction, ...ep.target), hi = Math.max(...ep.prediction, ...ep.target);
    const x = i => 1 + 78 * i / Math.max(1, ep.target.length - 1);
    const y = v => 22 - 20 * (v - lo) / (hi - lo || 1);
    create(spark,"polyline",{class:"reference", points:series(ep.target,x,y)});
    create(spark,"polyline",{class:"spark", points:series(ep.prediction,x,y)});
    const score = document.createElement("span");
    score.textContent = fmt(ep.mae);
    button.append(score);
    list.append(button);
  }
  if (episode) highlight();
}

function highlight() {
  const selected = order.indexOf(episode);
  el("previous").disabled = selected === 0;
  el("next").disabled = selected === order.length - 1;
  for (const row of el("episodes").children) {
    const active = Number(row.dataset.id) === episode.id;
    row.setAttribute("aria-current", active);
    if (active) {
      const list = el("episodes");
      const rowY = row.getBoundingClientRect(), box = list.getBoundingClientRect();
      if (rowY.top < box.top || rowY.bottom > box.bottom) {
        list.scrollTop += rowY.top - box.top - box.height / 2 + rowY.height / 2;
      }
    }
  }
}

function status(message, bad = false) {
  el("status").hidden = !message;
  el("status").classList.toggle("bad", bad);
  el("status").textContent = message;
}

function selectEpisode(ep) {
  document.body.classList.remove("drawerOpen");
  if (!ep || (ep === episode && ready)) return;
  video.pause();
  playing(false);
  ready = false;
  waitingFor = null;
  if (focused !== -1) focusView(-1);
  status("正在加载三路画面…");
  episode = ep;
  last = ep.target.length - 1;
  current = 0;
  seek.max = last;
  frameInput.max = last;
  el("episodeTitle").textContent = "Episode " + ep.id;
  el("length").textContent = (last + 1) + " 帧 · " + run.fps + " FPS";
  el("mae").textContent = fmt(ep.mae);
  el("duration").textContent = seconds(last);
  el("last").textContent = "/ " + last;
  el("peak").title = "第 " + ep.peak + " 帧 · 绝对误差 " + fmt(delta(ep, ep.peak)) + " (M)";
  document.title = "Episode " + ep.id + " · " + el("splitTitle").textContent + " · RLinf";
  history.replaceState(null, "", positionHash(0));
  highlight();
  setupAdvantage(ep);
  renderChart();
  updateReadout(0);
  video.src = "/media/" + ep.id + ".mp4";
  video.load();
  video.playbackRate = Number(el("speed").value);
}

const splitButtons = [...el("splitPicker").querySelectorAll("button")];
const runs = new Map(), positions = new Map();
let requestId = 0;

function positionHash(frame) {
  const key = run.split === "train" ? "split=train&" : "";
  return "#" + key + "episode=" + episode.id + (frame ? "&frame=" + frame : "");
}

function renderRun(data) {
  run = data;
  const train = run.split === "train";
  el("splitPicker").hidden = !run.available_splits.includes("train");
  for (const button of splitButtons) {
    button.setAttribute("aria-pressed", button.dataset.split === run.split);
  }
  el("splitTitle").textContent = train ? "训练轨迹" : "测试轨迹";
  el("maeLabel").textContent = train ? "训练集 MAE" : "测试集 MAE";
  el("model").textContent = run.model.replace(/-Instruct$/, "");
  el("model").title = run.experiment + " / " + run.model;
  el("stepLabel").textContent = "Step " + run.step.toLocaleString("en-US");
  el("total").textContent = run.episodes.length;
  el("overall").textContent = fmt(run.mae);
  el("frameTotal").textContent = run.episodes.length + " 条轨迹 · " + run.frames.toLocaleString("en-US") + " 帧";
  cameras.forEach(({node},i) => { node.title = cameraNames[i] + " · " + run.cameras[i]; });
  episode = null;
  el("episodes").scrollTop = 0;
  renderList();
}

async function showSplit(name, position) {
  const id = ++requestId;
  for (const button of splitButtons) button.removeAttribute("aria-busy");
  if (run?.split !== name) {
    video.pause();
    const button = splitButtons.find(b => b.dataset.split === name);
    if (!runs.has(name)) {
      button.setAttribute("aria-busy", "true");
      status(name === "train" ? "正在读取训练集预测…" : "正在读取测试集预测…");
      try {
        const response = await fetch("/api/replay?split=" + name);
        if (!response.ok) throw new Error("无法读取所选数据集");
        // A running test-only server can serve updated static assets before it restarts.
        const data = {split: "test", available_splits: ["test"], ...await response.json()};
        if (data.split !== name) throw new Error("所选数据集尚未提供评估结果");
        if (id !== requestId) return;
        runs.set(name, data);
      } catch (err) {
        if (id === requestId) status("加载失败，请检查回放服务。" + err.message, true);
        return;
      } finally {
        if (id === requestId) button.removeAttribute("aria-busy");
      }
    }
    if (episode) positions.set(run.split, {id: episode.id, frame: waitingFor ?? current});
    renderRun(runs.get(name));
  } else if (!position) {
    if (ready) status("");
    return;
  }
  const dest = position ?? positions.get(name);
  const selected = order.find(ep => ep.id === dest?.id);
  selectEpisode(selected || order[0]);
  if (selected && dest.frame) jump(dest.frame);
  else if (current || waitingFor !== null) jump(0);
}

function openPosition() {
  const params = new URLSearchParams(location.hash.slice(1));
  const name = params.get("split") === "train" ? "train" : "test";
  showSplit(name, {
    id: params.has("episode") ? Number(params.get("episode")) : null,
    frame: Number(params.get("frame")),
  });
}

// Save only settled positions so scrubbing does not flood the history API.
let positionTimer;
function savePosition() {
  clearTimeout(positionTimer);
  positionTimer = setTimeout(() => {
    if (ready && video.paused && !video.seeking && waitingFor === null) {
      const hash = positionHash(current);
      if (location.hash !== hash) history.replaceState(null, "", hash);
    }
  }, 150);
}

function setupAdvantage(ep) {
  const scores = ep.advantage;
  el("advSection").hidden = !scores;
  plot.classList.toggle("hasAdvantage", !!scores);
  if (!scores) return;
  const config = run.advantage;
  el("advConfig").textContent = "RECAP · N=" + config.lookahead_step + " · γ=" + config.gamma;
  el("advConfig").title = "前看 " + config.lookahead_step + " 帧，跨过轨迹终点时后续 Value 取 0";
  for (const [id, value] of [["advMin", Math.min(...scores)], ["advMax", Math.max(...scores)]]) {
    const button = el(id), label = button.querySelector("span");
    const index = scores.indexOf(value);
    label.textContent = signed(value, 4);
    label.className = polarity(value);
    button.title = "第 " + index + " 帧 · " + seconds(index) + " s";
    button.onclick = () => jump(index);
  }
}

function drawAdvantage(x, left, right, width) {
  const svg = el("advGraph"), height = el("advPlot").clientHeight;
  const scores = episode.advantage;
  const top = 11, bottom = height - 25;
  const max = Math.max(...scores.map(Math.abs)) || 0.01;
  const unit = 10 ** Math.floor(Math.log10(max));
  const bound = Math.ceil(max / unit) * unit;
  const y = v => top + (bottom - top) * (1 - v / bound) / 2;
  svg.replaceChildren();
  svg.setAttribute("viewBox", "0 0 " + width + " " + height);
  const gradient = create(create(svg, "defs", {}), "linearGradient", {
    id:"advInk", gradientUnits:"userSpaceOnUse", x1:0, x2:0, y1:top, y2:bottom,
  });
  create(gradient, "stop", {offset:"50%", "stop-color":"var(--positive)"});
  create(gradient, "stop", {offset:"50%", "stop-color":"var(--negative)"});
  for (const v of [bound, 0, -bound]) {
    const label = v === 0 ? "0" : Number(v.toPrecision(2)).toString();
    create(svg, "line", {class:v === 0 ? "advZero" : "gridLine", x1:left, x2:right, y1:y(v), y2:y(v)});
    create(svg, "text", {x:left - 10, y:y(v) + 4, "text-anchor":"end"}, label);
  }
  const points = series(scores, x, y);
  create(svg, "polygon", {class:"advArea", points:left + "," + y(0) + " " + points + " " + x(last) + "," + y(0)});
  create(svg, "polyline", {class:"advTrace", points});
  create(svg, "line", {id:"advPreview", y1:top, y2:bottom, visibility:"hidden"});
  const cursor = create(svg, "g", {id:"advCursor"});
  create(cursor, "line", {x1:0, x2:0, y1:top, y2:bottom});
  create(cursor, "circle", {cx:0, r:4.5});
  return {svg, top, bottom, height, y, cursor};
}

function renderChart() {
  if (!episode) return;
  const width = plot.clientWidth, height = el("valuePlot").clientHeight;
  if (width < 100 || height < 70) return;
  const left = 50, right = width - 19, top = 12, bottom = height - (episode.advantage ? 10 : 29);
  const predicted = episode.prediction, truth = episode.target;
  const errors = predicted.map((v, i) => Math.abs(v - truth[i]));
  const minimum = errorMode ? 0 : Math.min(0, ...predicted, ...truth);
  const maximum = errorMode ? Math.max(...errors) : Math.max(0, ...predicted, ...truth);
  const step = niceTick((maximum - minimum || .1) / (height > 245 ? 6 : 4));
  const low = Math.floor(minimum / step) * step, high = Math.ceil(maximum / step) * step;
  const x = i => left + (right - left) * i / Math.max(1, last);
  const y = v => top + (bottom - top) * (high - v) / (high - low || 1);
  const sx = v => x(v * run.fps);
  const adv = episode.advantage ? drawAdvantage(x, left, right, width) : null;
  chart = {left, right, top, bottom, x, y, adv};
  graph.replaceChildren();
  graph.setAttribute("viewBox", "0 0 " + width + " " + height);
  tip.hidden = true;
  for (let v = low; v <= high + step / 100; v += step) {
    const label = Math.abs(v) < step / 100 ? "0" : v.toFixed(step < .01 ? 3 : 2);
    create(graph, "line", {class:"gridLine", x1:left, x2:right, y1:y(v), y2:y(v)});
    create(graph, "text", {x:left - 10, y:y(v) + 4, "text-anchor":"end"}, label);
  }
  const timeAxis = adv ? adv.svg : graph, axisY = (adv ? adv.height : height) - 7;
  const end = last / run.fps;
  const tick = niceTick(end / Math.max(2, Math.floor((right - left) / 95)));
  for (let t = 0; t <= end; t += tick) {
    if (t > 0 && right - sx(t) < 55) break;
    create(graph, "line", {class:"gridLine gridX", x1:sx(t), x2:sx(t), y1:top, y2:bottom});
    if (adv) create(adv.svg, "line", {class:"gridLine gridX", x1:sx(t), x2:sx(t), y1:adv.top, y2:adv.bottom});
    create(timeAxis, "text", {x:sx(t), y:axisY, "text-anchor":"middle"}, Number(t.toFixed(3)) + "s");
  }
  if (last) create(timeAxis, "text", {x:right + 9, y:axisY, "text-anchor":"end"}, end.toFixed(2) + "s");
  if (errorMode) {
    const path = series(errors, x, y);
    create(graph,"polygon",{class:"area", points:left + "," + bottom + " " + path + " " + right + "," + bottom});
    create(graph,"polyline",{class:"diff", points:path});
  } else {
    const path = series(predicted,x,y);
    const backwards = series([...truth].reverse(), i => x(last-i), y);
    create(graph,"polygon",{class:"band", points:path + " " + backwards});
    create(graph,"polyline",{class:"truth", points:series(truth,x,y)});
    create(graph,"polyline",{class:"trace", points:path});
  }
  create(graph,"line",{id:"preview", y1:top, y2:bottom, visibility:"hidden"});
  const cursor = create(graph,"g",{id:"cursor"});
  create(cursor,"line",{x1:0,x2:0,y1:top,y2:bottom});
  create(cursor,"circle",{class:errorMode ? "errorDot" : "traceDot",r:5,cx:0});
  if (!errorMode) create(cursor,"circle",{class:"truthDot",r:4.5,cx:0});
  moveCursor(current);
}

function niceTick(raw) {
  const unit = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  return [1, 2, 2.5, 5, 10].find(n => n * unit >= raw) * unit;
}

function moveCursor(i) {
  if (!chart) return;
  const cursor = el("cursor");
  const position = "translate(" + chart.x(i) + " 0)";
  cursor.setAttribute("transform", position);
  if (chart.adv) {
    const value = episode.advantage[i];
    const dot = chart.adv.cursor.lastElementChild;
    chart.adv.cursor.setAttribute("transform", position);
    dot.setAttribute("cy", chart.adv.y(value));
    dot.setAttribute("class", polarity(value));
  }
  cursor.children[1].setAttribute("cy", chart.y(errorMode ? delta(episode,i) : episode.prediction[i]));
  if (!errorMode) cursor.children[2].setAttribute("cy", chart.y(episode.target[i]));
}

function updateReadout(i) {
  current = i;
  seek.value = i;
  seek.style.setProperty("--pos", (100 * i / Math.max(1, last)) + "%");
  el("current").textContent = seconds(i);
  if (document.activeElement !== frameInput) frameInput.value = i;
  el("prediction").textContent = fmt(episode.prediction[i]);
  el("target").textContent = fmt(episode.target[i]);
  el("error").textContent = fmt(delta(episode, i));
  if (episode.advantage) {
    const value = episode.advantage[i];
    el("advantage").textContent = signed(value);
    el("advantage").className = polarity(value);
  }
  el("back").disabled = i === 0;
  el("forward").disabled = i === last;
  moveCursor(i);
}

// The three canvases and cursor are painted from the same presented video frame.
function paint(mediaTime) {
  if (!ready || video.seeking || video.readyState < 2) return;
  const i = clamp(mediaTime * run.fps);
  const w = video.videoWidth / cameras.length, h = video.videoHeight;
  for (const [index,{canvas,ctx}] of cameras.entries()) {
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.drawImage(video, index*w, 0, w, h, 0, 0, w, h);
  }
  updateReadout(i);
}

function tick() {
  if (video.paused || !ready) return;
  if ("requestVideoFrameCallback" in video) {
    animation = video.requestVideoFrameCallback((_, meta) => {
      if (!video.paused) paint(meta.mediaTime);
      tick();
    });
  } else {
    animation = requestAnimationFrame(() => {
      paint(Math.floor(video.currentTime * run.fps + .0001) / run.fps);
      tick();
    });
  }
}

function playing(active) {
  const button = el("toggle");
  button.querySelector("use").setAttribute("href", active ? "#pause" : "#play");
  button.setAttribute("aria-label", active ? "暂停" : "播放");
  button.title = button.getAttribute("aria-label") + " (空格)";
}
video.onloadeddata = () => {
  if (!episode || video.readyState < 2) return;
  ready = true;
  video.playbackRate = Number(el("speed").value);
  status("");
  paint(0);
  if (waitingFor !== null) jump(waitingFor);
};
video.onplay = () => { playing(true); tick(); };
video.onpause = () => {
  playing(false);
  if ("cancelVideoFrameCallback" in video) video.cancelVideoFrameCallback(animation);
  else cancelAnimationFrame(animation);
  if (!video.seeking && ready) {
    paint(Math.floor(video.currentTime * run.fps + .0001) / run.fps);
    savePosition();
  }
};
video.onseeked = () => {
  if (!ready || video.seeking) return;
  const i = clamp(Math.floor(video.currentTime * run.fps + .0001));
  if (waitingFor !== null && i !== waitingFor) return;
  waitingFor = null;
  paint(i / run.fps);
  savePosition();
};
video.onended = () => paint(last / run.fps);
video.onerror = () => {
  ready = false;
  status("无法解码视频。请检查连接或使用支持 H.264 的浏览器。", true);
};

function jump(index) {
  if (!episode || !Number.isFinite(index)) return;
  video.pause();
  const i = clamp(index);
  waitingFor = i;
  if (!ready) return;
  // Aim inside the frame, avoiding ambiguous times on exact decode boundaries.
  video.currentTime = (i + .25) / run.fps;
  if (document.activeElement === frameInput) frameInput.value = i;
}
async function togglePlay() {
  if (!ready) return;
  if (!video.paused) return video.pause();
  waitingFor = null;
  if (video.ended || current === last) video.currentTime = 0;
  try { await video.play(); }
  catch (err) { if (err.name !== "AbortError") status("播放失败，请重新选择轨迹。", true); }
}
function hover(event) {
  const px = event.clientX - plot.getBoundingClientRect().left;
  const i = clamp((px - chart.left) / (chart.right - chart.left) * last);
  if (dragging) {
    if (i !== (waitingFor ?? current)) jump(i);
    return;
  }
  const x = chart.x(i);
  if (event.target.closest(".advHead")) return hidePreview();
  for (const preview of [el("preview"), el("advPreview")]) {
    if (!preview) continue;
    preview.setAttribute("visibility", "visible");
    preview.setAttribute("x1", x);
    preview.setAttribute("x2", x);
  }
  tip.hidden = false;
  const w = tip.offsetWidth;
  const nearLeft = x + w + 12 > plot.clientWidth ? x - w - 12 : x + 12;
  tip.style.left = Math.max(0, Math.min(plot.clientWidth - w, nearLeft)) + "px";
  tip.replaceChildren();
  const rows = [
    ["帧 " + i, seconds(i) + " s", ""],
    ["预测值", episode.prediction[i].toFixed(6), "predText"],
    ["真实值 GT", episode.target[i].toFixed(6), "gtText"],
    ["绝对误差", delta(episode,i).toFixed(6), "errText"],
  ];
  if (episode.advantage) {
    const value = episode.advantage[i];
    rows.push(["Advantage", signed(value), polarity(value)]);
  }
  for (const [label,value,cls] of rows) {
    const line = document.createElement("div"), number = document.createElement("span");
    number.className = cls;
    number.textContent = value;
    line.append(label, number);
    tip.append(line);
  }
}
function hidePreview() {
  tip.hidden = true;
  el("preview")?.setAttribute("visibility","hidden");
  el("advPreview")?.setAttribute("visibility","hidden");
}
let hoverAnimation;
plot.onpointermove = event => {
  if (!chart) return;
  cancelAnimationFrame(hoverAnimation);
  hoverAnimation = requestAnimationFrame(() => hover(event));
};
plot.onpointerdown = event => {
  if (!chart || event.button !== 0 || event.target.closest(".advHead")) return;
  video.pause();
  hidePreview();
  plot.setPointerCapture(event.pointerId);
  dragging = true;
  hover(event);
};
plot.onpointerup = event => {
  cancelAnimationFrame(hoverAnimation);
  if (dragging) hover(event);
  dragging = false;
};
plot.onpointercancel = () => { dragging = false; hidePreview(); };
plot.onpointerleave = () => { cancelAnimationFrame(hoverAnimation); hidePreview(); };
const resizeChart = new ResizeObserver(renderChart);
resizeChart.observe(el("valuePlot"));
resizeChart.observe(el("advPlot"));
seek.oninput = () => jump(Number(seek.value));
frameInput.onfocus = () => video.pause();
frameInput.onchange = () => jump(frameInput.valueAsNumber);
frameInput.onkeydown = e => { if (e.key === "Enter") frameInput.blur(); };
frameInput.onblur = () => { frameInput.value = waitingFor ?? current; };
el("toggle").onclick = togglePlay;
el("back").onclick = () => jump((waitingFor ?? current) - 1);
el("forward").onclick = () => jump((waitingFor ?? current) + 1);
el("peak").onclick = () => { if (episode) jump(episode.peak); };
el("previous").onclick = () => selectEpisode(order?.[order.indexOf(episode) - 1]);
el("next").onclick = () => selectEpisode(order?.[order.indexOf(episode) + 1]);
el("speed").onchange = e => { video.playbackRate = Number(e.target.value); };
el("loopToggle").onclick = () => {
  video.loop = !video.loop;
  el("loopToggle").setAttribute("aria-pressed", video.loop);
};
el("sortButton").onclick = () => {
  if (!run) return;
  sorted = !sorted;
  renderList();
  el("episodes").scrollTop = 0;
};
for (const name of ["values","errors"]) {
  el(name).onclick = () => {
    errorMode = name === "errors";
    el("values").setAttribute("aria-pressed", !errorMode);
    el("errors").setAttribute("aria-pressed", errorMode);
    el("chartTitle").lastChild.textContent = errorMode ? "绝对误差" : "Value 曲线";
    renderChart();
  };
}
el("drawer").onclick = () => {
  document.body.classList.add("drawerOpen");
  if (episode) highlight();
};
el("scrim").onclick = el("closeDrawer").onclick = () => document.body.classList.remove("drawerOpen");
el("help").onclick = () => { video.pause(); el("shortcuts").showModal(); };
el("closeHelp").onclick = () => el("shortcuts").close();
document.addEventListener("keydown", e => {
  if (!episode || e.altKey || e.ctrlKey || e.metaKey || el("shortcuts").open) return;
  if (e.key === "Escape") {
    focusView(-1);
    document.body.classList.remove("drawerOpen");
    return;
  }
  if (e.target.matches("input, select, textarea") || (e.key === " " && e.target.matches("button:focus-visible"))) return;
  const action = {" ":"toggle", ArrowLeft:"back", ArrowRight:"forward", ArrowUp:"previous", ArrowDown:"next", m:"peak", l:"loopToggle", "?":"help"}[e.key];
  if (action) { e.preventDefault(); el(action).click(); }
});

for (const button of splitButtons) {
  button.onclick = () => showSplit(button.dataset.split);
}
window.addEventListener("hashchange", openPosition);
openPosition();
