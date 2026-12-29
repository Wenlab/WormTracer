import { Viewer, get, clamp } from "./viewer.js";
import { Timeline } from "./timeline.js";

const fmt = n => n.toLocaleString("en-US");
const viewer = new Viewer((points, tool) => change({
  action: tool === "move" ? "move" : "draw", points
}), pause);
const timeline = new Timeline(seek, selected, pause);
let recording = 0;
let data;
let current;
let target = 0;
let requestId = 0;
let loading = false;
let busy = false;
const maxPreviewRate = 30;
let frameRate = get("speed").valueAsNumber;
let playback = null;
let reviews = [];

function status(text, kind = "") {
  get("saveState").textContent = text;
  get("saveState").className = "save-state " + kind;
}

function report(error) {
  const message = get("error");
  message.querySelector("span").textContent = error.message;
  message.hidden = false;
}

function updateButtons() {
  const waiting = loading && !playback;
  const ready = Boolean(current && !busy && !waiting);
  const hasLine = Boolean(current?.points || current?.initial);
  viewer.locked = !ready;
  get("recording").disabled = busy;
  get("undo").disabled = !data?.canUndo || busy || waiting;
  get("redo").disabled = !data?.canRedo || busy || waiting;
  get("export").disabled = !data || busy;
  get("deleteFrame").disabled = !ready || !current.points;
  get("flip").disabled = !ready || !hasLine;
  get("apply").disabled = !ready || !current.initial;
  get("back").disabled = !data || busy || target === 0;
  get("next").disabled = !data || busy || target === data.count - 1;
  get("play").disabled = !data || busy;
  get("frame").disabled = !data || busy;
  get("prevReview").disabled = get("nextReview").disabled = !reviews.length || busy;
  get("nextMissing").disabled = !data?.missing.length || busy;
  get("deleteRange").disabled = !timeline.selection || busy || waiting;
  document.querySelectorAll("[data-tool]").forEach(button => {
    button.disabled = !ready || (button.dataset.tool !== "draw" && !hasLine);
  });
}

async function api(path, body) {
  const options = body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
  } : {};
  const response = await fetch("/api/" + path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function setData(result, reset = false) {
  data = result;
  if (reset) {
    reviews = data.review.filter((i, k) => !k || data.review[k - 1] !== i - 1);
    for (const key of ["frame", "from", "to"]) get(key).max = data.count - 1;
    get("frameEnd").textContent = "/ " + fmt(data.count - 1);
    get("reviewCount").textContent = fmt(data.review.length);
    get("export").title = "导出当前记录到 " + data.output;
  }
  get("editedCount").textContent = fmt(data.edited.length);
  get("missingCount").textContent = fmt(data.missing.length);
  timeline.update(data, reset);
}

function showFrame(frame, image) {
  current = frame;
  const { index, points, previous, initial } = frame;
  get("file").textContent = frame.filename;
  get("frame").value = index;
  get("block").textContent = frame.block;
  get("source").textContent = ({ manual: "已校正", missing: "无结果" })[frame.source] || frame.source;
  get("source").classList.toggle("missing", !points);
  get("indicator").hidden = !!points && !frame.review;
  get("indicator").textContent = points ? "原始待复核" : initial ? "初始线 · 待应用" : "无结果";
  get("reference").hidden = !!points;
  get("apply").hidden = !initial;
  get("referenceText").textContent = initial
    ? `虚线来自第 ${previous} 帧，调整或应用后保存。`
    : "前面没有有效结果，请从头端到尾端重画。";
  const step = data.steps[index];
  get("step").textContent = step < 0 ? "—" : (step / 1000).toFixed(2) + " px";
  let length = 0;
  if (points) {
    for (let i = 1; i < points.length; i++) {
      length += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
    }
  }
  get("length").textContent = points ? length.toFixed(1) + " px" : "—";
  viewer.show(frame, image);
  timeline.mark(index);
}

async function loadFrame(index) {
  const id = ++requestId;
  target = clamp(index, 0, data.count - 1);
  loading = true;
  updateButtons();
  const params = `?recording=${recording}&index=${target}`;
  const image = new Image();
  image.src = "/api/image" + params;
  const delayed = setTimeout(() => {
    if (id === requestId && !playback) {
      get("load").textContent = `正在读取第 ${target} 帧…`;
      get("load").hidden = false;
    }
  }, 180);
  try {
    const [frame] = await Promise.all([api("frame" + params), image.decode()]);
    if (id !== requestId) return;
    if (frame.revision !== data.revision) {
      const fresh = await api("timeline?recording=" + recording);
      if (id !== requestId) return;
      setData(fresh);
      if (data.revision !== frame.revision) return loadFrame(index);
    }
    showFrame(frame, image);
    get("load").hidden = true;
  } catch (error) {
    if (id !== requestId) return;
    current = null;
    pause();
    get("frame").value = target;
    get("file").textContent = "";
    get("load").textContent = `无法读取第 ${target} 帧，请检查图像路径。${error.message}`;
    get("load").hidden = false;
    timeline.mark(target);
  } finally {
    clearTimeout(delayed);
    if (id === requestId) {
      loading = false;
      updateButtons();
    }
  }
}

async function openRecording(number) {
  if (busy || viewer.drag) return;
  pause();
  busy = true;
  requestId++;
  recording = number;
  data = current = null;
  reviews = [];
  get("load").hidden = false;
  get("load").textContent = "正在读取记录…";
  get("error").hidden = true;
  updateButtons();
  try {
    setData(await api("timeline?recording=" + recording), true);
    viewer.reset();
    viewer.choose("adjust");
    await loadFrame(0);
    status(data.revision ? "已自动保存" : "已就绪");
  } catch (error) {
    status("读取失败", "failed");
    get("load").textContent = error.message;
    report(error);
  } finally {
    busy = false;
    updateButtons();
  }
}

function seek(index) {
  if (!data || busy || viewer.drag || !Number.isInteger(index)) return;
  pause();
  loadFrame(index);
}

function stepFrames(offset) {
  pause();
  seek(target + offset);
}

function pause() {
  if (!playback) return;
  cancelAnimationFrame(playback.animation);
  playback = null;
  // Freeze on the visible image even if a later preview is still decoding.
  if (loading && current) {
    requestId++;
    loading = false;
    target = current.index;
    get("load").hidden = true;
    updateButtons();
  }
  get("play").querySelector("use").setAttribute("href", "#i-play");
}

function advance(now) {
  const run = playback;
  if (!run) return;
  if (!loading && target === data.count - 1) return pause();
  // One request at a time. Pick the frame due now, skipping missed previews.
  const seconds = Math.max(0, now - run.start) / 1000;
  const tick = Math.floor(seconds * Math.min(frameRate, maxPreviewRate));
  if (!loading && tick > run.tick) {
    run.tick = tick;
    const index = run.first + Math.floor(seconds * frameRate);
    if (index > target) loadFrame(Math.min(index, data.count - 1));
  }
  run.animation = requestAnimationFrame(advance);
}

function play() {
  if (playback) return pause();
  if (!data || busy || viewer.drag) return;
  const rewind = !loading && target === data.count - 1;
  playback = { first: rewind ? 0 : target, start: performance.now(), tick: 0 };
  get("play").querySelector("use").setAttribute("href", "#i-pause");
  if (rewind) loadFrame(0);
  playback.animation = requestAnimationFrame(advance);
}

function updateRate() {
  const value = get("speed").valueAsNumber;
  if (!Number.isFinite(value) || value <= 0 || value === frameRate) return;
  frameRate = value;
  if (playback) {
    playback.first = target;
    playback.start = performance.now();
    playback.tick = 0;
  }
}

async function change(command) {
  if (!data || busy || viewer.drag) return;
  pause();
  if (loading) return;
  busy = true;
  updateButtons();
  get("error").hidden = true;
  status("正在保存…", "busy");
  try {
    const result = await api("change?recording=" + recording,
      { index: target, revision: data.revision, ...command });
    setData(result);
    timeline.clear();
    if (command.action === "draw") viewer.choose("adjust");
    const history = command.action === "undo" || command.action === "redo";
    await loadFrame(history || command.action === "delete" ? result.first : target);
    status("已自动保存");
  } catch (error) {
    status("保存失败", "failed");
    report(error);
    viewer.render();
    try {
      setData(await api("timeline?recording=" + recording));
      await loadFrame(target);
    } catch (refreshError) {
      report(refreshError);
    }
  } finally {
    busy = false;
    updateButtons();
  }
}

async function exportFile() {
  if (busy || !data || viewer.drag) return;
  pause();
  busy = true;
  updateButtons();
  status("正在导出…", "busy");
  try {
    const result = await api("export?recording=" + recording, { revision: data.revision });
    status("已导出");
    get("exportPath").textContent = result.path;
    get("exported").showModal();
  } catch (error) {
    status("导出失败", "failed");
    report(error);
  } finally {
    busy = false;
    updateButtons();
  }
}

function selected(range) {
  if (range) {
    get("from").value = range[0];
    get("to").value = range[1];
    get("instructions").textContent = `已选 ${fmt(range[1] - range[0] + 1)} 帧（包含两端）`;
  } else {
    get("from").value = get("to").value = "";
    get("instructions").textContent = "单击定位峰值 · 拖动选择区间 · 滚轮缩放";
  }
  get("zoomRange").hidden = !range;
  get("clear").disabled = !range;
  get("deleteRange").disabled = !range || busy || loading;
}

function enterRange() {
  if (!data) return;
  const [a, b] = [get("from").valueAsNumber, get("to").valueAsNumber];
  if ([a, b].every(n => Number.isInteger(n) && n >= 0 && n < data.count) && a <= b) {
    timeline.range(a, b);
  } else {
    timeline.selection = null;
    get("zoomRange").hidden = true;
    get("clear").disabled = false;
    get("deleteRange").disabled = true;
    get("instructions").textContent = a > b ? "起始帧不能超过结束帧" : `起止帧范围为 0 – ${data.count - 1}`;
    timeline.render();
  }
}

function deleteLines(range) {
  pause();
  if (!range && !current?.points) return;
  const [index, last] = range ?? [target, target];
  if (range && data.missing.filter(i => i >= index && i <= last).length === last - index + 1) {
    report(new Error("该范围已经没有中心线结果。"));
    return;
  }
  change({ action: "delete", index, last });
}

function jumpTo(list, direction) {
  if (!list.length) return;
  if (direction > 0) seek(list.find(i => i > target) ?? list[0]);
  else seek(list.findLast(i => i < target) ?? list.at(-1));
}

get("recording").onchange = event => openRecording(+event.target.value);
get("export").onclick = exportFile;
get("undo").onclick = () => change({ action: "undo" });
get("redo").onclick = () => change({ action: "redo" });
get("apply").onclick = () => change({ action: "apply", previous: current.previous });
get("flip").onclick = () => change({ action: "flip" });
get("deleteFrame").onclick = () => deleteLines();
get("deleteRange").onclick = () => deleteLines(timeline.selection);
get("clear").onclick = () => timeline.clear();
get("back").onclick = () => stepFrames(-1);
get("next").onclick = () => stepFrames(1);
get("prevReview").onclick = () => jumpTo(reviews, -1);
get("nextReview").onclick = () => jumpTo(reviews, 1);
get("nextMissing").onclick = () => jumpTo(data.missing, 1);
get("play").onclick = play;
get("speed").oninput = updateRate;
get("speed").onblur = () => { get("speed").value = frameRate; };
get("frame").onfocus = pause;
get("frame").onchange = event => {
  const index = event.target.valueAsNumber;
  if (Number.isInteger(index)) seek(index);
  else get("frame").value = target;
};
get("from").oninput = get("to").oninput = enterRange;
get("help").onclick = () => {
  pause();
  get("guide").showModal();
};
get("error").querySelector("button").onclick = () => { get("error").hidden = true; };
document.querySelectorAll("[data-close]").forEach(button => {
  button.onclick = () => button.closest("dialog").close();
});
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
window.onbeforeunload = event => {
  if (busy && data) {
    event.preventDefault();
    event.returnValue = "";
  }
};

document.addEventListener("keydown", event => {
  if (document.querySelector("dialog[open]")) return;
  if (event.target.matches("input[type=number],select")) {
    if (event.key === "Enter") event.target.blur();
    return;
  }
  if (event.key === "Escape") {
    viewer.cancel();
    timeline.clear();
    pause();
    return;
  }
  if (busy || !data || viewer.drag || timeline.drag || event.altKey) return;
  const key = event.key.toLowerCase();
  if (event.ctrlKey || event.metaKey) {
    if (key !== "z" && key !== "y") return;
    event.preventDefault();
    get(key === "y" || event.shiftKey ? "redo" : "undo").click();
    return;
  }
  if (key === "a" || key === "d") {
    event.preventDefault();
    stepFrames(key === "a" ? -10 : 10);
    return;
  }
  if (key === "arrowleft" || key === "arrowright") {
    if (event.target.matches("input[type=range]")) return;
    event.preventDefault();
    const direction = key === "arrowleft" ? -1 : 1;
    if (event.shiftKey) {
      pause();
      timeline.adjustBoundary(target, direction);
    } else {
      stepFrames(direction);
    }
    return;
  }
  if (event.repeat) return;
  if (key === " ") {
    event.preventDefault();
    play();
  } else if (key === "enter" && current?.initial && !playback) {
    event.preventDefault();
    get("apply").click();
  } else if (key === "delete" || key === "del") {
    event.preventDefault();
    deleteLines(timeline.selection);
  } else if (key === "h") {
    get("eye").click();
  } else if (key === "f") {
    get("flip").click();
  } else if (key === "?") {
    get("help").click();
  } else if (["1", "2", "3"].includes(key)) {
    document.querySelectorAll("[data-tool]")[Number(key) - 1].click();
  }
});

async function initialize() {
  const catalog = await api("catalog");
  get("dataset").textContent = catalog.dataset;
  const worms = catalog.recordings.map(item => item.worm);
  catalog.recordings.forEach(({ worm, name, count }, index) => {
    const label = worms.indexOf(worm) === worms.lastIndexOf(worm) ? worm : worm + " " + name;
    get("recording").add(new Option(`${label}　·　${fmt(count)} 帧`, index));
  });
  await openRecording(0);
}

initialize().catch(error => {
  status("连接失败", "failed");
  get("load").textContent = error.message;
  report(error);
});
