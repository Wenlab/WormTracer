export const get = id => document.getElementById(id);
export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

export function position(canvas, event) {
  const box = canvas.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

function dot(ctx, [x, y], radius, color) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#0c2428";
  ctx.stroke();
}

export class Viewer {
  canvas = get("image");
  tool = "adjust";
  visible = true;
  zoom = 1;
  panX = 0;
  panY = 0;
  hover = -1;
  locked = true;
  drag = null;

  constructor(commit, pause) {
    this.commit = commit;
    this.pause = pause;
    for (const button of document.querySelectorAll("[data-tool]")) {
      button.onclick = () => this.choose(button.dataset.tool);
    }
    get("radius").oninput = () => {
      const value = +get("radius").value;
      get("radiusLabel").textContent = value ? `两侧各 ${value} 点` : "仅当前点";
      this.render();
    };
    get("radius").oninput();
    get("zoomIn").onclick = () => this.magnify(1.3);
    get("zoomOut").onclick = () => this.magnify(1 / 1.3);
    get("fit").onclick = () => this.reset();
    get("eye").onclick = () => this.showLine(!this.visible);
    this.canvas.onwheel = event => {
      event.preventDefault();
      this.magnify(Math.exp(-Math.sign(event.deltaY) * 0.2), ...position(this.canvas, event));
    };
    this.canvas.oncontextmenu = event => event.preventDefault();
    this.canvas.onpointerdown = event => this.start(event);
    this.canvas.onpointermove = event => this.move(event);
    this.canvas.onpointerup = event => this.finish(event);
    this.canvas.onpointercancel = () => this.cancel();
    this.canvas.onlostpointercapture = () => this.cancel();
    this.canvas.onpointerleave = () => {
      this.hover = -1;
      if (!this.drag) this.render();
    };
    new ResizeObserver(() => this.render()).observe(this.canvas);
  }

  show(frame, image) {
    this.cancel();
    this.frame = frame;
    this.image = image;
    this.line = frame.points ?? frame.initial;
    this.hover = -1;
    if (!this.line) {
      this.choose("draw");
      this.needsDrawing = true;
    } else if (this.needsDrawing) {
      this.needsDrawing = false;
      this.choose("adjust");
    }
    this.render();
  }

  reset() {
    this.zoom = 1;
    this.panX = this.panY = 0;
    this.render();
  }

  showLine(visible) {
    this.visible = visible;
    get("eye").setAttribute("aria-pressed", String(visible));
    this.render();
  }

  choose(tool) {
    if (this.drag) return;
    this.tool = tool;
    document.querySelectorAll("[data-tool]").forEach(button => {
      button.setAttribute("aria-pressed", String(tool === button.dataset.tool));
    });
    get("brush").hidden = tool !== "adjust";
    get("hint").hidden = tool === "adjust";
    get("hint").textContent = tool === "move"
      ? "在图像上按住左键拖动，整体移动中心线。"
      : "按住左键，从头端连续画到尾端，松开完成。";
    this.showLine(true);
  }

  magnify(factor, x = this.canvas.clientWidth / 2, y = this.canvas.clientHeight / 2) {
    if (this.drag || !this.image) return;
    const zoom = clamp(this.zoom * factor, 1, 12);
    const dx = x - this.canvas.clientWidth / 2;
    const dy = y - this.canvas.clientHeight / 2;
    this.panX = dx - (dx - this.panX) * zoom / this.zoom;
    this.panY = dy - (dy - this.panY) * zoom / this.zoom;
    this.zoom = zoom;
    this.render();
  }

  screen([x, y]) {
    // Point (0, 0) belongs at the center of the first TIFF pixel.
    return [this.left + (x + .5) * this.scale, this.top + (y + .5) * this.scale];
  }

  pixel([x, y]) {
    return [clamp((x - this.left) / this.scale - .5, 0, this.image.width - 1),
            clamp((y - this.top) / this.scale - .5, 0, this.image.height - 1)];
  }

  nearest([x, y]) {
    let best = -1;
    let distance = Math.max(14, this.scale * 1.8);
    this.line?.forEach((point, i) => {
      const [px, py] = this.screen(point);
      const d = Math.hypot(px - x, py - y);
      if (d < distance) {
        best = i;
        distance = d;
      }
    });
    return best;
  }

  start(event) {
    if (!this.image || this.drag || !event.isPrimary) return;
    this.pause();
    if (this.locked) return;
    const xy = position(this.canvas, event);
    const [x, y] = xy;
    const inside = x >= this.left && x < this.left + this.image.width * this.scale
                && y >= this.top && y < this.top + this.image.height * this.scale;
    let tool = event.button === 0 && this.visible ? this.tool : "pan";
    const index = this.nearest(xy);
    if ((tool === "adjust" && index < 0) || (tool === "move" && !this.line)) tool = "pan";
    if (!inside && !(tool === "adjust" && index >= 0)) tool = "pan";
    this.canvas.setPointerCapture(event.pointerId);
    this.drag = { tool, index, x, y, panX: this.panX, panY: this.panY, id: event.pointerId };
    if (tool === "draw") this.drag.preview = [this.pixel(xy)];
    this.hover = index;
    this.render();
  }

  move(event) {
    if (!this.image) return;
    const xy = position(this.canvas, event);
    const drag = this.drag;
    if (!drag) {
      const index = this.visible && this.tool === "adjust" ? this.nearest(xy) : -1;
      this.canvas.style.cursor = !this.visible ? "grab" : this.tool === "draw" ? "crosshair"
        : this.tool === "move" ? "move" : index >= 0 ? "pointer" : "grab";
      if (index !== this.hover) {
        this.hover = index;
        this.render();
      }
      return;
    }
    if (drag.id !== event.pointerId) return;
    const dx = xy[0] - drag.x;
    const dy = xy[1] - drag.y;
    if (drag.tool === "pan") {
      this.panX = drag.panX + dx;
      this.panY = drag.panY + dy;
    } else if (drag.tool === "draw") {
      const point = this.pixel(xy);
      const last = drag.preview.at(-1);
      if (Math.hypot(point[0] - last[0], point[1] - last[1]) >= .4) drag.preview.push(point);
    } else {
      const radius = +get("radius").value;
      let shiftX = dx / this.scale;
      let shiftY = dy / this.scale;
      if (drag.tool === "move") {
        for (const [x, y] of this.line) {
          shiftX = clamp(shiftX, -x, this.image.width - 1 - x);
          shiftY = clamp(shiftY, -y, this.image.height - 1 - y);
        }
      }
      drag.preview = this.line.map(([x, y], i) => {
        const distance = Math.abs(i - drag.index);
        if (drag.tool === "adjust" && distance > radius) return [x, y];
        const weight = drag.tool === "move" ? 1 : (1 + Math.cos(Math.PI * distance / (radius + 1))) / 2;
        return [clamp(x + shiftX * weight, 0, this.image.width - 1),
                clamp(y + shiftY * weight, 0, this.image.height - 1)];
      });
    }
    this.render();
  }

  finish(event) {
    if (event.pointerId !== this.drag?.id) return;
    this.move(event);
    const { tool, preview, x, y } = this.drag;
    const [endX, endY] = position(this.canvas, event);
    this.drag = null;
    this.hover = -1;
    // A click, panning or returning to the original position must leave a gap empty.
    const moved = Math.hypot(x - endX, y - endY) >= 2;
    const changed = tool === "draw" ? preview.length >= 3 || (preview.length === 2 && moved)
      : preview && moved && preview.some(([px, py], i) => px !== this.line[i][0] || py !== this.line[i][1]);
    if (changed) {
      this.commit(preview, tool);
    } else {
      this.render();
    }
  }

  cancel() {
    if (!this.drag) return;
    this.drag = null;
    this.hover = -1;
    this.render();
  }

  render() {
    if (!this.image) return;
    const { ctx, width, height } = prepareCanvas(this.canvas);
    const image = this.image;
    this.scale = Math.min(width / image.width, height / image.height) * this.zoom;
    const w = image.width * this.scale;
    const h = image.height * this.scale;
    const maxX = Math.max(0, (w - width) / 2);
    const maxY = Math.max(0, (h - height) / 2);
    this.panX = clamp(this.panX, -maxX, maxX);
    this.panY = clamp(this.panY, -maxY, maxY);
    this.left = (width - w) / 2 + this.panX;
    this.top = (height - h) / 2 + this.panY;
    ctx.imageSmoothingEnabled = this.scale < 4;
    ctx.drawImage(image, this.left, this.top, w, h);
    get("scale").value = Math.round(this.zoom * 100) + "%";
    const line = this.drag?.preview ?? this.line;
    if (!line || !this.visible) return;
    const ghost = !this.frame.points && !this.drag?.preview;
    const points = line.map(point => this.screen(point));
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.setLineDash(ghost ? [6, 5] : []);
    ctx.beginPath();
    points.forEach(([x, y]) => ctx.lineTo(x, y));
    ctx.lineWidth = 4.2;
    ctx.strokeStyle = "#08191bc9";
    ctx.stroke();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = ghost ? "#ffcd72" : "#56f8c1";
    ctx.stroke();
    ctx.setLineDash([]);
    if (this.tool === "adjust") {
      for (let i = 10; i < points.length - 5; i += 10) {
        dot(ctx, points[i], 2.7, ghost ? "#ffdb96" : "#eafffa");
      }
      if (points[this.hover]) dot(ctx, points[this.hover], 5.5, "#fff");
    }
    dot(ctx, points[0], 5.3, "#56f8c1");
    dot(ctx, points.at(-1), 5.3, "#ffb54b");
  }
}
