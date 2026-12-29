import { clamp, get, position, prepareCanvas } from "./viewer.js";

const format = value => value.toLocaleString("en-US");

export class Timeline {
  canvas = get("plot");
  selection = null;
  drag = null;
  left = 39;
  top = 9;
  index = 0;

  constructor(seek, select, pause) {
    this.seek = seek;
    this.select = select;
    this.pause = pause;
    get("timeIn").onclick = () => this.zoom(2);
    get("timeOut").onclick = () => this.zoom(.5);
    get("timeFit").onclick = () => this.fit();
    get("zoomRange").onclick = () => {
      if (!this.selection) return;
      const [a, b] = this.selection;
      const padding = Math.max(3, Math.round((b - a) / 12));
      this.window(a - padding, b - a + padding * 2 + 1);
    };
    this.canvas.onwheel = event => {
      event.preventDefault();
      if (!this.data || this.drag) return;
      this.hideTip();
      const direction = Math.sign(event.deltaY || event.deltaX);
      if (event.shiftKey || event.deltaX) {
        this.window(this.start + direction * Math.ceil(this.size / 5), this.size);
      } else {
        this.zoom(direction > 0 ? 1 / 1.6 : 1.6, this.frameAt(event));
      }
    };
    this.canvas.onpointerdown = event => {
      if (!this.data || this.drag || event.button !== 0) return;
      this.pause();
      this.canvas.setPointerCapture(event.pointerId);
      this.drag = { start: this.frameAt(event), x: event.clientX, id: event.pointerId };
      this.hideTip();
    };
    this.canvas.onpointermove = event => {
      if (!this.data) return;
      if (this.drag) {
        if (event.pointerId !== this.drag.id) return;
        if (Math.abs(event.clientX - this.drag.x) >= 3) this.drag.moved = true;
        if (this.drag.moved) this.range(this.drag.start, this.frameAt(event));
      } else {
        this.showTip(event);
      }
    };
    this.canvas.onpointerup = event => {
      if (event.pointerId !== this.drag?.id) return;
      const { start, moved, x } = this.drag;
      this.drag = null;
      if (moved || Math.abs(event.clientX - x) >= 3) {
        this.range(start, this.frameAt(event));
      } else {
        this.seek(this.peakAt(event));
      }
    };
    this.canvas.onlostpointercapture = () => { this.drag = null; };
    this.canvas.onpointerleave = () => this.hideTip();
    new ResizeObserver(() => this.render()).observe(this.canvas);
  }

  update(data, reset = false) {
    this.data = data;
    if (reset) {
      this.index = 0;
      this.selection = null;
      this.select(null);
      this.fit();
    } else {
      this.render();
    }
  }

  window(start, size) {
    if (!this.data) return;
    this.size = clamp(Math.round(size), Math.min(9, this.data.count), this.data.count);
    this.start = clamp(Math.round(start), 0, this.data.count - this.size);
    this.end = this.start + this.size - 1;
    this.render();
  }

  fit() {
    if (this.data) this.window(0, this.data.count);
  }

  zoom(factor, anchor) {
    if (!this.data) return;
    if (anchor === undefined) {
      anchor = this.index >= this.start && this.index <= this.end
        ? this.index : (this.start + this.end) / 2;
    }
    const size = Math.max(9, this.size / factor);
    this.window(anchor - (anchor - this.start) * size / this.size, size);
  }

  mark(index) {
    this.index = index;
    if (index < this.start || index > this.end) {
      this.window(index - this.size / 2, this.size);
    } else {
      this.positionCursor();
    }
  }

  positionCursor() {
    const cursor = get("playhead");
    cursor.hidden = this.index < this.start || this.index > this.end;
    cursor.style.left = this.x(this.index) + "px";
  }

  range(a, b) {
    this.selection = [Math.min(a, b), Math.max(a, b)];
    this.select(this.selection);
    this.render();
  }

  adjustBoundary(cursor, direction) {
    const [left, right] = this.selection ?? [cursor, cursor];
    this.hideTip();
    if (cursor < left || cursor > right) {
      this.range(Math.min(cursor, left), Math.max(cursor, right));
      return;
    }
    // A coincident pair of endpoints can expand in either direction.
    const atEdge = left !== right && (cursor === left || cursor === right);
    const moveLeft = atEdge ? cursor === left : direction < 0;
    const next = moveLeft
      ? clamp(left + direction, 0, right)
      : clamp(right + direction, left, this.data.count - 1);
    this.range(moveLeft ? right : left, next);
    this.seek(next);
  }

  clear() {
    this.selection = null;
    this.select(null);
    this.render();
  }

  x(index) {
    return this.left + (index - this.start) * this.scale;
  }

  frameAt(event) {
    const [x] = position(this.canvas, event);
    return clamp(this.start + Math.round((x - this.left) / this.scale), this.start, this.end);
  }

  // In the full-recording view one screen pixel may contain dozens of frames.
  peakAt(event) {
    const index = this.frameAt(event);
    if (this.scale >= 1) return index;
    const [x] = position(this.canvas, event);
    const pixel = clamp(Math.round(x - this.left), 0, this.width);
    return this.peaks[pixel] ?? index;
  }

  hideTip() {
    get("tooltip").hidden = true;
  }

  showTip(event) {
    const index = this.peakAt(event);
    const val = this.data.steps[index];
    const tip = get("tooltip");
    const rate = val < 0 ? "—" : (val / 1000).toFixed(2) + " px/帧";
    tip.textContent = `第 ${format(index)} 帧　${rate}`;
    tip.hidden = false;
    tip.style.left = clamp(this.x(index) + 8, 0, this.canvas.clientWidth - tip.offsetWidth) + "px";
  }

  render() {
    if (!this.data) return;
    const { ctx, width, height } = prepareCanvas(this.canvas);
    this.width = Math.max(1, width - this.left - 18);
    this.scale = this.width / Math.max(1, this.size - 1);
    const base = height - 28;
    const steps = this.data.steps;
    this.peaks = [];
    let high = 0;
    for (let i = this.start; i <= this.end; i++) {
      const bin = this.scale < 1 ? Math.round((i - this.start) * this.scale) : i - this.start;
      if (this.peaks[bin] === undefined || steps[i] > steps[this.peaks[bin]]) this.peaks[bin] = i;
      high = Math.max(high, steps[i]);
    }
    const divisions = base > 108 ? 4 : 2;
    const tick = Math.max(.5, Math.ceil(high / (divisions * 500)) / 2);
    const maxValue = tick * 1000 * divisions;
    const y = value => base - value * (base - this.top) / maxValue;

    ctx.font = '11px Inter, "Segoe UI", sans-serif';
    ctx.fillStyle = "#667987";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let j = 0; j <= divisions; j++) {
      const row = y(tick * j * 1000);
      ctx.fillText(String(tick * j), this.left - 9, row);
      ctx.fillStyle = "#e5ebee";
      ctx.fillRect(this.left, row, this.width, 1);
      ctx.fillStyle = "#667987";
    }
    const ticks = clamp(Math.floor(this.width / 105), 2, 10);
    const stride = Math.max(1, Math.ceil((this.size - 1) / ticks));
    for (let i = this.start; i <= this.end; i += stride) {
      if (i !== this.start && i > this.end - .65 * stride) break;
      ctx.textAlign = i === this.start ? "left" : "center";
      ctx.fillText(format(i), this.x(i), height - 9);
    }
    ctx.textAlign = "right";
    ctx.fillText(format(this.end), this.x(this.end), height - 9);

    const gradient = ctx.createLinearGradient(0, this.top, 0, base);
    gradient.addColorStop(0, "#19ac9270");
    gradient.addColorStop(1, "#19ac9215");
    ctx.strokeStyle = "#078575";
    ctx.fillStyle = gradient;
    ctx.lineWidth = 1.4;
    ctx.lineJoin = "round";
    let firstX = null;
    let endX;
    const close = () => {
      if (firstX === null) return;
      ctx.stroke();
      ctx.lineTo(endX, base);
      ctx.lineTo(firstX, base);
      ctx.closePath();
      ctx.fill();
      firstX = null;
    };
    for (const i of this.peaks) {
      if (steps[i] < 0) {
        close();
        continue;
      }
      const x = this.x(i);
      const row = y(steps[i]);
      if (firstX === null) {
        firstX = x;
        ctx.beginPath();
        ctx.moveTo(x, row);
      }
      ctx.lineTo(x, row);
      endX = x;
      if (this.scale > 7) ctx.fillRect(x - 2, row - 2, 4, 4);
    }
    close();

    const band = (a, b, color, top, h) => {
      const start = Math.max(this.left, this.x(a) - this.scale / 2);
      const stop = Math.min(this.left + this.width, this.x(b) + this.scale / 2);
      ctx.fillStyle = color;
      ctx.fillRect(start, top, Math.max(2, stop - start), h);
    };
    for (const [list, color] of [[this.data.review, "#e8a238"], [this.data.edited, "#22ad94"],
                                [this.data.missing, "#e5727c"]]) {
      for (const i of list) {
        if (i < this.start) continue;
        if (i > this.end) break;
        band(i, i, color, base + 3, 4);
      }
    }
    if (this.selection && this.selection[1] >= this.start && this.selection[0] <= this.end) {
      const [a, b] = this.selection;
      band(a, b, "#4c8fe128", this.top - 3, base - this.top + 11);
      for (const i of [a, b]) {
        if (i >= this.start && i <= this.end) band(i, i, "#4785c1aa", base + 8, 2);
      }
    }
    this.positionCursor();
    const factor = this.data.count / this.size;
    get("timeScale").value = Number(factor.toFixed(factor < 10 ? 1 : 0)) + "×";
    get("timeIn").disabled = this.size <= 9;
    get("timeOut").disabled = get("timeFit").disabled = this.size === this.data.count;
  }
}
