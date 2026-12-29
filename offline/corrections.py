"""Non-destructive manual corrections for an offline WormTracer recording."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import threading
from zipfile import ZipFile

import cv2
import numpy as np

from .ir_pass import N_POINTS, sample_line


class Conflict(Exception):
    """The browser is showing a different revision of this recording."""


def frame_number(value, count):
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f"帧序号应在 0 到 {count - 1} 之间")
    return value


def fingerprint(path):
    # Detect replaced extractions without decompressing the entire archive.
    with ZipFile(path) as archive:
        return json.dumps([(item.filename, item.CRC) for item in archive.infolist()])


class Recording:
    def __init__(self, source: Path, images: Path, output: Path):
        self.source = source
        self.images = images
        self.target = output / "centerlines.npz"
        self.journal = output / "corrections.sqlite3"
        self.lock = threading.RLock()
        self.signature = fingerprint(source)
        info = json.loads(source.with_name("summary.json").read_text(encoding="utf-8"))
        self.height, self.width = info["image_shape"]
        self.typical = info.get("reference_length_px")
        with np.load(source) as data:
            self.original = data["points"].astype(np.float32, copy=False)
            self.names = data["filenames"]
            self.blocks = data["block_id"]
            self.sources = data["source"]
            self.review = data["review"]
        self.count = len(self.names)
        if not self.count or self.original.shape != (self.count, N_POINTS, 2):
            raise ValueError(f"中心线数组尺寸异常 {self.original.shape}")
        absent = (self.sources == "missing") | ~np.isfinite(self.original).all(axis=(1, 2))
        self.original[absent] = np.nan
        self.points = self.original.copy()
        self.changed = np.zeros(self.count, bool)
        self.valid = ~absent
        self.steps = np.full(self.count, np.nan, np.float32)
        self.revision = self.cursor = self.last = 0
        if self.journal.exists():
            with closing(sqlite3.connect(self.journal)) as db:
                self._sync(db)
        if not self.revision:
            self._measure(0, self.count - 1)

    def _measure(self, first, last):
        """A change at i affects displacements at both i and i+1."""
        self.valid[first:last+1] = np.isfinite(self.points[first:last+1]).all(axis=(1, 2))
        self.steps[0] = 0 if self.valid[0] else np.nan
        start, stop = max(1, first), min(self.count, last + 2)
        delta = np.diff(self.points[start-1:stop], axis=0)
        self.steps[start:stop] = np.linalg.norm(delta, axis=2).mean(axis=1)

    def _apply(self, first, last, blob):
        line = np.nan if blob is None else np.frombuffer(blob, dtype="<f4").reshape(N_POINTS, 2)
        self.points[first:last+1] = line
        self.changed[first:last+1] = True

    def _sync(self, db):
        # A rejected first edit can leave an empty SQLite file after rollback.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='state'").fetchone():
            return
        signature, revision, cursor = db.execute(
            "SELECT signature, revision, cursor FROM state"
        ).fetchone()
        if signature != self.signature:
            raise Conflict("原始提取文件已改变，请使用新的校正目录")
        if self.revision == revision:
            return
        self.points[:] = self.original
        self.changed.fill(False)
        for action in db.execute(
            "SELECT first, last, line FROM history WHERE id <= ? ORDER BY id", (cursor,)
        ):
            self._apply(*action)
        self._measure(0, self.count - 1)
        self.last = db.execute("SELECT coalesce(max(id), 0) FROM history").fetchone()[0]
        self.revision, self.cursor = revision, cursor

    def _previous(self, index):
        previous = np.flatnonzero(self.valid[:index])
        return int(previous[-1]) if previous.size else None

    def frame(self, index):
        frame_number(index, self.count)
        with self.lock:
            valid = bool(self.valid[index])
            previous = None if valid else self._previous(index)
            kind = "manual" if self.changed[index] else str(self.sources[index])
            return dict(index=index, filename=str(self.names[index]), block=int(self.blocks[index]),
                        revision=self.revision, source=kind if valid else "missing",
                        points=self.points[index].tolist() if valid else None,
                        initial=self.points[previous].tolist() if previous is not None else None,
                        previous=previous, review=bool(self.review[index]))

    def image(self, index):
        frame_number(index, self.count)
        name = str(self.names[index])
        if Path(name).name != name or Path(name).suffix.lower() not in (".tiff", ".tif"):
            raise ValueError("TIFF 文件名无效")
        raw = np.fromfile(self.images / name, dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
        if frame is None or frame.shape != (self.height, self.width):
            raise ValueError(f"原图损坏或尺寸不符 {name}")
        ok, data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("图像编码失败")
        return data.tobytes()

    def timeline(self):
        with self.lock:
            # Integer thousandths avoid serializing tens of thousands of float strings.
            steps = np.where(np.isfinite(self.steps), np.rint(self.steps * 1000), -1)
            return dict(count=self.count, width=self.width, height=self.height,
                        steps=steps.astype(int).tolist(), review=np.flatnonzero(self.review).tolist(),
                        edited=np.flatnonzero(self.changed & self.valid).tolist(),
                        missing=np.flatnonzero(~self.valid).tolist(), output=str(self.target),
                        revision=self.revision, canUndo=self.cursor > 0, canRedo=self.cursor < self.last)

    def _edit(self, command):
        first = frame_number(command.get("index"), self.count)
        action = command["action"]
        if action == "delete":
            last = frame_number(command.get("last"), self.count)
            if first > last:
                raise ValueError("选区起点超过终点")
            if not self.valid[first:last+1].any():
                raise ValueError("选区已全部为空")
            return first, last, None
        if action == "apply":
            previous = self._previous(first)
            if self.valid[first] or previous is None or command.get("previous") != previous:
                raise ValueError("没有可应用的初始线")
            line = self.points[previous]
        elif action in ("draw", "move"):
            points = np.asarray(command.get("points"), dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                    or not np.isfinite(points).all()
                    or (points < 0).any() or (points > [self.width - 1, self.height - 1]).any()):
                raise ValueError("中心线坐标无效或超出原图")
            if action == "move":
                if len(points) != N_POINTS:
                    raise ValueError("平移后的采样点数不匹配")
                line = points
            else:
                line = sample_line(points)
            if not np.isfinite(line).all():
                raise ValueError("中心线长度必须大于零")
        elif action == "flip":
            ref = first if self.valid[first] else self._previous(first)
            if ref is None:
                raise ValueError("没有可翻转的中心线")
            line = self.points[ref, ::-1]
        else:
            raise ValueError("未知校正操作")
        return first, first, line.astype("<f4", copy=False).tobytes()

    def change(self, command):
        """Persist an edit or cursor change in one transaction, then update memory."""
        with self.lock:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.journal)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS state "
                           "(signature TEXT, revision INTEGER, cursor INTEGER)")
                db.execute("CREATE TABLE IF NOT EXISTS history "
                           "(id INTEGER PRIMARY KEY, first INTEGER, last INTEGER, line BLOB)")
                if not db.execute("SELECT 1 FROM state").fetchone():
                    db.execute("INSERT INTO state VALUES (?, 0, 0)", (self.signature,))
                self._sync(db)
                if command.get("revision") != self.revision:
                    raise Conflict("校正记录已更新，请刷新后再编辑")
                action = command.get("action")
                if action in ("undo", "redo"):
                    cursor = self.cursor + (-1 if action == "undo" else 1)
                    if not 0 <= cursor <= self.last:
                        raise ValueError("没有可以撤销或重做的操作")
                    first, last = db.execute("SELECT first, last FROM history WHERE id = ?",
                                             (max(cursor, self.cursor),)).fetchone()
                else:
                    first, last, blob = self._edit(command)
                    cursor = self.cursor + 1
                    db.execute("DELETE FROM history WHERE id > ?", (self.cursor,))
                    db.execute("INSERT INTO history VALUES (?, ?, ?, ?)", (cursor, first, last, blob))
                db.execute("UPDATE state SET revision = revision + 1, cursor = ?", (cursor,))
                db.commit()
                if action in ("undo", "redo"):
                    self._sync(db)
                else:
                    self._apply(first, last, blob)
                    self._measure(first, last)
                    self.cursor = self.last = cursor
                    self.revision += 1
            return dict(self.timeline(), first=first, last=last)

    def export(self, revision):
        with self.lock:
            if self.journal.exists():
                with closing(sqlite3.connect(self.journal)) as db:
                    self._sync(db)
            if revision != self.revision or fingerprint(self.source) != self.signature:
                raise Conflict("数据已发生变化，请刷新后重新导出")
            if self.source.resolve() == self.target.resolve():
                raise ValueError("请选择独立的校正输出目录")
            with np.load(self.source) as data:
                result = {key: data[key] for key in data.files if key != "points"}
            result.update(points=self.points, valid=self.valid, manual=self.changed, step_px=self.steps)
            result["source"] = self.sources.astype("U7")
            result["source"][self.changed] = "manual"
            result["source"][~self.valid] = "missing"
            result["review"][~self.valid] = True
            if "extended" in result:
                lines = self.points[self.changed]
                lengths = np.linalg.norm(np.diff(lines, axis=1), axis=2).sum(axis=1)
                chord = np.linalg.norm(lines[:, 0] - lines[:, -1], axis=1)
                extended = chord >= .5 * lengths
                if self.typical:
                    extended &= (lengths >= .8 * self.typical) & (lengths <= 1.2 * self.typical)
                result["extended"][self.changed] = extended
            self.target.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.target.with_suffix(".part.npz")
            np.savez_compressed(temporary, **result)
            temporary.replace(self.target)
            return dict(path=str(self.target), revision=revision)
