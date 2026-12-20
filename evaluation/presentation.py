"""Session-scoped game footage. Never capture the desktop, prompts or credentials."""
from collections import defaultdict
from pathlib import Path
import base64
import json
import shutil
import sys

import cv2

RESERVE = 5 * 1024**3
LIMIT = 5 * 1024**3


def capture(run, method, *args):
    gallery = getattr(run, "gallery", None)
    if gallery is None or gallery.stopped:
        return
    try:
        if shutil.disk_usage(gallery.root).free < RESERVE or gallery.used >= LIMIT:
            gallery.stop("Disk alanı veya oturum kayıt sınırı nedeniyle medya kaydı durdu.")
            return
        getattr(gallery, method)(run.step, *args)
    except Exception as exc:
        gallery.stop(f"Medya kaydı durdu ({type(exc).__name__}).")


class Gallery:
    def __init__(self, folder):
        self.root = folder
        self.media = folder / "screenshots"
        self.media.mkdir()
        self.video = None
        self.used = 0
        self.stopped = False
        self.notes = []
        self.steps = defaultdict(dict)
        print("Sunum klasörü:", folder.resolve(), flush=True)

    def stop(self, note):
        self.stopped = True
        self.notes.append(note)
        print(note, file=sys.stderr, flush=True)

    def save(self, name, data):
        path = self.media / (name + ".jpg")
        self.used += path.write_bytes(data)
        return "screenshots/" + path.name

    def jpeg(self, name, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 89])
        if not ok:
            raise ValueError("JPEG")
        return self.save(name, buf.tobytes())

    def images(self, step, images):
        files = self.steps[step].setdefault("vlm", [])
        for encoded in images:
            files.append(self.save(f"{step}-vlm-{len(files)+1}", base64.b64decode(encoded, validate=True)))

    def text(self, step, text):
        if text:
            lines = self.steps[step].setdefault("ocr", [])
            if text not in lines:
                lines.append(text)

    def observe(self, step, obs, frame):
        row = self.steps[step]
        row.update(before=self.jpeg(f"{step}-before", frame),
                   candidates=obs["candidates"], inventory=obs["inventory"],
                   size=obs["size"], fingerprint=obs["scene"])
        if step == 1 and self.video is None:
            self.video = cv2.VideoWriter(str(self.root / "replay.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 2, (960, 540))
            if not self.video.isOpened():
                self.notes.append("MP4 kodlayıcı açılamadı. Adımlar galeride korunuyor.")
                self.video = None

    def movie(self, frame):
        if self.video is None:
            return
        h, w = frame.shape[:2]
        ratio = min(960/w, 540/h)
        x, y = max(1, round(w*ratio)), max(1, round(h*ratio))
        left, top = (960-x)//2, (540-y)//2
        small = cv2.resize(frame, (x, y), interpolation=cv2.INTER_AREA)
        self.video.write(cv2.copyMakeBorder(small, top, 540-y-top, left, 960-x-left, cv2.BORDER_CONSTANT))

    def action(self, step, frame, action, after):
        row = self.steps[step]
        marked = frame.copy()
        if action["op"] in ("tap", "drag"):
            xy = tuple(action["xy"])
            for color, thickness in [((10, 24, 32), 10), ((0, 220, 255), 5)]:
                cv2.circle(marked, xy, max(14, frame.shape[1]//52), color, thickness, cv2.LINE_AA)
                if "to" in action:
                    cv2.arrowedLine(marked, xy, tuple(action["to"]), color, thickness, cv2.LINE_AA)
            row["target"] = self.jpeg(f"{step}-target", marked)
        self.movie(marked)
        if after is not None:
            row["after"] = self.jpeg(f"{step}-after", after)
            self.movie(after)
        video = self.root / "replay.mp4"
        if video.exists() and self.used + video.stat().st_size >= LIMIT:
            self.stop("Oturum medya sınırına ulaşıldı.")

    def highlights(self, rows):
        """Pick one example per policy/puzzle first, then the largest visible changes."""
        import numpy as np
        seen = set()
        ordered = sorted((r for r in rows if r.get("target") and r.get("after")),
                         key=lambda r: r.get("decision", {}).get("change") or 0, reverse=True)
        picks, rest = [], []
        for row in ordered:
            d = row.get("decision", {})
            key = (d.get("policy"), d.get("puzzle"), bool(row.get("vlm")))
            (rest if key in seen else picks).append(row)
            seen.add(key)
        for row in (picks + rest)[:12]:
            if shutil.disk_usage(self.root).free < RESERVE or self.used >= LIMIT:
                break
            panels = []
            for key in ("before", "target", "after"):
                data = (self.root / row[key]).read_bytes()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                h, w = image.shape[:2]
                panel = cv2.resize(image, (800, round(h*800/w)), interpolation=cv2.INTER_AREA)
                panels.append(cv2.copyMakeBorder(panel, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                                 value=(41, 29, 16)))
            row["strip"] = self.jpeg(str(row["step"]) + "-strip", cv2.hconcat(panels))

    def finish(self, tables, stats):
        if self.video is not None:
            self.video.release()
        for item in tables["Decisions"]:
            self.steps[item["step"]]["decision"] = item
        for item in tables["Gemini"]:
            self.steps[item["step"]].setdefault("api", []).append(item)
        rows = [dict(step=k, **v) for k, v in sorted(self.steps.items())]
        if not self.stopped:
            try:
                self.highlights(rows)
            except (OSError, cv2.error, ValueError) as exc:
                self.notes.append(f"Seçki eksik ({type(exc).__name__}).")
        files = [f.name for f in self.root.iterdir()
                 if f.suffix in {".xlsx", ".csv", ".svg", ".png", ".mp4"} and f.stat().st_size]
        if (self.root / "dashboard.html").is_file():
            files.append("dashboard.html")
        data = json.dumps(dict(rows=rows, stats=stats, notes=self.notes, files=sorted(files)),
                          ensure_ascii=False, default=str)
        (self.root / "presentation.json").write_text(data, encoding="utf8")
        template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8-sig")
        report = self.root / "presentation.html"
        report.write_text(template.replace("/*SESSION*/", data.replace("<", r"\u003c")), encoding="utf8")
        print("Sunum:", report.resolve(), flush=True)
        (self.root.parent / "presentation.html").write_text(
            f'<meta charset="utf-8"><meta http-equiv="refresh" content="0;url={self.root.name}/presentation.html">',
            encoding="utf8")

