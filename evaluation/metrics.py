"""One isolated recorder per command. No screenshot, prompt or API key is stored here."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import statistics
import sys
import time
import uuid

_active = ContextVar("performance", default=None)


def current():
    return _active.get()


def emit(table, **fields):
    run = current()
    if run is not None:
        run.add(table, **fields)


def ms(start):
    return round((time.perf_counter() - start) * 1000, 4)


def call_policy(name, policy, obs, frame):
    start = time.perf_counter()
    result = "error"
    try:
        action = policy(obs, frame)
        result = action.get("op", "invalid") if isinstance(action, dict) else "abstain"
        return action
    finally:
        if result in ("tap", "drag", "stop") and name.split(":")[0] in ("models.lights","models.lockpick"):
            puzzle(name.split(":")[0].split(".")[-1])
        emit("Policies", policy=name, result=result, latency_ms=ms(start))


class Device:
    """Observe calls that actually returned from the device, including mock devices."""
    def __init__(self, target):
        self.target = target

    def __getattr__(self, name):
        return getattr(self.target, name)

    def screenshot(self):
        start = time.perf_counter()
        image = self.target.screenshot()
        run = current()
        if run is not None:
            run.captures.append(ms(start))
            run.size = (image.shape[1], image.shape[0])
        return image

    def _send(self, op, x, y, *args, **kwargs):
        start = time.perf_counter()
        result = getattr(self.target, op)(x, y, *args, **kwargs)
        run = current()
        if run is not None:
            w, h = run.size
            run.add("Inputs", op=op, x=int(x), y=int(y), width=w, height=h,
                    to_x=int(args[0]) if len(args) >= 2 else None,
                    to_y=int(args[1]) if len(args) >= 2 else None, input_ms=ms(start))
        return result

    def tap(self, x, y, *args, **kwargs):
        return self._send("tap", x, y, *args, **kwargs)

    def drag(self, x, y, *args, **kwargs):
        return self._send("drag", x, y, *args, **kwargs)


def instrument(device):
    return Device(device) if current() is not None else device


class Session:
    def __init__(self, folder, command, **meta):
        import psutil
        self.folder = Path(folder) if folder is not None else None
        self.meta = dict(command=command, started_utc=datetime.now(timezone.utc).isoformat(), **meta)
        self.start = time.perf_counter()
        self.cpu = time.process_time()
        self.process = psutil.Process()
        self.step = 0
        self.context = {}
        self.size = (None, None)
        self.tables = defaultdict(list)
        self.captures = []
        self.stream = None
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=False)
        self.stream = (self.folder / "events.jsonl").open("w", encoding="utf8", buffering=1)
        print("Metrics:", self.folder.resolve(), file=sys.stderr, flush=True)
        if command == "live" and meta.get("presentation"):
            from evaluation.presentation import Gallery
            self.gallery = Gallery(self.folder)
            self.meta["vlm_enabled"] = os.getenv("TRICKY_VLM", "1") not in ("0", "false", "off")

    def add(self, table, **fields):
        row = dict(step=self.step, elapsed_s=round(time.perf_counter()-self.start, 5), **fields)
        self.tables[table].append(row)
        if self.stream:
            try:
                self.stream.write(json.dumps([table, row], ensure_ascii=False, default=str)+"\n")
            except OSError as error:
                print("Metrics journal:", error, file=sys.stderr)
                self.stream.close()
                self.stream = None

    def cancelled(self):
        signal = os.environ.get("TRICKY_STOP_FILE")
        return bool(signal and Path(signal).exists())

    def sample(self):
        self.add("Resources", rss_mib=round(self.process.memory_info().rss/1048576, 2),
                 cpu_s=round(time.process_time()-self.cpu, 5), captures=len(self.captures))

    def finish(self, status):
        from evaluation.metric_export import export
        self.sample()
        if self.stream:
            self.stream.close()
        elapsed = time.perf_counter()-self.start
        ops = Counter(x["op"] for x in self.tables["Inputs"])
        decisions = self.tables["Decisions"]
        latencies = [x["decision_ms"] for x in decisions]
        changes = [x["change"] for x in decisions if x["executed"] in ("tap","drag")
                   and x["change"] is not None]
        stats = dict(self.meta, status=status, elapsed_s=round(elapsed, 5),
                     taps=ops["tap"], drags=ops["drag"], inputs=ops.total(),
                     inputs_per_min=round(60*ops.total()/elapsed, 3) if elapsed else None,
                     decisions=len(decisions), waits=sum(x["executed"]=="wait" for x in decisions),
                     skipped=sum(x["skipped"] for x in decisions),
                     observations=self.step, captures=len(self.captures),
                     observed_changes=len(changes),
                     changed_over_2pct=sum(c > .02 for c in changes) if changes else None,
                     mean_cpu_pct=round(100*(time.process_time()-self.cpu)/elapsed, 2) if elapsed else None,
                     sampled_peak_mib=max(x["rss_mib"] for x in self.tables["Resources"]),
                     gemini_requests=len(self.tables["Gemini"]))
        for key, values in [("decision",latencies), ("capture",self.captures)]:
            if values:
                stats[key+"_mean_ms"] = round(statistics.mean(values), 4)
                stats[key+"_median_ms"] = statistics.median(values)
                stats[key+"_p95_ms"] = sorted(values)[(95*len(values)-1)//100]
        self.tables["Actions"] = [dict(operation=k, count=ops[k]) for k in ("tap","drag")]
        groups = defaultdict(list)
        for row in self.tables["Policies"]:
            groups[row["policy"]].append(row)
        for name, rows in groups.items():
            self.tables["Models"].append(dict(policy=name, calls=len(rows),
                proposals=sum(x["result"] in ("tap","drag","wait","stop") for x in rows),
                mean_ms=round(statistics.mean(x["latency_ms"] for x in rows),4)))
        self.tables["Summary"] = [dict(metric=k, value=v) for k,v in stats.items()]
        export(self.folder, self.tables)
        if self.meta.get("version"):
            try:
                from evaluation.dashboard import rebuild
                rebuild(self.folder.parent, focus=self.folder.name,
                        launch=self.meta["command"] == "live" and not self.meta.get("mock")
                        and os.getenv("TRICKY_DASHBOARD_OPEN", "1") == "1")
            except Exception as exc:
                print("Dashboard export failed, retry with main.py dashboard:", exc, file=sys.stderr)

        if hasattr(self, "gallery"):
            try:
                self.gallery.finish(self.tables, stats)
            except Exception as exc:
                print("Sunum raporu oluşturulamadı:", exc, file=sys.stderr)


@contextmanager
def measure(command, root=None, *, persist=True, **meta):
    root = Path(root or os.environ.get("TRICKY_METRICS_DIR", "data/metrics"))
    name = datetime.now().strftime("%Y%m%d-%H%M%S-") + command + "-" + uuid.uuid4().hex[:8]
    run = Session(root/name if persist else None, command, **meta)
    token = _active.set(run)
    status = "finished"
    try:
        yield run
    except BaseException as error:
        status = type(error).__name__
        raise
    finally:
        _active.reset(token)
        try:
            if persist:
                if status == "finished" and run.meta.get("interrupted"):
                    status = "interrupted"
                if status == "finished" and run.meta.get("episode_completed"):
                    status = "completed"
                run.finish(status)
        except Exception as error:
            if status in ("finished", "completed"):
                raise
            print("Metrics export failed:", error, file=sys.stderr)


def execute(args, version):
    meta = {k: getattr(args, k) for k in ("episode","steps","split","mock","apply","type","backend","start_percent")
            if hasattr(args,k)}
    if getattr(args, "presentation", False):
        meta["presentation"] = True
    with measure(args.cmd, version=version, **meta) as run:
        start = time.perf_counter()
        try:
            return args.f(args)
        finally:
            run.add("Timing", command=args.cmd, duration_ms=max(0, ms(start) - 1000*run.meta.get("paused_s", 0)))

def puzzle(name):
    run = current()
    if run and name:
        run.context["puzzle"] = str(name)
        emit("Detection", puzzle=str(name), detection_ms=ms(run.detect_start)
             if hasattr(run, "detect_start") else None)


def evidence(folder, step, before, after, action):
    """Save game-client frames only. Never capture the desktop or prompt."""
    if not folder or os.getenv("TRICKY_EVIDENCE", "1") == "0" or action["op"] not in ("tap", "drag"):
        return
    import cv2
    try:
        dest = folder / "screenshots"
        dest.mkdir(exist_ok=True)
        h, w = before.shape[:2]
        scale = min(1, 960/w)
        def save(label, image):
            thumb = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
            ok, data = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                (dest / f"{step}-{label}.jpg").write_bytes(data.tobytes())
        save("before", before)
        marked = before.copy()
        for color, thick in [((0,0,0), 9), ((0,210,255), 5)]:
            cv2.circle(marked, tuple(action["xy"]), max(16,w//50), color, thick)
            if "to" in action:
                cv2.arrowedLine(marked, tuple(action["xy"]), tuple(action["to"]), color, thick)
        save("target", marked)
        if after is not None:
            save("after", after)
    except (OSError, cv2.error) as exc:
        emit("Errors", category="screenshot", error=type(exc).__name__)
