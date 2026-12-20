import importlib
import json
import time
import uuid
from copy import deepcopy
from pathlib import Path

import cv2
from .env import TrickyDoorsEnv
from .focus import FocusGuard, PauseCancelled, Reobserve
from .schema import validate
from models import POLICIES
from evaluation import metrics


def run(game, guard, policies, steps, episode, split, log, delay=.7,
        *, preview=False, simulated=False, frames=None, popups=(), burst=1):
    recorder = metrics.current()
    env = TrickyDoorsEnv(metrics.instrument(game), guard, episode, split, delay, popups, burst)

    def emit(**event):
        print(json.dumps(event, allow_nan=False), file=log, flush=True)

    try:
        current = env.reset()
        live_guard = isinstance(guard, FocusGuard)
        play_start = time.perf_counter()
        if live_guard:
            if guard.play_start is None:
                guard.play_start = play_start - guard.paused
            play_start = guard.play_start + guard.paused
        watch_end = episode == 1 and not simulated and not preview and recorder is not None
        if watch_end:
            from perception.completion import confirm, record

        def finished(image):
            seconds = round(time.perf_counter() - play_start, 3)
            final = confirm(image, env.read)
            if final is None:
                return False
            record(recorder, final, seconds)
            emit(episode_completed=True, completion_s=seconds)
            return True

        for i in range(guard.offset if live_guard else 0, steps + 1):
            if live_guard:
                guard.offset = i
                guard()
            obs, frame = current
            if recorder:
                recorder.step = i+1
                recorder.sample()
                if recorder.cancelled():
                    recorder.meta["interrupted"] = True
                    break
            # Check the last observation even when the step budget has just expired.
            if watch_end and finished(frame):
                emit(observation=obs)
                break
            if getattr(recorder, "gallery", None):
                from evaluation.presentation import capture
                capture(recorder, "observe", obs, frame)
            if i == 0:
                print("BGR:", frame.shape, "size:", obs["size"])
            obs['simulated'] = simulated
            if frames is not None:
                relative = Path("frames") / (obs["id"] + ".png")
                dest = frames / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                ok, png = cv2.imencode(".png", frame)
                if not ok:
                    raise RuntimeError("Frame encoding failed")
                dest.write_bytes(png.tobytes())
                obs["frame"] = relative.as_posix()
            emit(observation=obs)
            if i == steps:
                break
            started = time.perf_counter()
            if recorder:
                recorder.context = {}
                recorder.detect_start = started
            for name, policy in policies:
                if live_guard:
                    guard()
                action = deepcopy(metrics.call_policy(name, policy, deepcopy(obs), frame.copy()))
                if action is not None:
                    break
            else:
                name, action = "abstain", {"id": obs["id"], "op": "stop"}
            try:
                validate(action, obs["id"], obs["size"])
            except ValueError as exc:
                metrics.emit("Errors", category="coordinate" if "pixels" in str(exc) or "hint" in str(exc)
                             else "schema", policy=name, error=str(exc))
                raise
            if live_guard:
                guard()
            decision_ms = metrics.ms(started)
            proposed, selected = action, name
            if recorder and recorder.cancelled():
                recorder.meta["interrupted"] = True
                break
            print(name, action)
            if preview:
                emit(proposal=action, policy=name)
                if action["op"] != "stop":
                    action = {"id": obs["id"], "op": "wait"}
                name = "preview"
            # A final overlay can appear during a slow model call.
            if watch_end and action["op"] in ("tap", "drag", "stop") and finished(env.read()):
                break
            emit(decision=action, policy=name)
            if live_guard:
                guard.offset = i + 1
            current = env.step(action, name)
            if recorder:
                previous = current[0]["previous"] if current else {}
                executed = previous["action"]["op"] if current else "stop"
                x,y = proposed.get("xy", (None,None))
                if selected == "models.apartment:decide" and executed == "tap" and current:
                    from models.apartment import verify_chip
                    verify_chip(recorder, current[1])
                recorder.add("Decisions", policy=selected, proposed=proposed["op"],
                             observation_id=obs["id"], **recorder.context,
                             x=x, y=y, executed=executed, preview=preview,
                             skipped=not preview and executed != proposed["op"],
                             change=previous.get("change"), decision_ms=decision_ms,
                             cycle_ms=metrics.ms(started), candidates=len(obs["candidates"]),
                             inventory=len(obs["inventory"]))
                if getattr(recorder, "gallery", None):
                    actual = previous["action"] if current else action
                    capture(recorder, "action", frame, actual, current[1] if current else None)
                else:
                    metrics.evidence(recorder.folder, i+1, frame, current[1] if current else None, proposed)
            if current is None:
                break
    except RuntimeError as exc:
        metrics.emit("Errors", category="live", error=str(exc) if str(exc) in (
            "Scene changed during inference", "No two consistent captures",
            "Game lost focus or window geometry changed") else type(exc).__name__)
        emit(error=str(exc))
        raise


def add_command(commands):
    p = commands.add_parser("live", help="Preview team models on Steam or --mock")
    p.add_argument("--apply", action="store_true", help="Execute proposals (default: preview)")
    p.add_argument("--mock", action="store_true", help="Use simulated room without Steam")
    p.add_argument("--presentation", action="store_true", help="Save game-only presentation material")
    p.add_argument("--frames", action="store_true", help="Save PNG frames beside JSONL")
    p.add_argument("--policy", action="append", help="Ordered module:function override")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--start-percent", type=float, help="Verified initial progress, 0-100")
    p.add_argument("--episode", type=int, choices=range(1,26))
    p.add_argument("--split", choices=["probe","train","eval"], default="probe")
    p.add_argument("--out", type=Path, default=Path("data/live"))
    p.add_argument("--burst", type=int, choices=range(1,25), default=1, help="Frames sampled per observation (1-24)")
    p.set_defaults(f=execute)


def execute(a):
    if a.steps < 1 or (a.split != "probe" and
                        (a.episode is None or a.mock or not a.apply)):
        raise SystemExit("Positive steps required. train/eval require Steam --apply --episode")
    if getattr(a, "start_percent", None) is not None and not 0 <= a.start_percent <= 100:
        raise SystemExit("Invalid starting percentage")
    policies = []
    for spec in a.policy or POLICIES:
        module, func = spec.split(":")
        # Preserve older command lines that used models.* experimental policies.
        if module in ('models.demo', 'models.local_hybrid', 'models.coverage_search', 'models.trajectory', 'models.case_memory', 'models.external'):
            module = module.replace("models.", "experiments.", 1)
        policies.append((spec, getattr(importlib.import_module(module), func)))
    popups = []
    for path in Path("data/templates/popups").glob("*.png"):
        template = cv2.imread(str(path))
        if template is None:
            raise ValueError(f"Invalid popup template: {path}")
        popups.append((path.name, template))

    def session(game, guard):
        a.out.mkdir(parents=True, exist_ok=True)
        if a.split != "probe":
            tag = a.out / f"episode-{a.episode}.split"
            try:
                with tag.open("x") as f:
                    f.write(a.split)
            except FileExistsError:
                if tag.read_text() != a.split:
                    raise ValueError("Episode already assigned to another split")
        path = a.out / (uuid.uuid4().hex + ".jsonl")
        if metrics.current():
            metrics.current().meta["log"] = path.name
        print(path, "APPLY" if a.apply else "PREVIEW")
        with path.open("x", encoding="utf-8") as log:
            while True:
                try:
                    return run(game, guard, policies, a.steps, a.episode, a.split, log,
                               delay=0 if a.mock else .7, preview=not a.apply, simulated=a.mock,
                               frames=a.out if a.frames else None, popups=popups, burst=a.burst)
                except Reobserve:
                    # Discard stale coordinates, pending macros and the old capture.
                    # A new observation ID reloads the saved graph, not a new metrics session.
                    log.write(json.dumps({"resumed": True, "paused_s": guard.paused}) + "\n")
                    log.flush()
                except PauseCancelled:
                    return

    if a.mock:
        from tests.fake_game import FakeGame
        a.out = a.out / "mock"
        return session(FakeGame(), lambda: None)

    import subprocess
    from interface.windows_game import AgentInterrupted, WindowsGame, user32

    game = WindowsGame(launch=False)
    try:
        hwnd = int(subprocess.check_output(["powershell.exe", "-NoProfile", "-Command",
                                            "(Get-Process TrickyDoors).MainWindowHandle"]))
        if not hwnd:
            raise RuntimeError("Open Tricky Doors first")
        game.hwnd = hwnd
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)
        game.focus()
        time.sleep(.4)
        rect = game._client_rect()
        # Match the capture and input dimensions to the client area.
        game.W, game.H = rect[2:]

        guard = FocusGuard(game, user32, rect, metrics.current())
        game.input_guard = guard
        if metrics.current():
            metrics.current().focus_guard = guard
        session(game, guard)
    except AgentInterrupted as reason:
        recorder = metrics.current()
        if recorder is not None:
            recorder.meta["interrupted"] = True
            recorder.meta["interrupt_reason"] = str(reason)
        print(reason)
    finally:
        game.sct.close()
