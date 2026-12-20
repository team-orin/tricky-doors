"""Wait without sending input. A resumed window always needs a fresh observation."""
import time


class Reobserve(Exception):
    pass


class PauseCancelled(Exception):
    pass


class FocusGuard:
    def __init__(self, game, ui, rect, recorder):
        self.game, self.ui, self.rect, self.recorder = game, ui, rect, recorder
        self.paused = 0.0
        self.reason = ""
        self.play_start = None
        self.offset = 0

    def problem(self):
        if not self.game.is_alive():
            raise RuntimeError("Game window closed")
        if self.ui.IsIconic(self.game.hwnd):
            return "Oyun küçültüldü"
        if self.ui.GetForegroundWindow() != self.game.hwnd:
            return "Oyun ön planda değil"
        if self.game._client_rect() != self.rect:
            return "Pencere konumu veya boyutu değişti"
        return ""

    def cloud_ready(self):
        # Do not let a transient focus loss disappear between model retries.
        self.reason = self.reason or self.problem()
        return not self.reason

    def __call__(self):
        if self.cloud_ready():
            return
        print("[DURAKLATILDI]", self.reason, flush=True)
        start = time.perf_counter()
        stable = None
        run = self.recorder
        try:
            while True:
                if run and run.cancelled():
                    run.meta["interrupted"] = True
                    raise PauseCancelled
                if not self.game.is_alive():
                    raise RuntimeError("Game window closed")
                if (not self.ui.IsIconic(self.game.hwnd)
                        and self.ui.GetForegroundWindow() == self.game.hwnd):
                    rect = self.game._client_rect()
                    if rect == stable and min(rect[2:]) >= 50:
                        self.rect = rect
                        # WindowsGame scales captures and inputs to its original logical size.
                        self.game._last_cursor = None
                        break
                    stable = rect
                else:
                    stable = None
                time.sleep(.25)
        finally:
            duration = time.perf_counter() - start
            self.paused += duration
            if run:
                run.start += duration
                run.meta["paused_s"] = round(self.paused, 3)
                run.add("Pauses", reason=self.reason, duration_s=round(duration, 3))
        self.reason = ""
        print("[DEVAM] Oyun ön planda. Görüntü ve karar yenileniyor.", flush=True)
        raise Reobserve

