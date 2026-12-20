"""Conservative, local detection of an episode result screen."""
import re
import sys
import time

import cv2

from perception.ocr import clean_ocr_text, _WORKER

_EPISODE = r"(?:episode|chapter|level)(?: (?:1|i|one))?"
_DONE = re.compile(
    rf"\b{_EPISODE} (?:is |has been )?(?:successfully )?(?:complete|completed|finished)\b"
    rf"|\b(?:completed|finished) (?:the |this )?{_EPISODE}\b"
    r"|\b(?:bolum|seviye)(?: 1)? (?:basariyla )?(?:tamamlandi|bitti)\b"
    r"|\b(?:bolumu|bolumunu|seviyeyi) (?:basariyla )?(?:tamamladiniz|tamamladin|bitirdiniz|bitirdin)\b"
    r"|\b(?:you (?:have )?escaped (?:from )?the (?:locked )?apartment|daireden (?:kactiniz|ciktiniz))\b"
)


def matches(text):
    words = re.sub("[^a-z0-9]+", " ", clean_ocr_text(text).lower()).strip()
    return bool(_DONE.search(words))


def detected(frame):
    h, w = frame.shape[:2]
    if w > 1440:
        frame = cv2.resize(frame, (1440, round(h*1440/w)), interpolation=cv2.INTER_AREA)
    # Keep full-frame OCR separate from the model's clue text.
    return matches(_WORKER.recognize_bgr(frame, upscale=1))


def confirm(frame, read):
    if not detected(frame):
        return None
    time.sleep(.35)
    second = read()
    return second if detected(second) else None


def record(run, frame, seconds):
    run.meta.update(episode_completed=True, completion_s=seconds)
    print(f"Bölüm tamamlandı. Bu oturumda geçen süre: {seconds:.2f} sn.", flush=True)
    if run.folder:
        try:
            ok, buf = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError("PNG")
            path = run.folder / "final.png"
            path.write_bytes(buf.tobytes())
            run.meta["final_screen"] = path.name
            print("Final ekranı:", path.resolve(), flush=True)
        except (OSError, ValueError, cv2.error) as exc:
            print("Final ekranı kaydedilemedi:", exc, file=sys.stderr)
    run.add("Episodes", episode=run.meta.get("episode", 1), percent=100,
            completion_s=seconds, detection="local_ocr", final_screen=run.meta.get("final_screen"))

