"""Zero-API, zero-disk local OCR using Windows built-in WinRT OcrEngine.

BLG521E Mapping (Perception / Computer Vision):
  - Extracts ground-truth inventory tooltip item names (e.g. 'Screwdriver', 'Hammer',
    'Flashlight') and top narration clues (e.g. 'The room is dark.', 'This item is
    unlikely to be of any use in this situation.') in ~15-30 ms with ZERO cloud API
    calls, ZERO disk writes, and ZERO external Python dependencies.
  - Gracefully returns empty strings on non-Windows platforms or if WinRT OCR is
    unavailable, allowing callers to fall back to VLM perception seamlessly.
"""
from __future__ import annotations

import atexit
import base64
import re
import subprocess
import sys
import threading
from typing import Optional
import cv2
import numpy as np

_PS_WORKER_SCRIPT = r'''
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $t) {
    $m = $asTaskGeneric.MakeGenericMethod($t)
    $task = $m.Invoke($null, @($op))
    $task.Wait() | Out-Null
    return $task.Result
}
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $eng) {
    $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($langs.Count -gt 0) {
        $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0])
    }
}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
if ($null -eq $eng) {
    [Console]::Out.WriteLine("UNAVAILABLE")
    [Console]::Out.Flush()
    exit 0
}
[Console]::Out.WriteLine("READY")
[Console]::Out.Flush()
while ($true) {
    $b64 = [Console]::In.ReadLine()
    if ($null -eq $b64 -or $b64 -eq "EXIT") { break }
    try {
        $bytes = [Convert]::FromBase64String($b64)
        $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
        $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
        $writer.WriteBytes($bytes)
        $storeOp = $writer.StoreAsync()
        $mStore = $asTaskGeneric.MakeGenericMethod([uint32])
        $mStore.Invoke($null, @($storeOp)).Wait() | Out-Null
        $writer.DetachStream() | Out-Null
        $stream.Seek(0)
        $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $stream.Dispose()
        $txt = ($res.Text -replace "[\r\n]+", " ").Trim()
        [Console]::Out.WriteLine("OK:" + $txt)
    } catch {
        [Console]::Out.WriteLine("ERR:" + $_.Exception.Message)
    }
    [Console]::Out.Flush()
}
'''

_DIACRITIC_TABLE = str.maketrans({
    "ç": "c", "Ç": "C",
    "ğ": "g", "Ğ": "G",
    "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O",
    "ş": "s", "Ş": "S",
    "ü": "u", "Ü": "U",
    "’": "'", "‘": "'", "“": '"', "”": '"',
})


def clean_ocr_text(raw: str) -> str:
    """Normalize recognizer diacritics and whitespace into clean ASCII English game text."""
    s = str(raw or "").translate(_DIACRITIC_TABLE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class _WinRTOcrWorker:
    """Persistent in-memory PowerShell WinRT OCR bridge (~15-30 ms/call, zero temp files)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._disabled = (sys.platform != "win32")

    def _ensure_started(self) -> bool:
        if self._disabled:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", _PS_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            ready = self._proc.stdout.readline().strip() if self._proc.stdout else ""
            if ready != "READY":
                self.close()
                self._disabled = True
                return False
            return True
        except Exception:
            self.close()
            self._disabled = True
            return False

    def recognize_bgr(self, crop: np.ndarray, upscale: int = 2) -> str:
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return ""
        if crop.shape[0] < 10 or crop.shape[1] < 20:
            return ""
        with self._lock:
            if not self._ensure_started():
                return ""
            try:
                img = crop
                if upscale > 1 and max(img.shape[:2]) < 1600:
                    img = cv2.resize(
                        img,
                        (img.shape[1] * upscale, img.shape[0] * upscale),
                        interpolation=cv2.INTER_CUBIC,
                    )
                ok, buf = cv2.imencode(".png", img)
                if not ok:
                    return ""
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(b64 + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline().strip()
                if line.startswith("OK:"):
                    return clean_ocr_text(line[3:])
                return ""
            except Exception:
                self.close()
                return ""

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("EXIT\n")
                proc.stdin.flush()
                proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


_WORKER = _WinRTOcrWorker()
atexit.register(_WORKER.close)


def read_text(bgr_crop: np.ndarray, upscale: int = 2) -> str:
    """Run fast offline WinRT OCR on an arbitrary BGR image crop (returns '' if unavailable)."""
    result = _WORKER.recognize_bgr(bgr_crop, upscale=upscale)
    if result:
        from evaluation import metrics
        if getattr(metrics.current(), "gallery", None):
            from evaluation.presentation import capture
            capture(metrics.current(), "text", result)
    return result


def _find_tooltip_box(strip: np.ndarray) -> Optional[np.ndarray]:
    """Locate Tricky Doors' dark cool-slate item-tooltip rectangle above the inventory bar.

    Uses a 1D horizontal column profile with morphological gap-bridging so multi-word
    tooltips ('Ritual knife', 'Simple key', 'Hammer', 'Screwdriver') are extracted cleanly
    without clipping edge letters and with zero false positives on normal room frames.
    """
    if strip is None or strip.size == 0 or strip.ndim != 3:
        return None
    sh, sw = strip.shape[:2]
    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)
    # Cool slate tooltip background (~BGR 53, 45, 38) with crisp bright white lettering.
    slate = (
        (b >= 30) & (b <= 86)
        & (g >= 24) & (g <= 76)
        & (r >= 18) & (r <= 66)
        & ((b - r) >= 4) & ((b - r) <= 28)
    )
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    white = (min_c >= 165) & ((max_c - min_c) <= 45)
    col_ok = ((slate | white).mean(axis=0) >= 0.38) & (slate.mean(axis=0) >= 0.22)
    arr = col_ok.astype(np.uint8).reshape(1, -1)
    arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8)).ravel().astype(bool)

    best_crop = None
    best_white = 0
    i = 0
    while i < sw:
        if arr[i]:
            j = i
            while j < sw and arr[j]:
                j += 1
            rw = j - i
            if 55 <= rw <= int(0.68 * sw):
                wcnt = int(white[:, i:j].sum())
                scnt = int(slate[:, i:j].sum())
                if wcnt >= 20 and scnt >= rw * int(0.24 * sh):
                    if wcnt > best_white:
                        best_white = wcnt
                        best_crop = strip[:, max(0, i - 24):min(sw, j + 24)]
            i = j
        else:
            i += 1
    return best_crop


def read_tooltip(bgr: np.ndarray) -> str:
    """Read the inventory item tooltip above the bottom bar in ~15-30 ms with zero API calls."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return ""
    h, w = bgr.shape[:2]
    if h < 200 or w < 300:
        return ""
    # Strictly ABOVE the inventory bar (y < 0.868h) so slot counters ('1/6') are never captured.
    strip = bgr[int(0.775 * h):int(0.868 * h), int(0.14 * w):int(0.86 * w)]
    box = _find_tooltip_box(strip)
    if box is None:
        return ""
    txt = read_text(box, upscale=2)
    # Strip stray leading 1-char apostrophe OCR noise (e.g. "t' Oil" -> "Oil") and edge symbols.
    txt = re.sub(r"^[A-Za-z]['`]\s+", "", txt).strip()
    txt = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9\+\(\)]+$", "", txt).strip()
    if len(re.findall(r"[A-Za-z]", txt)) < 2 or len(txt) > 36:
        return ""
    return txt


def read_top_narration(bgr: np.ndarray) -> str:
    """Read Tricky Doors' top-center white narration banner in ~15-30 ms with zero API calls."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return ""
    h, w = bgr.shape[:2]
    if h < 200 or w < 300:
        return ""
    strip = bgr[0:int(0.088 * h), int(0.10 * w):int(0.90 * w)]
    if strip.size == 0:
        return ""
    b, g, r = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    white_mask = (min_c >= 185) & ((max_c - min_c) <= 40)
    frac = float(white_mask.mean())
    # Fast pixel pre-gate: narration banner has 0.12%..15% crisp white text over dark gradient.
    if not (0.0012 <= frac <= 0.18):
        return ""
    # Also ensure top background is reasonably dark (not a bright outdoor sky false positive!).
    dark_bg = float((max_c < 90).mean())
    if dark_bg < 0.45:
        return ""
    txt = read_text(strip, upscale=2)
    txt = re.sub(r"^[^A-Za-z0-9\"']+|[^A-Za-z0-9\.!\?\"']+$", "", txt).strip()
    if len(re.findall(r"[A-Za-z]", txt)) < 4 or len(txt) > 140:
        return ""
    return txt
