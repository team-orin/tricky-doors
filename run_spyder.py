"""Spyder'da bu dosyayı açıp F5'e basın. Ek komut satırı parametresi gerekmez."""
import os
from pathlib import Path
import subprocess
import tempfile

# Ayarları değiştirip kaydedin ve F5'e basın.
EPISODE = 1             # Oyunda açık olan bölüm. Bu değer bölüm seçmez.
POLICY = None           # Varsayılan sıra veya ör. "models.apartment:decide"
APPLY = True            # True gerçek oyunda fareyi kontrol eder.
STEPS = 10000              # En fazla kaç karar alınacak?
MOCK = False            # True ile Steam olmadan örnek odayı çalıştırın.
PRESENTATION_MODE = True  # Bölüm 1 için sunum galerisi ve adım videosu.
SAVE_FRAMES = False     # Görüntüleri data/live altında sakla.
USE_VLM = True        # True ile yapılandırılmış dış model kullanılabilir.

OPEN_DASHBOARD = True   # Gerçek oturum bitince tarayıcıda aç.
SAVE_EVIDENCE = True    # Küçük önce/hedef/sonra görüntüleri.
START_PERCENT = None    # Seçim ekranında doğruladıysanız 0-100 arası girin.


def main():
    root = Path(__file__).resolve().parent
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        raise FileNotFoundError(f"{python} bulunamadı. README'deki Kurulum adımlarını uygulayın.")

    cmd = [str(python), "-u", "main.py", "live", "--steps", str(STEPS)]
    if PRESENTATION_MODE and EPISODE == 1:
        cmd.append("--presentation")
    if MOCK:
        cmd.append("--mock")
    else:
        cmd.extend(["--episode", str(EPISODE)])
        if START_PERCENT is not None:
            cmd.extend(["--start-percent", str(START_PERCENT)])
    policy = POLICY or ("experiments.demo:decide" if MOCK else None)
    if policy:
        cmd.extend(["--policy", policy])
    if APPLY:
        cmd.append("--apply")
    if SAVE_FRAMES:
        cmd.append("--frames")

    # Spyder'ın Anaconda paketlerini alt sürecin modül yoluna taşımayın.
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", TRICKY_VLM=str(int(USE_VLM)))
    env.update(TRICKY_DASHBOARD_OPEN=str(int(OPEN_DASHBOARD)),
               TRICKY_EVIDENCE=str(int(SAVE_EVIDENCE)))
    print("Python:", python)
    print("Ortam:", "Simülasyon" if MOCK else f"Tricky Doors / bölüm {EPISODE}")
    print("Mod:", "Uygulama" if APPLY else "Önizleme")
    if APPLY:
        print(f"En fazla {STEPS} karar. Durdurmak için Spyder konsolunda Ctrl+C kullanın.", flush=True)
    else:
        print("Önizlemede tıklama yapılmaz. Oynatmak için APPLY = True yapın.", flush=True)
    # IPython konsolu alt sürecin standart çıktısını doğrudan göstermeyebilir.
    with tempfile.TemporaryDirectory() as temp:
        stop = Path(temp) / "stop"
        env["TRICKY_STOP_FILE"] = str(stop)
        status = launch(cmd, root, env, stop)
    if not status:
        print("Oturum tamamlandı.", flush=True)
    else:
        print(f"Çalıştırma hata kodu {status} ile sona erdi.")
        if not MOCK:
            print("Oyunu açıp bölüme girin veya oyun olmadan denemek için MOCK = True yapın.")


def launch(cmd, root, env, stop):
    with subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                          creationflags=subprocess.CREATE_NO_WINDOW) as child:
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
            return child.wait()
        except KeyboardInterrupt:
            stop.touch()
            print("Durduruluyor. Ölçümler kaydediliyor...", flush=True)
            try:
                output, _ = child.communicate(timeout=60)
                print(output, flush=True)
                return child.returncode
            except subprocess.TimeoutExpired:
                print("Zaman aşımı. Kısmi ölçümler events.jsonl dosyasında.")
                return 1
        finally:
            if child.poll() is None:
                child.terminate()


if __name__ == "__main__":
    main()
