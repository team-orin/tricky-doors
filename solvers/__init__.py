"""
Mini-oyun çözücü kütüphanesi. Her çözücü 'saf' bir problem alır (ekrandan parse edilmiş)
ve bir aksiyon listesi döndürür. Ekran -> problem dönüşümü perception/minigame_parsers.py'de.
"""
from . import sliding, pipes, lights_out, maze, hanoi, combo_lock

REGISTRY = {
    'sliding':   sliding.solve,     # kaydırmalı resim/sayı bulmacası
    'pipes':     pipes.solve,       # boru döndürme
    'lights':    lights_out.solve,  # düğme/ışık tersleme
    'maze':      maze.solve,        # labirent / buz kaydırma
    'hanoi':     hanoi.solve,       # disk/halka kulesi
    'combo':     combo_lock.solve,  # şifre/kilit CSP
}
