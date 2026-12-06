"""Hanoi Kulesi: n disk, A->C. Çıktı: (kaynak, hedef) çubuk hamleleri. Ara yöntem: özyineleme."""
from typing import List, Tuple

def solve(n: int, src: str = 'A', dst: str = 'C', aux: str = 'B') -> List[Tuple[str, str]]:
    if n == 0:
        return []
    return solve(n - 1, src, aux, dst) + [(src, dst)] + solve(n - 1, aux, dst, src)
