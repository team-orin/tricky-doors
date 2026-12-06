"""
Lights Out / düğme bulmacası çözücü.
Her düğmeye basmak kendisini ve belirli komşuları (varsayılan: + şekli) tersler.
Hedef: tüm hücreleri 'kapalı' (0) veya verilen hedef desene getirmek.

Yöntem: GF(2) üzerinde doğrusal denklem sistemi -> Gauss eliminasyonu.
Genel: 'toggle' fonksiyonu ile keyfi etki deseni (ör. satır+sütun tersleme,
dairesel kadran bulmacaları) tanımlanabilir. Çıktı: basılacak hücreler.
"""
from __future__ import annotations
from typing import List, Tuple, Optional, Callable, Iterable

Pos = Tuple[int, int]


def plus_pattern(R: int, C: int) -> Callable[[int, int], Iterable[Pos]]:
    def f(r, c):
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                yield nr, nc
    return f


def row_col_pattern(R: int, C: int) -> Callable[[int, int], Iterable[Pos]]:
    """Bir hücreye basınca tüm satırı ve sütunu tersleyen varyant."""
    def f(r, c):
        seen = set()
        for cc in range(C): seen.add((r, cc))
        for rr in range(R): seen.add((rr, c))
        return seen
    return f


def solve(state: List[List[int]], target: Optional[List[List[int]]] = None,
          toggle: Optional[Callable[[int, int], Iterable[Pos]]] = None,
          k_states: int = 2) -> Optional[List[Pos]]:
    """
    state  : mevcut durum (0/1 veya 0..k-1)
    target : hedef (None -> hepsi 0)
    toggle : (r,c) -> etkilenen hücreler
    k_states: her hücrenin kaç durumu var (2 = aç/kapa). k>2 için GF(k) (k asal olmalı).
    Dönüş: basılacak (r,c) listesi; k>2 ise her hücre tekrar sayısı kadar listede yer alır.
    """
    R, C = len(state), len(state[0])
    n = R * C
    toggle = toggle or plus_pattern(R, C)
    target = target or [[0] * C for _ in range(R)]
    p = k_states

    # A x = b (mod p). Sütun j = j. düğmeye basmanın etkisi.
    A = [[0] * n for _ in range(n)]
    for j in range(n):
        r, c = divmod(j, C)
        for (tr, tc) in toggle(r, c):
            A[tr * C + tc][j] = (A[tr * C + tc][j] + 1) % p
    b = [(target[i // C][i % C] - state[i // C][i % C]) % p for i in range(n)]

    # Gauss eliminasyonu mod p
    M = [A[i] + [b[i]] for i in range(n)]
    pivot_cols = []
    row = 0
    for col in range(n):
        piv = next((i for i in range(row, n) if M[i][col] % p), None)
        if piv is None:
            continue
        M[row], M[piv] = M[piv], M[row]
        inv = pow(M[row][col], -1, p)
        M[row] = [(v * inv) % p for v in M[row]]
        for i in range(n):
            if i != row and M[i][col]:
                f = M[i][col]
                M[i] = [(vi - f * vr) % p for vi, vr in zip(M[i], M[row])]
        pivot_cols.append(col)
        row += 1
        if row == n:
            break
    # tutarsızlık kontrolü
    for i in range(row, n):
        if any(M[i][:n]) is False and M[i][n] % p:
            return None
    x = [0] * n
    for i, col in enumerate(pivot_cols):
        x[col] = M[i][n] % p  # serbest değişkenler 0
    presses: List[Pos] = []
    for j in range(n):
        presses += [divmod(j, C)] * x[j]
    return presses
