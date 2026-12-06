"""
Kombinasyon kilidi / şifre bulmacaları için genel CSP çözücü.
Kullanım: sembollerin alan(domain)larını ve kısıtları (lambda) ver; tüm çözümleri döndürür.

Tricky Doors'ta ipuçları genelde şöyledir: "3 doğru, 1 yanlış yerde" (Mastermind tipi),
"toplamı 12", "ilk rakam son rakamın iki katı", belirli sembollerin sıralaması.
Mastermind ipuçları için mastermind_constraint() yardımcısı var.
"""
from itertools import product
from typing import Callable, Iterable, List, Sequence, Tuple


def solve(domains: Sequence[Iterable], constraints: List[Callable[[Tuple], bool]],
          distinct: bool = False, limit: int = 50) -> List[Tuple]:
    sols = []
    for cand in product(*domains):
        if distinct and len(set(cand)) != len(cand):
            continue
        if all(c(cand) for c in constraints):
            sols.append(cand)
            if len(sols) >= limit:
                break
    return sols


def mastermind_constraint(guess: Sequence, exact: int, misplaced: int) -> Callable[[Tuple], bool]:
    """guess denemesine karşı 'exact doğru yerde, misplaced yanlış yerde' ipucu."""
    def c(cand: Tuple) -> bool:
        ex = sum(1 for a, b in zip(cand, guess) if a == b)
        common = 0
        for s in set(guess):
            common += min(list(cand).count(s), list(guess).count(s))
        return ex == exact and (common - ex) == misplaced
    return c
