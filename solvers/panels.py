"""Multi-target prefix CSP for vertical sliding panels. Inputs transcribed from the game."""
from itertools import accumulate, product
from operator import add

def options(rows):
    return list(zip(*(accumulate(col, add, initial=0) for col in zip(*rows))))

def plans(panels, target, visible):
    if len(visible)!=len(panels) or not panels:
        raise ValueError("Need a visible height per panel")
    domains=[options(p) for p in panels]
    if any(not 0 <= n < len(d) for n,d in zip(visible,domains)):
        raise ValueError("Invalid starting height")
    result=[]
    for heights in product(*(range(len(d)) for d in domains)):
        counts=[d[h] for d,h in zip(domains,heights)]
        if tuple(map(sum,zip(*counts)))==tuple(target):
            moves=[(i,1 if h>n else -1) for i,(n,h) in enumerate(zip(visible,heights)) for _ in range(abs(h-n))]
            result.append((len(moves),heights,moves))
    return sorted(result)

# Each row contains the number of cubes and flowers, top to bottom.
CHEST=[[(3,1),(1,1),(3,0)],[(1,1),(0,2),(0,2)],[(2,1),(2,1),(1,0)],
       [(0,2),(3,1),(2,2)],[(1,1),(1,1),(1,2)]]
ARROWS=[(121,165),(249,293),(391,434),(511,554),(636,679)]
def clicks(moves):
    return " ".join(f"{ARROWS[i][direction<0]},239" for i,direction in moves)

if __name__=="__main__":
    solutions=plans(CHEST,(10,10),(2,3,3,3,3))
    print(len(solutions),solutions[:3],clicks(solutions[0][2]))
