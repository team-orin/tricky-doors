"""Deterministic checks on symbolic states. Never counts synthetic trials as episodes."""
from itertools import permutations
import random
from models.apartment import chip_plan
from models.wheel import exchange, target
from solvers import copper
from solvers.queens import solve

def rotate(tile,n):
    ring = '|-' if tile in '|-' else 'abcd'
    return ring[(ring.index(tile)+n)%len(ring)] if tile in ring else tile

def connected(grid):
    x,y,entry = 0,0,3
    seen = set()
    while 0<=x<9 and 0<=y<4 and (x,y) not in seen:
        seen.add((x,y))
        ports=copper.PORTS[grid[y][x]]
        if len(ports)!=2 or entry not in ports:
            return False
        direction=next(p for p in ports if p!=entry)
        dx,dy=copper.DIR[direction]
        x,y,entry=x+dx,y+dy,(direction+2)%4
    return (x,y)==(9,1)

def benchmark(seed=521):
    rng = random.Random(seed)
    lengths = [len(chip_plan(''.join(s))) for s in permutations('GBY.OP')]
    print('Chips: %d states, max %d, mean %.2f' % (len(lengths),max(lengths),sum(lengths)/len(lengths)))
    goal = target()
    if not goal or sorted(goal)!=list(range(18)):
        raise ValueError('No valid wiring assignment')
    swaps = []
    for _ in range(1000):
        state=rng.sample(range(18),18)
        for count in range(18):
            pair=exchange(state,goal)
            if not pair:
                break
            i,j=pair
            state[i],state[j]=state[j],state[i]
        if state!=goal:
            raise ValueError('Invalid swap plan')
        swaps.append(count)
    print('Wheel: %d permutations, max %d, mean %.2f swaps' % (len(swaps),max(swaps),sum(swaps)/len(swaps)))
    turns = []
    for _ in range(1000):
        board=[[rotate(c,rng.randrange(4)) for c in row] for row in
               ('-||-|cVba','b|cVV|b-a','|Vc-|cVcb','b|--||-|a')]
        path = copper.plan(board)
        for x,y in path:
            board[y][x] = rotate(board[y][x],1)
        if not connected(board):
            raise ValueError('Invalid pipeline')
        turns.append(len(path))
    print('Pipes: %d rotations, max %d, mean %.2f taps' % (len(turns),max(turns),sum(turns)/len(turns)))
    count=0
    for r in range(1,9):
        for s in range(1,9):
            ans=solve({1:r,7:s}, set())
            if ans:
                if ans[0]!=r or ans[6]!=s or any(len({v+i*d for i,v in enumerate(ans)})!=8 for d in (-1,0,1)):
                    raise ValueError('Invalid queen placement')
                count+=1
    print('Queens: %d of 64 fixed pairs feasible' % count)

if __name__=='__main__':
    benchmark()

