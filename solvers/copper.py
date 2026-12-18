"""Read the copper grid and find a simple path of minimum clockwise turn cost."""
import cv2
import numpy as np

DIR = ((0,-1),(1,0),(0,1),(-1,0))
PORTS = {"|":(0,2), "-":(1,3), "a":(0,1), "b":(1,2), "c":(2,3), "d":(0,3),
         "V":(0,1,2,3), ".":()}
SYMBOL = {v:k for k,v in PORTS.items()}

def point(c,r):
    return round(72+62.5*c), round(60+62.5*r)

def read_grid(frame):
    b = cv2.resize(frame,(640,360)).astype(np.int16)
    copper = b[:,:,2]-b[:,:,0]
    rows = []
    for r in range(4):
        row = ''
        for c in range(9):
            x,y = point(c,r)
            ports = []
            for i,(dx,dy) in enumerate(DIR):
                u,v = x+23*dx,y+23*dy
                if copper[v-3:v+4,u-3:u+4].mean()>24:
                    ports.append(i)
            symbol = SYMBOL.get(tuple(ports))
            if symbol is None:
                return None
            row += symbol
        rows.append(row)
    s = ''.join(rows)
    if s.count('V') == 5 and '.' not in s:
        return tuple(rows)

def plan(grid, through_valves=False):
    """Branch and bound. The visited set prevents assigning a tile twice."""
    best = None
    used = set()
    def visit(c,r,entry,moves):
        nonlocal best
        if best is not None and len(moves)>=len(best):
            return
        if (c,r)==(len(grid[0]),1):
            best = moves
            return
        if not (0<=c<len(grid[0]) and 0<=r<len(grid)) or (c,r) in used:
            return
        tile = grid[r][c]
        if tile=='.' or (tile=='V' and not through_valves):
            return
        used.add((c,r))
        ways = [(1,3)] if tile=='V' else [tuple((p+n)%4 for p in PORTS[tile])
                                          for n in range(2 if tile in '|-' else 4)]
        for n,ports in enumerate(ways):
            if entry in ports:
                out = ports[1-ports.index(entry)]
                dx,dy = DIR[out]
                visit(c+dx,r+dy,(out+2)%4,moves+[(c,r)]*n)
        used.remove((c,r))
    visit(0,0,3,[])
    return best

def next_move(frame, grid):
    path = plan(grid)
    if path is None:
        return None
    if path:
        return point(*path[0])
    # After the path is complete the red handles can turn from right to left.
    red = frame[:,:,2].astype(float)-frame[:,:,1]
    for r,row in enumerate(grid):
        for c,tile in enumerate(row):
            if tile=='V':
                x,y = point(c,r)
                if red[y-4:y+5,x+24:x+27].mean()>82:
                    return x,y
    return None
