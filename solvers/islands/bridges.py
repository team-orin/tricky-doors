"""Vertex-disjoint routing with two separate channels at bridge crossings."""
from collections import deque
from itertools import permutations
PAIRS=[((0,8),(5,0)),((2,7),(8,8)),((0,7),(2,6)),((1,7),(5,6)),((2,2),(4,6))]
BRIDGES={(4,1),(6,1),(3,4),(7,4)}

def solve(pairs,bridges,size=9,limit=200000):
    terminals={v for p in pairs for v in p}
    if len(terminals)!=2*len(pairs) or terminals & bridges:raise ValueError('bad endpoints')
    count=0
    adj={}
    for y in range(size):
        for x in range(size):
            for z in ([0,1] if (x,y) in bridges else [2]):
                adj[x,y,z]=[]
                for dx,dy in ((1,0),(0,-1),(-1,0),(0,1)):
                    a,b=x+dx,y+dy
                    if not(0<=a<size and 0<=b<size) or z==abs(dx):continue
                    adj[x,y,z].append((a,b,abs(dy) if (a,b) in bridges else 2))
    tasks=[((*a,2),(*b,2)) for a,b in pairs]
    used={v for pair in tasks for v in pair}
    def reach(end,start):
        d={end:0}
        q=deque([end])
        while q:
            v=q.popleft()
            for n in adj[v]:
                if n not in d and (n not in used or n==start):
                    d[n]=d[v]+1
                    if n!=start:q.append(n)
        return d
    def dfs(paths):
        nonlocal count
        count+=1
        if count>limit:raise RuntimeError("search limit")
        options=[]
        for i,path in enumerate(paths):
            goal=tasks[i][1]
            v=path[-1]
            if v==goal:continue
            d=reach(goal,v)
            if v not in d:return None
            # A shortest simple path never requires revisiting a neighbor of its own prefix.
            moves=[n for n in adj[v] if n in d and (n==goal or not any(q in adj[n] for q in path[:-1]))]
            if not moves:return None
            options.append((len(moves),d[v],i,sorted(moves,key=d.get)))
        if not options:return [list(path) for path in paths]
        _,_,i,moves=min(options)
        goal=tasks[i][1]
        for n in moves:
            paths[i].append(n)
            if n!=goal:used.add(n)
            result=dfs(paths)
            if result:return result
            if n!=goal:used.remove(n)
            paths[i].pop()
        return None
    paths=dfs([[a] for a,b in tasks])
    return ([[v[:2] for v in path] for path in paths] if paths is not None else None),count

if __name__=='__main__':
    paths,n=solve(PAIRS,BRIDGES)
    print(n,paths)


