"""Route tokens to colored sockets on directed rails by precedence planning."""
from graphlib import TopologicalSorter

def routes(edges,starts,goals):
    if set(starts)!=set(goals) or len(set(goals.values()))!=len(goals):
        raise ValueError("One distinct goal per token required")
    paths={}
    order=TopologicalSorter()
    for token,start in starts.items():
        path=[start]
        while path[-1]!=goals[token]:
            nxt=edges.get(path[-1])
            if nxt is None or nxt in path:
                raise ValueError("Unreachable destination")
            path.append(nxt)
        paths[token]=path
        order.add(token)
        for other,target in goals.items():
            if target in path[:-1]:
                order.add(other,token)
            if starts[other] in path[1:]:
                order.add(token,other)
    # Complete each route before starting another. Reject cyclic dependencies.
    return [(token,a,b) for token in order.static_order()
            for a,b in zip(paths[token],paths[token][1:])]

START=dict(pink=(77,195),blue=(506,72),cyan=(403,70),yellow=(300,72),
           lime=(207,71),red=(113,72),orange=(695,71),green=(726,195),violet=(602,70))
GOAL=dict(pink=(506,318),blue=(403,318),cyan=(403,234),yellow=(303,196),
          lime=(209,281),red=(137,195),orange=(504,196),green=(598,281),violet=(669,195))
def rails():
    edges={}
    for colors in [('red','lime','yellow','cyan','blue','pink'),('violet','green','orange','cyan')]:
        edges.update((GOAL[a],GOAL[b]) for a,b in zip(colors,colors[1:]))
    for color in START:
        edges[START[color]]=GOAL['red' if color in ('pink','yellow','lime','red') else 'cyan' if color=='cyan' else 'violet']
    return edges
if __name__=='__main__':
    plan=routes(rails(),START,GOAL)
    print(len(plan), ' '.join('%d,%d'%a for color,a,b in plan if color!='pink'))
