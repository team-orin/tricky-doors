"""Permutation CSP for the Amusement Park wheel. Coordinates are board calibration."""
from math import hypot
CENTERS = [(x,y) for i,x in enumerate((222,415,605,798,989,1181,1373))
           for y in ((277,451) if i%2 else (190,363,537))]
TERMINALS = "r654,104 g702,146 b750,194 y968,96 r407,539 y909,604 g949,637 b1490,397"
# A part's ports in the reference image, before any exchange.
PORTS = (
"r135,135 r208,111 b320,169 b200,282",
"y202,276 y342,359 g109,385 g215,451",
"b219,445 b339,538 y314,522 y127,575",
"b338,196 b419,181",
"g355,360 g512,467 r410,539 r314,486",
"y534,102 y697,135 b506,221 b601,269",
"r600,280 r614,451 g546,288 g740,361",
"r651,451 r593,631 g705,491 g536,615",
"y695,310 y789,365",
"g739,545 g897,471 r889,507 r794,536",
"g892,123 g1101,217 b970,109 b1090,195",
"r994,277 r1081,313",
"b942,455 b893,600 g1068,473 g977,621",
"g1190,184 g1143,378 y1280,232 y1102,347",
"y1171,365 y1081,524 b1296,484 b1184,529",
"g1275,126 g1497,182 r1269,161 r1479,225",
"g1367,276 g1381,442 b1270,405 b1467,306",
"g1363,450 g1295,645 b1463,497 b1280,627",
)

def parse(s):
    return [(p[0],*map(int,p[1:].split(','))) for p in s.split()]

def solve(tolerance=18):
    # Each free end needs a same-color partner, including external terminals.
    anchors = parse(TERMINALS)
    domains = [set(range(len(PORTS))) for _ in CENTERS]
    poses = {}
    for i,(u,v) in enumerate(CENTERS):
        for j,(x,y) in enumerate(CENTERS):
            poses[i,j] = [(color,a+u-x,b+v-y) for color,a,b in parse(PORTS[j])]
    def near(a,b):
        return a[0]==b[0] and hypot(a[1]-b[1],a[2]-b[2])<=tolerance
    ends = {p: [(a,[(k,l) for (k,l),q in poses.items() if k!=p[0] and l!=p[1] and
                       any(near(a,b) for b in q)]) for a in points if not any(near(a,b) for b in anchors)]
            for p,points in poses.items()}
    def search(d):
        while True:
            before = sum(map(len,d))
            for i,choices in enumerate(d):
                for j in list(choices):
                    if any(not any(l in d[k] for k,l in matches) for _,matches in ends[i,j]):
                        choices.remove(j)
                if not choices:
                    return None
                if len(choices)==1:
                    for k,other in enumerate(d):
                        if k!=i:
                            other.difference_update(choices)
            for j in range(len(d)):
                slots = [i for i,c in enumerate(d) if j in c]
                if not slots:
                    return None
                if len(slots)==1:
                    d[slots[0]]={j}
            if any(not c for c in d):
                return None
            if before==sum(map(len,d)):
                break
        if all(len(c)==1 for c in d):
            result=[next(iter(c)) for c in d]
            all_ends=anchors+[a for k,l in enumerate(result) for a in poses[k,l]]
            if all(sum(near(a,b) for b in all_ends)==2 for a in all_ends):
                return result
            return None
        i=min((i for i,c in enumerate(d) if len(c)>1),key=lambda i:len(d[i]))
        for j in sorted(d[i]):
            branch=[c.copy() for c in d]
            branch[i]={j}
            answer=search(branch)
            if answer:
                return answer
    return search(domains)

