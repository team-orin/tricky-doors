"""Pure aggregations for exported CSVs. Unknown outcomes are never counted as failures."""
from collections import Counter, defaultdict
from itertools import groupby
from math import isfinite


def num(x):
    try:
        v = float(x)
        return v if isfinite(v) else None
    except (TypeError, ValueError):
        return None


def ratio(n, d, scale=1):
    return round(n*scale/d, 4) if d and n is not None else None


def flag(x):
    return str(x).lower() == "true"


def effective(nodes, depth):
    """Solve 1 + b + ... + b**depth = nodes."""
    if not depth or not nodes:
        return None
    low, high = 0., float(nodes)
    for _ in range(55):
        mid = (low+high)/2
        total = 1.
        for _ in range(int(depth)):
            total = 1 + total*mid
            if total > nodes:
                break
        if total > nodes:
            high = mid
        else:
            low = mid
    return round(low, 4)


def searches(t):
    out = []
    for name in ("bfs", "queens", "sliding"):
        for r in t[name]:
            row = dict(algorithm=r.get("algorithm", name.upper()), **{k:num(r.get(k)) for k in (
                "step","search","generated","expanded","visited","revisited","pruned","backtracks",
                "max_depth","max_frontier","solution_depth","elapsed_ms","widest","layers",
                "nodes","candidate_checks","rejected","dead_ends","solutions")})
            if row["generated"]:
                row["branching"] = ratio(row["generated"]-1, row["expanded"])
                row["effective_b"] = effective(row["generated"], row["solution_depth"])
            out.append(row)
    return out


def api_stats(rows):
    for model, group in groupby(sorted(rows, key=lambda x:x["model"]), lambda x:x["model"]):
        g = list(group)
        replies = sum(flag(r["response_received"]) for r in g)
        total = sum(num(r["request_ms"]) or 0 for r in g)
        tokens = [num(r.get("total_tokens")) for r in g if num(r.get("total_tokens")) is not None]
        cached = [num(r.get("cached_tokens")) for r in g if num(r.get("cached_tokens")) is not None]
        yield dict(model=model, requests=len(g), responses=replies, response_pct=ratio(replies,len(g),100),
                   wait_s=round(total/1000,3), mean_ms=ratio(total,len(g)),
                   tokens=sum(tokens) if tokens else None, cached_tokens=sum(cached) if cached else None,
                   timeouts=sum(r.get("error")=="timeout" for r in g) if "error" in g[0] else None,
                   http429=sum(r.get("http_status")=="429" for r in g) if "http_status" in g[0] else None)


def analyze(t, review):
    s = {r["metric"]:r["value"] for r in t["summary"]}
    api = list(api_stats(t["gemini"]))
    calls = defaultdict(list)
    for r in t["gemini"]:
        calls[r["step"]].append(r)
    actions, seen = [], set()
    for r in t["decisions"]:
        step = r["step"]
        label = review.get("actions",{}).get(step,{})
        valid = r["executed"] in ("tap","drag") and not flag(r.get("preview"))
        key = (r.get("x"),r.get("y"))
        change = num(r.get("change"))
        purpose = r.get("purpose") or r.get("puzzle") or r.get("proposed") or ""
        description = {"chips":"Follow the shortest chip path", "queens":"Move toward a valid queen placement",
            "use_item":"Apply an inventory item", "combine_items":"Combine inventory items",
            "back":"Return to the previous scene", "inspect_lift":"Inspect an inventory item",
            "inspect_read":"Identify the item", "drop_item":"Return the held item",
            "tap":"Select the target", "drag":"Move the target", "wait":"Wait for the scene",
            "stop":"Stop the policy"}.get(purpose,purpose)
        a = dict(step=int(step), source=r.get("source",""), description=description, seconds=num(r.get("elapsed_s")), policy=r["policy"],
                 model=r.get("model") or "", purpose=r.get("purpose") or "", scene=r.get("scene",""),
                 puzzle=label.get("puzzle",r.get("puzzle","")), op=r["executed"], x=num(key[0]), y=num(key[1]),
                 decision_ms=num(r.get("decision_ms")), change_pct=ratio(change,1,100),
                 repeat=valid and key in seen, valid=valid, result=label.get("result",r.get("verified","")) if valid else "",
                 note=label.get("note",""), api_calls=len(calls[step]), skipped=flag(r.get("skipped")),
                 preview=flag(r.get("preview")), proposed=r.get("proposed"))
        if valid:
            seen.add(key)
        actions.append(a)
    inputs = [a for a in actions if a["valid"]]
    def outcomes(rows):
        results = Counter(a["result"] for a in rows)
        ok = results["success"]
        failed = sum(results[x] for x in ("failed","wrong_object","invalid"))
        return dict(applied=len(rows), reviewed=ok+failed, successful=ok, failed=failed,
                    success_pct=ratio(ok,ok+failed,100), wrong_object=results["wrong_object"],
                    invalid=results["invalid"], repeats=sum(a["repeat"] for a in rows),
                    repeat_pct=ratio(sum(a["repeat"] for a in rows),len(rows),100))
    models = []
    for row in t["models"]:
        rows = [a for a in inputs if a["policy"]==row["policy"]]
        models.append(dict(row, **outcomes(rows)))
    for row in api:
        rows = [a for a in inputs if a["model"]==row["model"]]
        if not any(a["model"] for a in inputs) and inputs:
            row.update({key:None for key in outcomes([])})
        else:
            row.update(outcomes(rows))
        row["tokens_per_success"] = ratio(row["tokens"],row["successful"])
    duration = num(s.get("elapsed_s"))
    tokens = sum(r["tokens"] or 0 for r in api) or None
    start,end = (num(review.get(k)) for k in ("start","end"))
    if start is None:
        start = num(s.get("start_percent"))
    if len(t["episodes"]) == 1:
        if start is None:
            start = num(t["episodes"][0].get("start"))
        if end is None:
            end = num(t["episodes"][0].get("percent"))
        s.setdefault("episode",t["episodes"][0].get("episode"))
    gain = end-start if None not in (start,end) else None
    points = gain if gain and gain>0 else None
    done = num(review.get("completion_s"))
    if done is None and len(t["episodes"])==1:
        done = num(t["episodes"][0].get("completion_s"))
    interventions = num(review.get("interventions"))
    total = num(s.get("inputs"))
    mode = "mock" if flag(s.get("mock")) else "preview" if s.get("apply")=="False" else s.get("command")
    session = dict(episode=s.get("episode"),mode=mode,status=s.get("status"),elapsed_s=duration,
                   inputs=total, start=start,end=end,gain=gain,points_per_min=ratio(gain,duration,60),
                   inputs_per_point=ratio(total,points), completion_s=done if end==100 else None,
                   interventions=interventions, autonomous=(interventions==0 and start==0)
                   if end==100 and interventions is not None and start is not None and mode=="live" else None,
                   tokens=tokens,tokens_per_point=ratio(tokens,points), **outcomes(inputs))
    session.update(tokens_per_success=ratio(tokens,session["successful"]),
                   api_wait_s=round(sum(r["wait_s"] for r in api),3) if api or "gemini_requests" in s else None,
                   chip_cache_pct=ratio(sum(flag(r.get("cache_hit")) for r in t["chips"]),len(t["chips"]),100),
                   prompt_cache_pct=ratio(sum(r["cached_tokens"] or 0 for r in api),
                       sum(num(r.get("prompt_tokens")) or 0 for r in t["gemini"]),100)
                       if any(r["cached_tokens"] is not None for r in api) else None)
    puzzles = []
    for name, it in groupby(actions,lambda a:a["puzzle"]):
        rows = list(it)
        if not name:
            continue
        first,last = rows[0],rows[-1]
        meta = review.get("puzzles",{}).get(str(first["step"]),{})
        active = [a for a in rows if a["valid"]]
        optimal = num(meta.get("optimal"))
        if optimal is None and name=="chips":
            optimal = next((num(c["solution_depth"]) for c in t["chips"]
                            if int(c["step"])==first["step"]),None)
        detection = next((num(r["detection_ms"]) for r in t["detection"]
                          if int(r["step"])==first["step"]),None)
        elapsed = None
        cycle = next((num(r.get("cycle_ms")) for r in t["decisions"] if int(r["step"])==first["step"]),None)
        if None not in (last["seconds"],first["seconds"],cycle):
            elapsed = round(last["seconds"]-first["seconds"]+cycle/1000,3)
        goal = any(g["puzzle"]==name and first["step"] <= int(g["step"]) <= last["step"]
                   for g in t["goals"])
        solved = meta.get("solved", True if goal and active else None)
        solver = {"chips":"BFS","queens":"CSP","sliding":"A* / IDA*"}.get(name)
        puzzles.append(dict(puzzle=name,first=first["step"],last=last["step"],
            solver=meta.get("solver") or (solver if first["policy"] in ("models.apartment:decide","models.puzzles:decide") else None) or first["policy"], detection_ms=detection,
            attempts=num(meta.get("attempts")), observed_s=elapsed, solved=solved,
            solution_s=elapsed if solved is True else None, optimal=optimal, moves=len(active),
            optimality_pct=ratio(optimal,len(active),100) if solved is True else None, **outcomes(active)))
    errors = [dict(step=r["step"], model=r["model"],error=r.get("error") or "No response",
                   http_status=r.get("http_status")) for r in t["gemini"] if not flag(r["response_received"])]
    errors.extend(t["errors"])
    session["actions_without_api"] = sum(a["api_calls"]==0 for a in inputs) if s.get("gemini_requests") else None
    session["errors"] = len(errors)
    session["invalid_pct"] = ratio(session["invalid"],session["reviewed"],100)
    session["wrong_object_pct"] = ratio(session["wrong_object"],session["reviewed"],100)
    session["invalid_coordinates"] = sum(e.get("category")=="coordinate" for e in errors) if s.get("version")=="0.1.4" else None
    session["no_response"] = sum(row["requests"]-row["responses"] for row in api) if api else None
    session["timeouts"] = sum(row["timeouts"] or 0 for row in api) if api and api[0]["timeouts"] is not None else None
    session["http429"] = sum(row["http429"] or 0 for row in api) if api and api[0]["http429"] is not None else None
    session["model_switches"] = len(t["fallbacks"]) if "http_status" in next(iter(t["gemini"]),{}) else None
    return dict(summary=s, session=session, models=models, api=api, actions=actions, puzzles=puzzles,
                searches=searches(t), layers=t["layers"], chips=t["chips"], errors=errors,
                episodes=t["episodes"], review=review, fallbacks=t["fallbacks"])
