"""Build offline dashboards from metrics folders or pre-instrumentation live traces."""
import csv
import json
import os
import re
import sys
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.analytics import analyze, num
from evaluation.metric_export import safe

LIVE = Path("data/live")


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.writer(stream)
        keys = list(dict.fromkeys(k for row in rows for k in row))
        w.writerow(keys)
        for row in rows:
            w.writerow([safe(row.get(k)) for k in keys])


def import_live(root, path):
    """Only observations that confirm the preceding command count as applied."""
    rows, inputs, ids, proposals = [], [], set(), {}
    start = end = obs = None
    errors = []
    for event in records(path):
        if "error" in event:
            message = str(event["error"])
            if not re.fullmatch(r"[A-Za-z .,;:-]{1,110}",message):
                message = "Live command failed"
            errors.append(dict(step=len(rows)+1, category="live", error=message))
        if "proposal" in event:
            proposals[event["proposal"]["id"]] = event["proposal"]
        if "observation" not in event:
            continue
        obs = event["observation"]
        ids.add(obs["id"])
        end = num(obs.get("timestamp"))
        if start is None:
            start = end
        prev = obs.get("previous") or {}
        a = prev.get("action") or {}
        if not a or a.get("id") not in ids:
            continue
        p = proposals.get(a["id"],a)
        x,y = p.get("xy",[None,None])
        rows.append(dict(step=len(rows)+1,elapsed_s=end-start if end and start else None,
                         policy=prev.get("policy","unknown"), executed=a["op"], proposed=p["op"],
                         change=prev.get("change"), observation_id=a["id"], after_id=obs["id"], x=x,y=y,
                         preview=a["id"] in proposals))
        if a["op"] in ("tap","drag"):
            w,h = obs["size"]
            inputs.append(dict(step=len(rows),op=a["op"],x=x,y=y,width=w,height=h))
    if not rows and not errors:
        return
    obs = obs or {}
    folder = root/("legacy-"+path.stem)
    folder.mkdir(exist_ok=True)
    summary = dict(command="live",episode=obs.get("episode"),mock=obs.get("simulated"),
                   apply=not proposals,log=path.name,status="legacy_error" if errors else "legacy",
                   elapsed_s=rows[-1]["elapsed_s"] if rows else None,
                   decisions=len(rows),inputs=len(inputs),observations=len(ids))
    save_csv(folder/"summary.csv",[dict(metric=k,value=v) for k,v in summary.items()])
    save_csv(folder/"decisions.csv",rows)
    save_csv(folder/"inputs.csv",inputs)
    save_csv(folder/"errors.csv",errors)
    save_csv(folder/"models.csv",[dict(policy=k,proposals=v) for k,v in Counter(r["policy"] for r in rows).items()])


def heatmap(folder, inputs):
    if not inputs:
        return False
    import cv2
    import numpy as np
    density = np.zeros((540,960),np.float32)
    for r in inputs:
        if r.get("op")!="tap" or not num(r.get("width")) or not num(r.get("height")):
            continue
        x,y = int(float(r["x"])*960/float(r["width"])),int(float(r["y"])*540/float(r["height"]))
        if 0<=x<960 and 0<=y<540:
            density[y,x]+=1
    if not density.any():
        return False
    smooth = cv2.GaussianBlur(density,(101,101),16)
    img = cv2.applyColorMap(np.uint8(255*np.sqrt(smooth/smooth.max())),cv2.COLORMAP_INFERNO)
    for y,x in zip(*density.nonzero()):
        cv2.circle(img,(int(x),int(y)),3,(255,255,255),1)
    (folder/"heatmap.png").write_bytes(cv2.imencode(".png",img)[1].tobytes())
    return True


def validate(review, duration):
    if not isinstance(review,dict):
        raise ValueError("Invalid review")
    for k,limit in (("start",100),("end",100),("interventions",1e9),("completion_s",duration)):
        if review.get(k) not in (None,""):
            n = num(review[k])
            if n is None or n<0 or (limit is not None and n>limit) or (k=="interventions" and n%1):
                raise ValueError(k)
    for group in ("actions","puzzles"):
        if not isinstance(review.get(group,{}),dict):
            raise ValueError("Invalid labels")
        for step, row in review.get(group,{}).items():
            if not step.isdigit() or not isinstance(row,dict):
                raise ValueError("Invalid step")
            if row.get("result","") not in ("","success","failed","wrong_object","invalid"):
                raise ValueError("Invalid action result")
            if "solved" in row and type(row["solved"]) is not bool:
                raise ValueError("Expected boolean")
            for k in ("puzzle","solver","note"):
                if k in row and not isinstance(row[k],str):
                    raise ValueError(k)
            for k in ("attempts","optimal"):
                if row.get(k) not in ("",None):
                    n=num(row[k])
                    if n is None or n<0 or n%1:
                        raise ValueError(k)
            if any(not isinstance(v,(str,int,float,bool,type(None))) for v in row.values()):
                raise ValueError("Invalid label")
    return review


def load(folder, traces):
    tables=defaultdict(list)
    for f in folder.glob("*.csv"):
        if not f.name.startswith("analysis_"):
            tables[f.stem]=read_csv(f)
    s={r["metric"]:r["value"] for r in tables["summary"]}
    log=LIVE/Path(s.get("log","-")).name
    if log.is_file() and tables["decisions"] and not tables["decisions"][0].get("observation_id"):
        obs=[e["observation"]["id"] for e in records(log) if "observation" in e]
        for row in tables["decisions"]:
            i=int(row["step"])-1
            if 0<=i<len(obs):
                row["observation_id"]=obs[i]
    for row in tables["decisions"]:
        old=traces.get(row.get("observation_id"))
        if old and not row.get("purpose"):
            row.update(scene=old[0], purpose=old[1])
    f=folder/"review.json"
    review=validate(json.loads(f.read_text(encoding="utf-8-sig")),num(s.get("elapsed_s"))) if f.exists() else {}
    result=analyze(tables,review)
    result.update(id=folder.name, heat=heatmap(folder,tables["inputs"]), excel=(folder/"metrics.xlsx").exists())
    for a, source in zip(result["actions"],tables["decisions"]):
        a["images"]=[k for k in ("before","target","after")
                     if (folder/"screenshots"/f'{a["step"]}-{k}.jpg').exists()]
        if not a["images"]:
            for label, field in (("before","observation_id"),("after","after_id")):
                idx = source.get(field) or ""
                if re.fullmatch(r"[0-9a-f]{32}/[0-9]+",idx):
                    frame = LIVE/"frames"/(idx+".png")
                    if frame.is_file():
                        a.setdefault("legacy",{})[label] = frame.resolve().as_uri()
    for k in ("puzzles","api","actions","searches","errors","session"):
        rows = [result[k]] if k=="session" else result[k]
        if k=="actions":
            rows = [{key:v for key,v in row.items() if key!="legacy"} for row in rows]
        save_csv(folder/f"analysis_{k}.csv",rows)
    return result


def workbook(root, tables):
    import xlsxwriter
    path=root/"all_sessions.xlsx"
    tmp=path.with_suffix(".tmp")
    try:
        with xlsxwriter.Workbook(str(tmp),{"strings_to_formulas":False,"strings_to_urls":False}) as book:
            fmt=book.add_format({"bold":True,"font_color":"white","bg_color":"#12374A"})
            for name,rows in tables.items():
                if not rows:
                    continue
                ws=book.add_worksheet(name)
                cols=list(dict.fromkeys(k for row in rows for k in row))
                ws.freeze_panes(1,1)
                ws.write_row(0,0,cols,fmt)
                for i,row in enumerate(rows,1):
                    ws.write_row(i,0,[row.get(k) for k in cols])
                ws.set_column(0,len(cols)-1,22)
                ws.set_column(0,0,43)
                ws.autofilter(0,0,len(rows),len(cols)-1)
        tmp.replace(path)
    except PermissionError:
        print("Close all_sessions.xlsx, then run main.py dashboard again",file=sys.stderr)


def render(path, payload):
    template=Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8-sig")
    data=json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    path.write_text(template.replace("/*DATA*/",data),encoding="utf8")


def rebuild(root,focus=None,launch=False,legacy=None,review=None):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    if legacy:
        known={r["value"] for f in root.glob("*/summary.csv") for r in read_csv(f) if r["metric"]=="log"}
        for f in (legacy.glob("*.jsonl") if legacy.is_dir() else [legacy]):
            if f.name not in known or (root/("legacy-"+f.stem)).is_dir():
                import_live(root,f)
    folders={f.parent.name:f.parent for f in root.glob("*/summary.csv") if (f.parent/"timing.csv").exists()
             or (f.parent/"decisions.csv").exists() or any(r.get("metric")=="command" for r in read_csv(f))}
    if review:
        labels=json.loads(review.read_text(encoding="utf-8-sig"))
        folder=folders[labels["id"]]
        s={r["metric"]:r["value"] for r in read_csv(folder/"summary.csv")}
        validate(labels,num(s.get("elapsed_s")))
        (folder/"review.json").write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding="utf8")
        focus=folder.name
    traces={}
    for f in (LIVE/"graphs").glob("*trace.jsonl"):
        for rec in records(f):
            if rec.get("id"):
                traces[rec["id"]]=(rec.get("scene",""),(rec.get("plan") or {}).get("action_type",""))
    tables=defaultdict(list)
    sessions=[]
    for key in sorted(folders,key=lambda k:(not k.startswith("legacy-"),k),reverse=True):
        try:
            d=load(folders[key],traces)
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            print("Skipped",key,exc,file=sys.stderr)
            continue
        sessions.append(d)
        tables["Sessions"].append(dict(id=key,**d["session"]))
        for k in ("models","api","puzzles","searches","errors","episodes"):
            tables[k].extend(dict(id=key,**r) for r in d[k])
    if not sessions:
        print("No sessions found",file=sys.stderr)
        return
    comparison=tables["Sessions"]
    for d in sessions:
        render(root/d["id"]/"dashboard.html",dict(data=d,comparison=comparison,home=False))
    selected=next((d for d in sessions if d["id"]==focus),sessions[0])
    dest=root/"dashboard.html"
    render(dest,dict(data=selected,comparison=comparison,home=True,archive=(root/"archive"/"dashboard.html").is_file()))
    for tab,name in [("models","model"),("Sessions","episode"),("api","api"),("puzzles","puzzle")]:
        save_csv(root/(name+"_comparison.csv"),tables[tab])
    workbook(root,tables)
    print("Dashboard:",dest.resolve(),file=sys.stderr)
    if launch:
        webbrowser.open(dest.resolve().as_uri())


def command(args):
    rebuild(args.root or os.getenv("TRICKY_METRICS_DIR","data/metrics"),launch=args.open,
            legacy=args.legacy,review=args.review)
