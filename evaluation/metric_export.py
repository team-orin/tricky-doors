"""Portable Python runtime exporter for the game's tabular telemetry."""
import csv
from html import escape
import sys


def safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def plot(path, title, labels, values):
    # Keep the full resolution in CSV and the native chart. Bin long SVG series by peak.
    stride = max(1, (len(values)+99)//100)
    peak = max(values) or 1
    n = (len(values)+stride-1)//stride
    dx = 860/n
    with path.open("w", encoding="utf8") as f:
        print('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 430" '
              'font-family="Arial,sans-serif" fill="#122E3C"><rect width="960" height="430" fill="white"/>', file=f)
        caption = f" (peak per {stride} points)" if stride>1 else ""
        print(f'<text x="65" y="40" font-size="23">{escape(title+caption)}</text>',file=f)
        for i in range(5):
            y = 355-i*70
            print(f'<path d="M70 {y}H930" stroke="#d9e4e5"/><text x="63" y="{y+5}" '
                  f'text-anchor="end" font-size="12">{peak*i/4:.3g}</text>',file=f)
        for j, start in enumerate(range(0,len(values),stride)):
            val = max(values[start:start+stride])
            height = val/peak*280
            x = 70+dx*(j+.5)
            label = escape(str(labels[start]).replace("models.","").replace(":decide",""))
            width = min(120, dx*.75)
            print(f'<rect x="{x-width/2}" y="{355-height}" width="{width}" height="{height}" '
                  f'fill="#00756B"><title>{label} = {val}</title></rect>', file=f)
            if j % max(1,(n+8)//9) == 0:
                print(f'<text x="{x}" y="383" font-size="13" text-anchor="middle">{label[:14]}</text>',file=f)
            if n<=16:
                print(f'<text x="{x}" y="{347-height}" font-size="13" text-anchor="middle">{val:.4g}</text>',file=f)
        print("</svg>",file=f)


def export(folder, tables):
    import xlsxwriter
    sheets = {key: tables[key] for key in dict.fromkeys(["Summary","Models",*tables])
              if tables.get(key)}
    columns = {}
    for key, rows in sheets.items():
        cols = list(dict.fromkeys(k for row in rows for k in row))
        columns[key] = cols
        with (folder/(key.lower()+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows([safe(row.get(c)) for c in cols] for row in rows)
    charts = [("Actions","operation","count","Device inputs by type"),
              ("Decisions","step","decision_ms","Decision latency by step (ms)"),
              ("Models","policy","calls","Policy calls"),
              ("Resources","elapsed_s","rss_mib","Process memory (MiB) by elapsed time (s)"),
              ("Timing","command","duration_ms","Command duration (ms)"),
              ("Layers","depth","states","BFS states by depth"),
              ("Puzzles","puzzle","seconds","Elapsed time per puzzle (s)"),
              ("Benchmark","method","solved","Solved starts on the crossed board")]
    target = folder/"metrics.xlsx"
    with xlsxwriter.Workbook(str(target),{"strings_to_formulas":False,"strings_to_urls":False}) as book:
        header = book.add_format({"bold":True,"bg_color":"#122E3C","font_color":"white","valign":"vcenter"})
        for key, rows in sheets.items():
            tab = book.add_worksheet(key)
            tab.freeze_panes(1,1)
            tab.set_row(0,24)
            cols = columns[key]
            tab.write_row(0,0,cols,header)
            for i,row in enumerate(rows,1):
                tab.write_row(i,0,[row.get(c) for c in cols])
            tab.autofilter(0,0,len(rows),len(cols)-1)
            for col, field in enumerate(cols):
                width = max(len(field)+6, max(len(str(row.get(field,""))) for row in rows)+3)
                tab.set_column(col,col,min(65,max(16,width)))
        summary = book.get_worksheet_by_name("Summary")
        index = 0
        for key, category, value, title in charts:
            if key not in sheets:
                continue
            rows = sheets[key]
            labels = [r[category] for r in rows]
            values = [r[value] for r in rows]
            plot(folder/(key.lower()+".svg"), title, labels, values)
            chart = book.add_chart({"type":"column"})
            x,y = columns[key].index(category),columns[key].index(value)
            chart.add_series({"categories":[key,1,x,len(rows),x],"values":[key,1,y,len(rows),y],
                              "fill":{"color":"#00756B"},"border":{"none":True}})
            chart.set_title({"name":title})
            chart.set_legend({"none":True})
            chart.set_y_axis({"min":0})
            summary.insert_chart(1+index*17,3,chart,{"y_scale":.95})
            index += 1
    print("Excel:",target.resolve(),file=sys.stderr,flush=True)
