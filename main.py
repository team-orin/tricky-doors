import argparse, ast, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = Path(__file__).with_name("VERSION").read_text(encoding="utf-8").strip()
BANNER = f"Team Orin | Tricky Doors v{VERSION}"


def cmd_solve(a):
    from solvers import REGISTRY
    problem = ast.literal_eval(a.problem)
    print(REGISTRY[a.type](problem))


def cmd_minigame(a):
    import cv2
    from perception import minigame_parsers as MP
    img = cv2.imread(a.image); board = tuple(map(int, a.board.split(',')))
    R, C = a.rows, a.cols
    if a.type == 'lights':
        from solvers import lights_out
        st = MP.parse_lights(img, board, R, C); print('okunan durum:', st)
        res = lights_out.solve(st); print('basılacak hücreler:', res)
        print('piksel:', [MP.cell_center(board, R, C, r, c) for r, c in (res or [])])
    elif a.type == 'pipes':
        from solvers import pipes
        grid, rot = MP.parse_pipes(img, board, R, C); print('okunan:', grid, rot)
        res = pipes.solve(grid, rot, set()); print('her hücre için tıklama sayısı:', res)
    elif a.type == 'sliding':
        from solvers import sliding
        cells = MP.split_cells(img, board, R, C)
        empty = min(((r, c) for r in range(R) for c in range(C)), key=lambda p: cells[p[0]][p[1]].std())
        if a.preview:
            px, py, pw, ph = map(int, a.preview.split(','))
            st = MP.match_to_preview(cells, img[py:py+ph, px:px+pw], empty)
        else:
            st = MP.sliding_image_order(cells, empty)
        print('okunan tahta:', st)
        res = sliding.solve(st); print(f'{len(res) if res else None} hamle:', res)
        print('piksel:', [MP.cell_center(board, R, C, r, c) for r, c in (res or [])])


def cmd_explore(a):
    from agent.explorer import Explorer
    from agent.minigame_runner import MiniGameRunner
    from interface.device import ADBDevice, PCDevice, ManualDevice
    from perception.screen import LayoutConfig
    layout = LayoutConfig()
    if a.backend == 'adb':
        dev = ADBDevice(); layout.width, layout.height = dev.w, dev.h
    elif a.backend == 'pc':
        dev = PCDevice(tuple(map(int, a.region.split(','))))
    else:
        dev = ManualDevice()
    advisor = None
    if a.vlm:
        from vlm.advisor import Advisor
        advisor = Advisor(model=a.vlm_model, base_url=a.vlm_url)
    ep = f'{a.episode:02d}'
    mg = MiniGameRunner(f'data/episodes/ep{ep}.json')
    from evaluation.metrics import instrument
    ex = Explorer(instrument(dev), layout, f'data/episodes/ep{ep}_graph.json', advisor=advisor, minigame_detector=mg)
    ex.run(max_steps=a.steps)


def cmd_autopilot(a):
    from interface.windows_game import WindowsGame, AgentInterrupted
    from agent.autopilot import Autopilot
    from perception.screen import LayoutConfig
    layout = LayoutConfig()
    dev = WindowsGame(title=a.title, exe_path=a.exe, logical_size=(layout.width, layout.height))
    advisor = None
    if a.vlm:
        from vlm.advisor import Advisor
        advisor = Advisor(model=a.vlm_model, base_url=a.vlm_url)
    regions = json.load(open('data/autopilot.json')).get('percent_regions', {}) if os.path.exists('data/autopilot.json') else {}
    from evaluation.metrics import instrument
    ap = Autopilot(instrument(dev), layout, advisor=advisor, percent_regions=regions)
    try:
        ap.run([int(x) for x in a.episodes.split(',')], steps=a.steps, minutes=a.minutes)
    except AgentInterrupted as e:
        print('DURDURULDU:', e)


def cmd_graph(a):
    g = json.load(open(f'data/episodes/ep{a.episode:02d}_graph.json'))
    print('digraph G {')
    for sid, s in g['scenes'].items():
        kinds = {}
        for h in s['hotspots'].values(): kinds[h['kind']] = kinds.get(h['kind'], 0) + 1
        print(f'  {sid} [label="{sid}\\n{kinds}"];')
        if s.get('parent'): print(f'  {s["parent"]} -> {sid};')
    print('}')
    print('# Görselleştir: python main.py graph --episode 1 | dot -Tpng -o graph.png', file=sys.stderr)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--version", action="version", version=BANNER,
                   help="Proje sürümünü göster ve çık")
    if args[:1] == ["--version"]:
        p.parse_args(args)
    print(BANNER, file=sys.stderr, flush=True)
    from solvers import REGISTRY
    sp = p.add_subparsers(dest="cmd", required=True)
    from evaluation.dashboard import command
    dashboard = sp.add_parser("dashboard", help="Rebuild offline performance reports")
    dashboard.add_argument("--root", type=Path)
    dashboard.add_argument("--legacy", type=Path, help="Import a live JSONL file or directory")
    dashboard.add_argument("--review", type=Path, help="Import a dashboard review JSON")
    dashboard.add_argument("--open", action="store_true")
    dashboard.set_defaults(f=command)
    from bridge.runner import add_command
    add_command(sp)
    from bridge import demo
    demo.add_command(sp)
    s = sp.add_parser('solve'); s.add_argument('type', choices=REGISTRY); s.add_argument('problem'); s.set_defaults(f=cmd_solve)
    m = sp.add_parser('minigame'); m.add_argument('--type', required=True); m.add_argument('--image', required=True)
    m.add_argument('--rows', type=int, required=True); m.add_argument('--cols', type=int, required=True)
    m.add_argument('--board', required=True); m.add_argument('--preview'); m.set_defaults(f=cmd_minigame)
    e = sp.add_parser('explore'); e.add_argument('--episode', type=int, required=True)
    e.add_argument('--backend', choices=['adb', 'pc', 'manual'], default='adb'); e.add_argument('--region', default='0,0,1600,900')
    e.add_argument('--steps', type=int, default=300); e.add_argument('--vlm', action='store_true')
    e.add_argument('--vlm-model', default='gpt-4o-mini'); e.add_argument('--vlm-url', default=None); e.set_defaults(f=cmd_explore)
    ap = sp.add_parser('autopilot'); ap.add_argument('--episodes', required=True)
    ap.add_argument('--steps', type=int, default=600); ap.add_argument('--minutes', type=float, default=45)
    ap.add_argument('--title', default='Tricky Doors'); ap.add_argument('--exe', default=None)
    ap.add_argument('--vlm', action='store_true'); ap.add_argument('--vlm-model', default='qwen2.5vl:7b')
    ap.add_argument('--vlm-url', default='http://localhost:11434/v1'); ap.set_defaults(f=cmd_autopilot)
    g = sp.add_parser('graph'); g.add_argument('--episode', type=int, required=True); g.set_defaults(f=cmd_graph)
    if not args:
        p.print_help()
        return
    a = p.parse_args(args)
    if a.cmd == "dashboard":
        return a.f(a)
    from evaluation import metrics
    metrics.execute(a, VERSION)


if __name__ == "__main__":
    main()
