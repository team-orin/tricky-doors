"""Çözücülerin doğruluk testleri. Çalıştır: python -m pytest tests/ -q  (veya python tests/test_solvers.py)"""
import random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers import sliding, pipes, lights_out, maze, hanoi, combo_lock


def apply_sliding(board, clicks):
    b = [row[:] for row in board]
    for (r, c) in clicks:
        zr, zc = next((i, j) for i in range(len(b)) for j in range(len(b[0])) if b[i][j] == 0)
        assert abs(zr - r) + abs(zc - c) == 1, "tıklanan hücre boşluğa komşu değil"
        b[zr][zc], b[r][c] = b[r][c], 0
    return b


def test_sliding_8():
    goal = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
    random.seed(1)
    for _ in range(20):
        b = [row[:] for row in goal]
        # rastgele karıştır (geçerli hamlelerle -> çözülebilir)
        for _ in range(60):
            zr, zc = next((i, j) for i in range(3) for j in range(3) if b[i][j] == 0)
            r, c = random.choice([(zr+dr, zc+dc) for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)) if 0 <= zr+dr < 3 and 0 <= zc+dc < 3])
            b[zr][zc], b[r][c] = b[r][c], 0
        clicks = sliding.solve(b)
        assert clicks is not None
        assert apply_sliding(b, clicks) == goal


def test_sliding_15():
    goal = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,0]]
    random.seed(7)
    b = [row[:] for row in goal]
    for _ in range(40):
        zr, zc = next((i, j) for i in range(4) for j in range(4) if b[i][j] == 0)
        r, c = random.choice([(zr+dr, zc+dc) for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)) if 0 <= zr+dr < 4 and 0 <= zc+dc < 4])
        b[zr][zc], b[r][c] = b[r][c], 0
    clicks = sliding.solve(b)
    assert clicks is not None and apply_sliding(b, clicks) == goal


def test_sliding_unsolvable():
    assert sliding.solve([[1,2,3],[4,5,6],[8,7,0]]) is None


def test_pipes():
    # Soldan (0,0) W girişi, sağdan (0,2) E çıkışı. Düz boru hattı: 'I' parçaları 1 kez döndürülerek yatay olur.
    clicks = pipes.solve(['III'], current_rot=[[0,0,0]], open_edges={(0,0,8),(0,2,2)})
    assert clicks == [[1,1,1]] or clicks == [[3,3,3]] or all(k % 2 == 1 for k in clicks[0])
    # 2x2 kapalı halka: dört dirsek
    clicks = pipes.solve(['LL','LL'])
    assert clicks is not None
    # Döndürülmüş hali doğrula: her uç komşuyla eşleşmeli
    grid = ['LL','LL']
    masks = [[pipes.rotate(pipes.BASE_SHAPES[grid[r][c]], clicks[r][c]) for c in range(2)] for r in range(2)]
    assert masks[0][0] & pipes.E and masks[0][1] & pipes.W
    assert masks[0][0] & pipes.S and masks[1][0] & pipes.N
    assert masks[1][1] & pipes.N and masks[1][1] & pipes.W


def test_lights_out():
    random.seed(3)
    R, C = 4, 4
    for _ in range(10):
        state = [[random.randint(0,1) for _ in range(C)] for _ in range(R)]
        presses = lights_out.solve(state)
        if presses is None:
            continue  # bazı 4x4 durumlar çözümsüzdür (5x5'te 1/4'ü) — normal
        s = [row[:] for row in state]
        tog = lights_out.plus_pattern(R, C)
        for (r, c) in presses:
            for (tr, tc) in tog(r, c):
                s[tr][tc] ^= 1
        assert all(v == 0 for row in s for v in row)
    # 3x3 her zaman çözülebilir
    presses = lights_out.solve([[1,1,1],[1,1,1],[1,1,1]])
    assert presses is not None


def test_maze():
    g = ['#######',
         '#S..#.#',
         '#.#.#.#',
         '#.#...#',
         '#.###.#',
         '#....G#',
         '#######']
    p = maze.solve(g, 'step'); assert p is not None and len(p) == 8
    p2 = maze.solve(g, 'slide'); assert p2 is not None


def test_hanoi():
    assert len(hanoi.solve(5)) == 31


def test_combo():
    sols = combo_lock.solve([range(10)]*3, [
        lambda c: sum(c) == 12,
        combo_lock.mastermind_constraint((1,2,3), exact=1, misplaced=0),
        lambda c: c[0] == 2*c[2],
    ])
    assert (6, 3, 3) in sols




def test_agent_on_fake_game():
    """Keşif ajanı simüle oyunu bitirmeli (uçtan uca test)."""
    import subprocess, sys, os
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, os.path.join(here, 'fake_game.py')], capture_output=True, text=True, timeout=600).stdout
    assert 'BİTTİ' in out, out[-500:]


def test_autopilot_hands_free():
    """Otopilot: menüden bölüm açma + popup kapatma + çökme kurtarma + bitirme, insansız."""
    import subprocess, sys, os
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, os.path.join(here, 'fake_autopilot.py')], capture_output=True, text=True, timeout=900).stdout
    assert 'OTOPİLOT BAŞARILI' in out, out[-800:]


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('OK', name)
