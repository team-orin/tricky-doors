"""Comprehensive unit and end-to-end integration tests for Team Orin hybrid models."""
from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from bridge.runner import run
from bridge.schema import CONFIG, validate
from evaluation.live_summary import summarize_file
from interface.device import Device
from models import POLICIES, explorer_policy, lights, lockpick, puzzles, ranker, vlm_agent
from perception import minigame_parsers as MP
from solvers import lights_out, queens
from tests.fake_game import FakeGame


def _draw_lights_board(state, board=(500, 180, 420, 420), size=(1600, 900)):
    """Render a clean synthetic Lights-Out puzzle image with framed tiles."""
    w, h = size
    img = np.full((h, w, 3), 28, dtype=np.uint8)
    x, y, bw, bh = board
    rows, cols = len(state), len(state[0])
    cv2.rectangle(img, (x - 8, y - 8), (x + bw + 8, y + bh + 8), (75, 70, 65), -1)
    cw, ch = bw / cols, bh / rows
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(x + c * cw) + 5, int(y + r * ch) + 5
            x1, y1 = int(x + (c + 1) * cw) - 5, int(y + (r + 1) * ch) - 5
            color = (40, 225, 245) if state[r][c] else (52, 48, 44)
            cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (18, 18, 18), 2)
    return img


def _draw_queens_board(occupied, board=(480, 120, 560, 560), size=(1600, 900)):
    """Render a synthetic 8x8 chessboard with distinct queen pieces on occupied (col, row)."""
    w, h = size
    img = np.full((h, w, 3), 35, dtype=np.uint8)
    x, y, bw, bh = board
    cv2.rectangle(img, (x - 10, y - 10), (x + bw + 10, y + bh + 10), (50, 40, 35), -1)
    cw, ch = bw / 8.0, bh / 8.0
    for r in range(8):
        for c in range(8):
            x0, y0 = int(x + c * cw), int(y + r * ch)
            x1, y1 = int(x + (c + 1) * cw), int(y + (r + 1) * ch)
            tile = (210, 200, 185) if (r + c) % 2 == 0 else (75, 60, 48)
            cv2.rectangle(img, (x0, y0), (x1, y1), tile, -1)
            if (c + 1, r + 1) in occupied:
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                rad = int(min(cw, ch) * 0.28)
                cv2.circle(img, (cx, cy), rad, (20, 30, 210), -1)
                cv2.circle(img, (cx, cy), rad // 2, (230, 220, 40), -1)
    return img


class LightsSimGame(Device):
    """Interactive Lights-Out simulation to test live solving end-to-end."""

    def __init__(self, state, board=(500, 180, 420, 420)):
        self.state = [row[:] for row in state]
        self.board = board
        self.R, self.C = len(state), len(state[0])
        self.toggle = lights_out.plus_pattern(self.R, self.C)

    def screenshot(self):
        return _draw_lights_board(self.state, self.board)

    def tap(self, x, y):
        bx, by, bw, bh = self.board
        if bx <= x < bx + bw and by <= y < by + bh:
            c = int((x - bx) * self.C / bw)
            r = int((y - by) * self.R / bh)
            for tr, tc in self.toggle(r, c):
                self.state[tr][tc] ^= 1

    def solved(self):
        return all(v == 0 for row in self.state for v in row)

    def drag(self, *a, **k): pass
    def wait(self, s=0): pass
    def back(self): pass


class QueensSimGame(Device):
    """Interactive 8-Queens simulation with immovable fixed queens."""

    def __init__(self, occupied, fixed, board=(480, 120, 560, 560)):
        self.occupied = set(occupied)
        self.fixed = dict(fixed)
        self.board = board
        self.selected = None

    def screenshot(self):
        return _draw_queens_board(self.occupied, self.board)

    def tap(self, x, y):
        bx, by, bw, bh = self.board
        if not (bx <= x < bx + bw and by <= y < by + bh):
            self.selected = None
            return
        col = int((x - bx) * 8 / bw) + 1
        row = int((y - by) * 8 / bh) + 1
        pos = (col, row)
        if self.selected is None:
            if pos in self.occupied:
                self.selected = pos
        else:
            src = self.selected
            self.selected = None
            if self.fixed.get(src[0]) == src[1]:
                return  # Fixed queen refuses to move!
            if pos not in self.occupied:
                self.occupied.remove(src)
                self.occupied.add(pos)

    def solved(self):
        if len(self.occupied) != 8:
            return False
        cols = {c for c, _ in self.occupied}
        rows = {r for _, r in self.occupied}
        d1 = {c - r for c, r in self.occupied}
        d2 = {c + r for c, r in self.occupied}
        return len(cols) == 8 and len(rows) == 8 and len(d1) == 8 and len(d2) == 8

    def drag(self, *a, **k): pass
    def wait(self, s=0): pass
    def back(self): pass


class SteamLayoutEscapeGame(Device):
    """Multi-room escape game matching bridge/layout.json's 7-slot Steam inventory bar."""

    def __init__(self):
        self.W, self.H = 1600, 900
        self.scene = "room"
        self.inv = []
        self.selected = None
        self.drawer_open = False
        self.door_unlocked = False
        self.done = False
        self.taps = 0

    def screenshot(self):
        img = np.zeros((self.H, self.W, 3), np.uint8)
        rng = np.random.default_rng({"room": 11, "hall": 22, "exit": 33}[self.scene])
        img[:] = rng.integers(45, 75, 3)
        for _ in range(18):
            x, y = rng.integers(0, self.W), rng.integers(0, 760)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(12, 50)),
                       tuple(int(v) for v in rng.integers(40, 85, 3)), -1)

        if self.scene == "room":
            cv2.rectangle(img, (320, 480), (540, 680), (35, 95, 190), -1)   # drawer
            if self.drawer_open:
                cv2.rectangle(img, (330, 540), (530, 670), (20, 35, 70), -1)
                if "key" not in self.inv:
                    cv2.circle(img, (430, 605), 28, (0, 235, 255), -1)       # golden key
            cv2.rectangle(img, (1120, 210), (1310, 690), (50, 155, 65), -1)  # portal -> hall
        elif self.scene == "hall":
            cv2.rectangle(img, (720, 160), (960, 690), (140, 45, 45), -1)    # locked exit door
            lock_col = (0, 255, 0) if self.door_unlocked else (0, 0, 255)
            cv2.circle(img, (895, 430), 26, lock_col, -1)
            cv2.rectangle(img, (80, 280), (230, 680), (50, 155, 65), -1)     # portal -> room
        elif self.scene == "exit":
            cv2.putText(img, "EPISODE COMPLETE 100%", (340, 450), 1, 4.5, (255, 255, 255), 5)

        # Draw Steam-aligned inventory bar from bridge/layout.json.
        bx, by, bw, bh = CONFIG["inventory_bar"]
        slots = CONFIG["inventory_slots"]
        sw = bw // slots
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (25, 25, 25), -1)
        for i, it in enumerate(self.inv):
            cx = bx + i * sw + sw // 2
            cy = by + bh // 2
            cv2.circle(img, (cx, cy), 26, (0, 235, 255), -1)
            if self.selected == it:
                cv2.circle(img, (cx, cy), 32, (255, 255, 255), 3)
        return img

    def tap(self, x, y):
        self.taps += 1
        bx, by, bw, bh = CONFIG["inventory_bar"]
        slots = CONFIG["inventory_slots"]
        sw = bw // slots
        if bx <= x <= bx + bw and by <= y <= by + bh:
            idx = (x - bx) // sw
            self.selected = self.inv[idx] if 0 <= idx < len(self.inv) else None
            return
        if self.scene == "room":
            if 320 <= x <= 540 and 480 <= y <= 680:
                if self.drawer_open and "key" not in self.inv and abs(x - 430) <= 70 and abs(y - 605) <= 70:
                    self.inv.append("key")
                else:
                    self.drawer_open = True
            elif 1120 <= x <= 1310 and 210 <= y <= 690:
                self.scene = "hall"
        elif self.scene == "hall":
            if 720 <= x <= 960 and 160 <= y <= 690:
                if self.door_unlocked:
                    self.scene = "exit"
                    self.done = True
                elif self.selected == "key":
                    self.door_unlocked = True
                    self.inv.remove("key")
                    self.selected = None
            elif 80 <= x <= 230 and 280 <= y <= 680:
                self.scene = "room"
        self.selected = None

    def drag(self, *a, **k): pass
    def wait(self, s=0): pass
    def back(self): pass


class HybridModelTests(unittest.TestCase):
    def setUp(self):
        explorer_policy.reset_state()
        vlm_agent.reset_state()

    # ---------- 1. Lights-Out visual detector + solver ----------
    def test_lights_detect_and_solve_live(self):
        # Plus pattern centered at (1, 1): single tap solves it!
        sim = LightsSimGame([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        log = io.StringIO()
        run(sim, lambda: None, [("models.lights:decide", lights.decide)], 3, 1, "probe", log, 0)
        self.assertTrue(sim.solved())

    def test_lights_ignores_normal_room_scene(self):
        fg = FakeGame()
        obs = {"id": "neg/0", "size": [1600, 900], "candidates": [[300, 300]]}
        self.assertIsNone(lights.locate(obs, fg.screenshot()))
        self.assertIsNone(lights.decide(obs, fg.screenshot()))

    def test_lights_invalid_frame_returns_none(self):
        obs = {"id": "bad/0", "size": [100, 100], "candidates": []}
        self.assertIsNone(lights.decide(obs, np.zeros((60, 60, 3), dtype=np.uint8)))

    # ---------- 2. Multi-puzzle policy (Queens + Pipes + Sliding) ----------
    def test_queens_detect_and_solve_with_fixed_discovery(self):
        occupied = {(1, 4), (2, 6), (3, 8), (4, 3), (5, 7), (7, 2), (7, 7), (8, 5)}
        fixed = {1: 4, 7: 7}
        sim = QueensSimGame(occupied, fixed)
        log = io.StringIO()
        run(sim, lambda: None, [("models.puzzles:decide", puzzles.decide)], 20, 1, "probe", log, 0)
        self.assertTrue(sim.solved())
        # Fixed queens must remain untouched.
        for c, r in fixed.items():
            self.assertIn((c, r), sim.occupied)

    def test_puzzles_ignores_normal_room_scene(self):
        fg = FakeGame()
        obs = {"id": "qneg/0", "size": [1600, 900], "candidates": [[400, 400]]}
        self.assertIsNone(puzzles.locate_queens(obs, fg.screenshot()))
        self.assertIsNone(puzzles.decide(obs, fg.screenshot()))

    def test_puzzles_registered_pipes(self):
        # 1x3 horizontal pipe puzzle needing rotation.
        board = (500, 300, 300, 100)
        img = np.full((900, 1600, 3), 20, dtype=np.uint8)
        for c in range(3):
            x0 = 500 + c * 100
            # Draw vertical pipe 'I' (connects N-S -> needs 1 tap to become E-W).
            cv2.rectangle(img, (x0 + 40, 300), (x0 + 60, 400), (200, 180, 40), -1)
        cfg = {
            "test_pipes": {
                "type": "pipes",
                "rows": 1,
                "cols": 3,
                "board": list(board),
                "open_edges": [[0, 0, 8], [0, 2, 2]],
                "fp": [10] * 576,
            }
        }
        obs = {"id": "p/0", "episode": 99, "size": [1600, 900], "scene": [hex(10)] * 576}
        with patch.object(puzzles, "_load_episode_minigames", return_value=cfg):
            act = puzzles.decide(obs, img)
        self.assertIsNotNone(act)
        op, xy = validate(act, "p/0", (1600, 900))
        self.assertEqual(op, "tap")
        self.assertEqual(xy, list(MP.cell_center(board, 1, 3, 0, 0)))

    # ---------- 3. Visual Saliency + Novelty Ranker ----------
    def test_ranker_prefers_high_contrast_object_and_avoids_repeat(self):
        img = np.full((900, 1600, 3), 50, dtype=np.uint8)
        # Bright golden object at (600, 400), flat wall at (200, 200).
        cv2.circle(img, (600, 400), 35, (0, 230, 255), -1)
        obs0 = {"id": "r1/0", "size": [1600, 900], "scene": ["0x10"] * 32, "candidates": [[200, 200], [600, 400]]}
        act0 = ranker.decide(obs0, img)
        self.assertEqual(validate(act0, "r1/0", (1600, 900)), ("tap", [600, 400]))

        # Next turn after tapping [600, 400]: novelty penalty switches to [200, 200].
        obs1 = {
            "id": "r1/1",
            "size": [1600, 900],
            "scene": ["0x10"] * 32,
            "candidates": [[200, 200], [600, 400]],
            "previous": {"policy": "models.ranker:decide", "action": act0, "change": 0.0},
        }
        act1 = ranker.decide(obs1, img)
        self.assertEqual(validate(act1, "r1/1", (1600, 900)), ("tap", [200, 200]))

    def test_ranker_blank_frame_returns_none(self):
        obs = {"id": "rblank/0", "size": [1600, 900], "candidates": [[100, 100]]}
        self.assertIsNone(ranker.decide(obs, np.zeros((900, 1600, 3), dtype=np.uint8)))

    # ---------- 4. Stateful Explorer Policy end-to-end ----------
    def test_explorer_policy_solves_escape_room_via_live_bridge(self):
        game = SteamLayoutEscapeGame()
        log = io.StringIO()
        policies = [
            ("models.lights:decide", lights.decide),
            ("models.puzzles:decide", puzzles.decide),
            ("models.explorer_policy:decide", explorer_policy.decide),
        ]
        # Run with full hybrid policy chain; verify it completes the episode cleanly.
        run(game, lambda: None, policies, 90, 1, "probe", log, 0, simulated=True)
        self.assertTrue(game.done, f"Did not solve escape room in 90 steps (scene={game.scene}, inv={game.inv}, door={game.door_unlocked})")

    def test_explorer_policy_abstains_on_blank_and_resets_session(self):
        obs_blank = {"id": "s1/0", "size": [1600, 900], "candidates": [[100, 100]]}
        self.assertIsNone(explorer_policy.decide(obs_blank, np.zeros((900, 1600, 3), dtype=np.uint8)))

        fg = FakeGame()
        img = fg.screenshot()
        a1 = explorer_policy.decide({"id": "sessA/0", "size": [1600, 900], "candidates": [[410, 600]]}, img)
        self.assertIsNotNone(a1)
        a2 = explorer_policy.decide({"id": "sessB/0", "size": [1600, 900], "candidates": [[410, 600]]}, img)
        self.assertEqual(a1["xy"], a2["xy"])

    def test_closeup_modal_and_cursor_ghost_filters(self):
        # Synthetic dimmed close-up modal: dark background + bright framed box.
        img = np.full((900, 1600, 3), 12, dtype=np.uint8)
        cv2.rectangle(img, (320, 90), (1280, 720), (130, 125, 120), -1)
        cv2.rectangle(img, (320, 90), (1280, 720), (220, 220, 220), 4)
        modal = explorer_policy._detect_closeup_box(img)
        self.assertIsNotNone(modal)
        self.assertAlmostEqual(modal[0], 320, delta=15)
        self.assertAlmostEqual(modal[2], 960, delta=20)

        # Moving only a 30x35 cursor sprite must yield near-zero real_change and no diff targets.
        a = img.copy()
        b = img.copy()
        cv2.rectangle(a, (510, 315), (540, 350), (255, 255, 255), -1)
        cv2.rectangle(b, (710, 415), (740, 450), (255, 255, 255), -1)
        rc = explorer_policy._real_change_ratio(a, b, 1600, 900, (500, 300), (700, 400))
        self.assertLess(rc, 0.001)
        self.assertEqual(explorer_policy._diff_targets(a, b, 1600, 900, (500, 300), (700, 400)), [])

    def test_online_affordance_learning_and_graph_persistence(self):
        with TemporaryDirectory() as tmp:
            wpath = Path(tmp) / "weights.json"
            model = ranker.OnlineAffordanceModel(weights_path=wpath)
            x_pos = np.array([1.0, 0.8, 0.9, 0.2, 0.5, -0.1])
            x_neg = np.array([-0.8, -0.9, -0.7, -0.5, -0.6, -0.4])
            before_pos = float(model.predict(x_pos.reshape(1, -1))[0])
            for _ in range(5):
                model.update(x_pos, 1.0, persist=True)
                model.update(x_neg, 0.0, persist=True)
            after_pos = float(model.predict(x_pos.reshape(1, -1))[0])
            self.assertGreater(after_pos, before_pos)
            reloaded = ranker.OnlineAffordanceModel(weights_path=wpath)
            np.testing.assert_allclose(reloaded.w, model.w, atol=1e-5)

            # Persistent Knowledge Graph save/load roundtrip.
            gpath = Path(tmp) / "ep01_graph.json"
            st = explorer_policy.SessionState(session_id="p1", graph_path=gpath)
            node = explorer_policy.SceneNode(
                id="S00", fp=[10] * 16, is_modal=True, untried=[(100, 200)],
                tried=[(300, 400)], parent="S_root", dry_streak=5, paused_at_items=2,
            )
            node.hotspots[(300, 400)] = explorer_policy.HotspotInfo(point=(300, 400), kind="hotspot", tried_items={"item_0"})
            st.scenes["S00"] = node
            explorer_policy._save_graph(st)
            st2 = explorer_policy.SessionState(session_id="p2", graph_path=gpath)
            explorer_policy._load_graph(st2)
            self.assertIn("S00", st2.scenes)
            self.assertEqual(st2.scenes["S00"].tried, [(300, 400)])
            self.assertEqual(st2.scenes["S00"].paused_at_items, 2)
            self.assertIn("item_0", st2.scenes["S00"].hotspots[(300, 400)].tried_items)

    # ---------- 5. Hybrid Gemini VLM Agent (mocked API) ----------
    def test_vlm_agent_abstains_without_key(self):
        fg = FakeGame()
        obs = {"id": "v0/0", "size": [1600, 900], "candidates": [[300, 300]], "simulated": True}
        with patch.object(vlm_agent, "get_api_key", return_value=None):
            self.assertIsNone(vlm_agent.decide(obs, fg.screenshot()))

    def test_vlm_agent_tap_use_item_drag_back_and_loop_guard(self):
        fg = FakeGame()
        img = fg.screenshot()
        base_obs = {
            "id": "vsess/0",
            "size": [1600, 900],
            "scene": ["0x20"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "item_0"}],
            "simulated": True,
        }

        # 1) Tap light switch + record clue from top_text.
        plan_tap = {
            "scene_name": "Dark room",
            "top_text": "The room is dark.",
            "clues_found": ["Flip wall switch"],
            "inventory_names": ["key"],
            "reasoning": "Turn on light switch on right wall.",
            "action_type": "tap",
            "x": 865, "y": 335, "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0,
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_tap):
            act0 = vlm_agent.decide(base_obs, img)
        self.assertEqual(validate(act0, "vsess/0", (1600, 900)), ("tap", [1383, 301]))

        # 2) Loop guard: if (865, 335) had NO EFFECT and Gemini repeats it, retry picks alternative.
        obs1 = dict(base_obs, id="vsess/1", previous={"policy": "models.vlm_agent:decide", "action": act0, "change": 0.0})
        plan_alt = dict(plan_tap, action_type="back", reasoning="Exit closeup")
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=[plan_tap, plan_alt]) as mock_call:
            act1 = vlm_agent.decide(obs1, img)
        self.assertEqual(mock_call.call_count, 2)
        op1, xy1 = validate(act1, "vsess/1", (1600, 900))
        self.assertEqual(op1, "tap")
        self.assertGreater(xy1[0], 1430)

        # 3) Two-step use_item: turn 1 taps slot 0, turn 2 taps target without a second API call.
        obs2 = dict(base_obs, id="vsess/2", previous={"policy": "models.vlm_agent:decide", "action": act1, "change": 0.0})
        plan_use = dict(plan_tap, action_type="use_item", slot=0, x=500, y=500)
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_use) as mock_call:
            act2 = vlm_agent.decide(obs2, img)
            self.assertEqual(validate(act2, "vsess/2", (1600, 900)), ("tap", [512, 840]))
            obs3 = dict(base_obs, id="vsess/3", previous={"policy": "models.vlm_agent:decide", "action": act2, "change": 0.005})
            act3 = vlm_agent.decide(obs3, img)
            self.assertEqual(validate(act3, "vsess/3", (1600, 900)), ("tap", [800, 450]))
            self.assertEqual(mock_call.call_count, 1)

        # 4) Drag action validates cleanly.
        obs4 = dict(base_obs, id="vsess/4", previous={"policy": "models.vlm_agent:decide", "action": act3, "change": 0.0})
        plan_drag = dict(plan_tap, action_type="drag", x=400, y=300, to_x=400, to_y=550)
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_drag):
            act4 = vlm_agent.decide(obs4, img)
        self.assertEqual(validate(act4, "vsess/4", (1600, 900)), ("drag", [640, 270, 640, 494]))

    def test_vlm_agent_blocks_repeated_failed_use_item_and_records_portals(self):
        fg = FakeGame()
        img = fg.screenshot()
        obs_room = {
            "id": "vportal/0",
            "size": [1600, 900],
            "scene": ["0x20"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "item_0"}],
            "simulated": True,
        }
        obs_panel = {
            "id": "vportal/1",
            "size": [1600, 900],
            "scene": ["0xa0"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "item_0"}],
            "simulated": True,
        }

        # 1) Tap (850, 300) in room -> opens panel scene S01, recording portal S00 -> S01.
        plan_open = {
            "scene_name": "dark_room", "top_text": "The room is dark.",
            "clues_found": [], "inventory_names": ["Broom"],
            "reasoning": "Open panel", "action_type": "tap",
            "x": 850, "y": 300, "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0,
        }
        plan_panel = {
            "scene_name": "panel_closeup", "top_text": "Needs cleaning.",
            "clues_found": ["Cobwebs"], "inventory_names": ["Broom"],
            "reasoning": "Back to room", "action_type": "back",
            "x": 926, "y": 945, "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0,
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_open):
            a0 = vlm_agent.decide(obs_room, img)
        obs_panel["previous"] = {"policy": "models.vlm_agent:decide", "action": a0, "change": 0.4}
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_panel):
            a1 = vlm_agent.decide(obs_panel, img)

        # Back in room: verify portal (850,300)->S01 and S01's clue appear in prompt.
        seen_prompts = []
        plan_use_fail = dict(plan_open, action_type="use_item", slot=0, x=410, y=140, reasoning="Try lamp")
        plan_use_nudge = dict(plan_open, action_type="use_item", slot=0, x=430, y=160, reasoning="Retry lamp")
        plan_enter_portal = dict(plan_open, action_type="tap", x=850, y=300, reasoning="Re-enter panel")

        def fake_gemini(key, model, b64, prompt):
            seen_prompts.append(prompt)
            return next(plan_iter)

        obs_room2 = dict(obs_room, id="vportal/2", previous={"policy": "models.vlm_agent:decide", "action": a1, "change": 0.4})
        plan_iter = iter([plan_use_fail])
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=fake_gemini):
            a2 = vlm_agent.decide(obs_room2, img)  # select_slot
            obs_room3 = dict(obs_room, id="vportal/3", previous={"policy": "models.vlm_agent:decide", "action": a2, "change": 0.002})
            a3 = vlm_agent.decide(obs_room3, img)  # use_item on (410, 140)
        self.assertIn("(850,300) -> S01 (panel_closeup)", seen_prompts[-1])
        self.assertIn("Needs cleaning.", seen_prompts[-1])

        # Next turn after use_item failed: nudged retry S0@(430,160) MUST be blocked by loop guard!
        obs_room4 = dict(obs_room, id="vportal/4", previous={"policy": "models.vlm_agent:decide", "action": a3, "change": 0.005})
        plan_iter = iter([plan_use_nudge, plan_enter_portal])
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=fake_gemini):
            a4 = vlm_agent.decide(obs_room4, img)
        self.assertEqual(len(seen_prompts), 3)
        self.assertIn("FAILED ITEM USES", seen_prompts[1])
        self.assertIn("ALREADY FAILED", seen_prompts[2])
        self.assertEqual(validate(a4, "vportal/4", (1600, 900)), ("tap", [1359, 270]))

    def test_vlm_agent_frontier_guard_and_inv_name_lock(self):
        fg = FakeGame()
        img = fg.screenshot()
        obs0 = {
            "id": "vguard/0",
            "size": [1600, 900],
            "scene": ["0x30"] * 32,
            "inventory": [],
            "simulated": True,
        }
        # 1) Pickup card locks item name into inv_names when inventory grows on next step.
        plan_pickup = {
            "scene_name": "room", "top_text": "", "pickup_item_name": "Rope",
            "observed_clues": [], "reasoning": "Collect Rope",
            "action_type": "tap", "x": 500, "y": 450,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_pickup):
            a0 = vlm_agent.decide(obs0, img)
        self.assertEqual(validate(a0, "vguard/0", (1600, 900)), ("tap", [800, 405]))

        # Next turn: inv grew 0->1 -> prompt MUST show locked name 'S0=Rope'!
        obs1 = dict(
            obs0, id="vguard/1",
            inventory=[{"slot": 0, "xy": [512, 840], "item": "item_0"}],
            previous={"policy": "models.vlm_agent:decide", "action": a0, "change": 0.04},
        )
        captured = []
        plan_dead = dict(plan_pickup, pickup_item_name="", x=200, y=300, reasoning="Check spot")
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=lambda k, m, b, p: (captured.append(p), plan_dead)[1]):
            a1 = vlm_agent.decide(obs1, img)
        self.assertIn("S0=Rope", captured[0])

        # 2) If (200,300) fails and Gemini repeats it TWICE, frontier guard overrides to an unexplored SoM marker!
        obs2 = dict(obs1, id="vguard/2", previous={"policy": "models.vlm_agent:decide", "action": a1, "change": 0.0})
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_dead):
            a2 = vlm_agent.decide(obs2, img)
        op2, xy2 = validate(a2, "vguard/2", (1600, 900))
        self.assertEqual(op2, "tap")
        self.assertNotEqual(xy2, a1["xy"])

    def test_vlm_v8_modal_fingerprinting_and_tooltip_inspection(self):
        # 1) Hierarchical model routing keeps Tier-1 Planner vs Tier-2 Fast distinct.
        vlm_agent._MODEL_COOLDOWN.clear()
        self.assertEqual(vlm_agent._active_model_chain("gemini-robotics-er-2-preview")[0][0], "gemini-robotics-er-2-preview")
        self.assertEqual(vlm_agent._active_model_chain("gemini-4-hydrogen")[0][0], "gemini-4-hydrogen")

        # 2) Two distinct framed close-up modals over the SAME dark room must NOT collide into one scene ID.
        st = vlm_agent.VLMSession(session_id="v8fp")
        base_dark = np.full((900, 1600, 3), 12, dtype=np.uint8)
        m1 = base_dark.copy()
        cv2.rectangle(m1, (400, 120), (1200, 700), (180, 170, 160), -1)
        cv2.circle(m1, (650, 410), 110, (40, 60, 220), -1)
        m2 = base_dark.copy()
        cv2.rectangle(m2, (400, 120), (1200, 700), (160, 190, 175), -1)
        cv2.rectangle(m2, (760, 220), (1120, 620), (20, 20, 40), -1)
        box1 = vlm_agent._detect_closeup_box(m1)
        box2 = vlm_agent._detect_closeup_box(m2)
        self.assertIsNotNone(box1)
        self.assertIsNotNone(box2)
        sc1, new1 = vlm_agent._find_or_create_scene(st, {"id": "v8fp/0"}, m1, modal_box=box1)
        sc2, new2 = vlm_agent._find_or_create_scene(st, {"id": "v8fp/1"}, m2, modal_box=box2)
        self.assertTrue(new1)
        self.assertTrue(new2)
        self.assertNotEqual(sc1.id, sc2.id)

        # 3) Live tooltip auto-inspection lifts & drops unverified S0, OCRs exact name, and locks verified_inv.
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        obs0 = {
            "id": "v8inv/0", "size": [1600, 900], "scene": ["0x20"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "item_0"}],
        }
        plan_tap = {
            "scene_name": "room", "top_text": "", "pickup_item_name": "",
            "observed_clues": [], "reasoning": "Explore door",
            "action_type": "tap", "x": 300, "y": 400,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        captured_prompts = []
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_read_tooltip_name", return_value="Ritual knife") as mock_tt, \
             patch.object(vlm_agent, "_call_gemini", side_effect=lambda k, m, b, p, **kw: (captured_prompts.append(p), plan_tap)[1]):
            a0 = vlm_agent.decide(obs0, img)  # Step A: inspect_lift on S0
            self.assertEqual(validate(a0, "v8inv/0", (1600, 900)), ("tap", [512, 840]))
            obs1 = dict(obs0, id="v8inv/1", inventory=[], previous={"policy": "models.vlm_agent:decide", "action": a0, "change": 0.002})
            a1 = vlm_agent.decide(obs1, img)  # Step B: inspect_read drop back to S0
            self.assertEqual(validate(a1, "v8inv/1", (1600, 900)), ("tap", [512, 840]))
            obs2 = dict(obs0, id="v8inv/2", previous={"policy": "models.vlm_agent:decide", "action": a1, "change": 0.002})
            a2 = vlm_agent.decide(obs2, img)  # Step C: OCR tooltip -> verified S0=Ritual knife -> act!
        mock_tt.assert_called_once()
        self.assertEqual(validate(a2, "v8inv/2", (1600, 900)), ("tap", [480, 360]))
        self.assertIn("S0=Ritual knife [verified]", captured_prompts[0])

    def test_vlm_v89_lenient_json_animation_match_and_inspectable_slot(self):
        # 1) Lenient JSON parser handles markdown fences, missing closing brace, and trailing prose.
        self.assertEqual(vlm_agent._parse_json_lenient('```json\n{"action_type": "tap", "x": 100}\n```')["x"], 100)
        self.assertEqual(vlm_agent._parse_json_lenient('{"action_type": "tap", "x": 200, "y": 300')["y"], 300)
        self.assertEqual(vlm_agent._parse_json_lenient('{"action_type": "back"} extra text here')["action_type"], "back")

        # 2) Animation-tolerant _scenes_match accepts mild outdoor cloud/sway shift (high corr)
        #    while rejecting structurally different scenes.
        rng = np.random.default_rng(7)
        base = rng.integers(30, 210, size=576).astype(np.int32)
        swayed = np.clip(base + rng.integers(-12, 13, size=576), 0, 255)
        swayed[:110] = np.clip(swayed[:110] + 28, 0, 255)  # drifting sky strip
        different = rng.integers(30, 210, size=576).astype(np.int32)
        ok_sway, _ = vlm_agent._scenes_match(base.tolist(), swayed.tolist())
        ok_diff, _ = vlm_agent._scenes_match(base.tolist(), different.tolist())
        self.assertTrue(ok_sway)
        self.assertFalse(ok_diff)

        # 3) Inspectable (+) inventory item opening a close-up modal is marked inspected so it never loops.
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        obs0 = {
            "id": "v8plus/0", "size": [1600, 900], "scene": ["0x10"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "item_0"}],
        }
        obs_modal = {
            "id": "v8plus/1", "size": [1600, 900], "scene": ["0x90"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "item_0"}],
        }
        plan_back = {
            "scene_name": "Recipe", "top_text": "Potion recipe", "pickup_item_name": "",
            "observed_clues": ["recipe"], "reasoning": "Done reading",
            "action_type": "back", "x": 926, "y": 945,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        plan_room = dict(plan_back, scene_name="Room", action_type="tap", x=300, y=400, reasoning="Explore")
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_scan_closeup_frontier"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=[{"item_name": "Hook"}, plan_back, plan_room]) as mock_api:
            a0 = vlm_agent.decide(obs0, img)  # inspect_lift taps S0 -> opens (+) modal
            self.assertEqual(validate(a0, "v8plus/0", (1600, 900)), ("tap", [512, 840]))
            obs_modal["previous"] = {"policy": "models.vlm_agent:decide", "action": a0, "change": 0.4}
            a1 = vlm_agent.decide(obs_modal, img)  # reads tooltip "Hook (+)" then backs out
            obs2 = dict(obs0, id="v8plus/2", previous={"policy": "models.vlm_agent:decide", "action": a1, "change": 0.4})
            a2 = vlm_agent.decide(obs2, img)  # MUST NOT re-tap S0; proceeds to explore room!
        self.assertEqual(mock_api.call_count, 3)
        self.assertEqual(vlm_agent._SESSION.verified_inv.get(0), "Hook (+)")
        self.assertEqual(validate(a2, "v8plus/2", (1600, 900)), ("tap", [480, 360]))

    def test_vlm_v90_portal_superseding_hash_invalidation_and_combine_guard(self):
        # 1) Portal superseding: when a locked close-up portal (S02) opens into a full Room (S25)
        #    at the same coordinates, S02 is removed and S25 is NEVER blocked as exhausted.
        st = vlm_agent.VLMSession(session_id="v90p")
        s00 = vlm_agent.VLMScene(id="S00", fp=[10] * 32, name="Hut", is_modal=False)
        s02 = vlm_agent.VLMScene(id="S02", fp=[20] * 32, name="Locked hatch", is_modal=True, exhausted_at_inv=3, visits=3)
        s25 = vlm_agent.VLMScene(
            id="S25", fp=[30] * 32, name="Forest", is_modal=False,
            frontier=[("Well", 850, 750), ("Owls", 780, 220)],
        )
        st.scenes = {"S00": s00, "S02": s02, "S25": s25}
        st.confirmed_inv_count = 3
        vlm_agent._record_portal(s00, "S02", (510, 650))
        self.assertIsNotNone(vlm_agent._blocked_exhausted_portal(st, s00, 510, 650))
        vlm_agent._record_portal(s00, "S25", (512, 648))
        self.assertNotIn("S02", s00.portals)
        self.assertIn("S25", s00.portals)
        self.assertIsNone(vlm_agent._blocked_exhausted_portal(st, s00, 510, 650))
        self.assertEqual(vlm_agent._scene_unexplored_count(s25), 2)

        # 2) Hash-change inventory invalidation: if slot S0's perceptual hash changes after a shift/transform,
        #    VLM automatically clears its stale verified name and re-inspects the ground-truth tooltip.
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        obs0 = {
            "id": "v90h/0", "size": [1600, 900], "scene": ["0x20"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "hash_old"}],
        }
        obs_shifted = {
            "id": "v90h/1", "size": [1600, 900], "scene": ["0x20"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "hash_new"}],
        }
        plan_tap = {
            "scene_name": "room", "top_text": "", "pickup_item_name": "",
            "observed_clues": [], "reasoning": "Explore",
            "action_type": "tap", "x": 300, "y": 400,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_tap):
            st_h = vlm_agent._get_session(obs0)
            st_h.verified_inv[0] = "Rusty knife"
            st_h.inv_names[0] = "Rusty knife"
            st_h.slot_hashes[0] = "hash_old"
            st_h.inspected_slots.add(0)
            a0 = vlm_agent.decide(obs0, img)  # Same hash -> does NOT re-inspect, taps (300,400)
            self.assertEqual(validate(a0, "v90h/0", (1600, 900)), ("tap", [480, 360]))
            obs_shifted["previous"] = {"policy": "models.vlm_agent:decide", "action": a0, "change": 0.0}
            a1 = vlm_agent.decide(obs_shifted, img)  # Hash changed -> MUST trigger inspect_lift on S0!
            self.assertEqual(validate(a1, "v90h/1", (1600, 900)), ("tap", [512, 840]))
            self.assertNotIn(0, st_h.verified_inv)

        # 3) Failed combine_items records (0,1) in dead_combines and blocks immediate repeat.
        vlm_agent.reset_state()
        obs_c0 = {
            "id": "v90c/0", "size": [1600, 900], "scene": ["0x20"] * 32, "simulated": True,
            "inventory": [
                {"slot": 0, "xy": [512, 840], "item": "h0"},
                {"slot": 1, "xy": [592, 840], "item": "h1"},
            ],
        }
        plan_comb = dict(plan_tap, action_type="combine_items", slot=0, slot2=1, reasoning="Try combine")
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=[plan_comb, plan_comb, plan_tap]) as mock_c:
            c0 = vlm_agent.decide(obs_c0, img)  # select_slot S0
            obs_c1 = dict(obs_c0, id="v90c/1", previous={"policy": "models.vlm_agent:decide", "action": c0, "change": 0.0})
            c1 = vlm_agent.decide(obs_c1, img)  # combine_items S1
            obs_c2 = dict(obs_c0, id="v90c/2", previous={"policy": "models.vlm_agent:decide", "action": c1, "change": 0.0})
            c2 = vlm_agent.decide(obs_c2, img)  # dead combine blocked -> retries and gets plan_tap!
        self.assertEqual(mock_c.call_count, 3)
        self.assertEqual(validate(c2, "v90c/2", (1600, 900)), ("tap", [480, 360]))

    def test_lockpick_detect_and_solve_online_sequence(self):
        # Synthetic 5-pin spring-and-brass pin-tumbler lockpick environment with secret binding order.
        def render_lock(lifted_set, active_hud=True):
            img = np.full((900, 1600, 3), 65, dtype=np.uint8)
            centers = [200 + i * 120 for i in range(5)]
            for idx, cx in enumerate(centers):
                # Dark vertical channel housing
                cv2.rectangle(img, (cx - 42, 40), (cx + 42, 520), (22, 22, 22), -1)
                up = idx in lifted_set
                # Coiled metallic spring lines
                spr_y0, spr_y1 = (55, 185) if up else (55, 315)
                step = 10 if up else 18
                for y in range(spr_y0, spr_y1, step):
                    cv2.line(img, (cx - 26, y), (cx + 26, y + 4), (210, 220, 230), 4)
                    cv2.line(img, (cx - 26, y + 6), (cx + 26, y + 9), (30, 35, 40), 3)
                # Gray tumbler + warm brass bottom tip
                body_y0 = 190 if up else 320
                cv2.rectangle(img, (cx - 24, body_y0), (cx + 24, body_y0 + 75), (90, 95, 100), -1)
                cv2.rectangle(img, (cx - 24, body_y0 + 75), (cx + 24, body_y0 + 185), (45, 155, 200), -1)
            if active_hud:
                # Active minigame flanking blue circular buttons ('|<' and '?')
                cv2.circle(img, (550, 845), 30, (210, 160, 40), -1)
                cv2.circle(img, (1050, 845), 30, (210, 160, 40), -1)
            return img, centers

        img0, centers = render_lock(set(), active_hud=True)
        lay = lockpick.locate_lockpick(img0, require_active_hud=True)
        self.assertIsNotNone(lay)
        self.assertEqual(len(lay.centers), 5)
        self.assertIsNone(lockpick.locate_lockpick(render_lock(set(), active_hud=False)[0], require_active_hud=True))
        self.assertIsNone(lockpick.locate_lockpick(FakeGame().screenshot(), require_active_hud=True))

        # Solve an unknown binding order [3, 0, 4, 1, 2] purely from online visual lifted/reset feedback!
        secret = [3, 0, 4, 1, 2]
        lockpick.reset_state()
        lifted: set = set()
        progress = 0
        prev_rec = None
        for step in range(45):
            frame, _ = render_lock(lifted, active_hud=True)
            obs = {"id": f"lp/{step}", "size": [1600, 900], "scene": ["0xaa"] * 32, "previous": prev_rec}
            act = lockpick.decide(obs, frame)
            self.assertIsNotNone(act)
            op, args = validate(act, f"lp/{step}", (1600, 900))
            self.assertEqual(op, "tap")
            hit_pin = min(range(5), key=lambda i: abs(args[0] - centers[i]))
            if hit_pin == secret[progress]:
                lifted.add(hit_pin)
                progress += 1
                ch = 0.04
            else:
                lifted.clear()
                progress = 0
                ch = 0.03
            prev_rec = {"policy": "models.lockpick:decide", "action": act, "change": ch}
            if progress == 5:
                break
        self.assertEqual(progress, 5, "Lockpick online solver must discover any 5-pin binding order")

    def test_vlm_v10_visual_clue_memory_retrieval(self):
        """V10.0 POMDP cross-scene clue memory: saves compact clue JPEG and attaches it on puzzle panels."""
        img = np.full((900, 1600, 3), 40, dtype=np.uint8)
        cv2.rectangle(img, (460, 130), (1140, 660), (200, 200, 200), 3)
        snap = vlm_agent._encode_clue_snapshot(img, modal_box=(460, 130, 680, 530))
        self.assertTrue(len(snap) > 200)

        sc_clue = vlm_agent.VLMScene(
            id="S06", fp=[10] * 32, name="monitor wall", is_modal=True,
            clues=["The screens are lit in a strange order."], clue_b64=snap,
        )
        sc_puz = vlm_agent.VLMScene(
            id="S09", fp=[20] * 32, name="puzzle panel", is_modal=True,
            clues=["Solve the puzzle"],
        )
        self.assertTrue(vlm_agent._is_clue_display_scene(sc_clue, "The screens are lit in a strange order.", []))
        self.assertFalse(vlm_agent._is_clue_display_scene(sc_puz, "Solve the puzzle", []))
        self.assertTrue(vlm_agent._is_puzzle_or_code_scene(sc_puz, img))

        with TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "v10_mem.json"
            st = vlm_agent.VLMSession(session_id="v10", memory_path=mpath)
            st.scenes["S06"] = sc_clue
            st.scenes["S09"] = sc_puz
            vlm_agent._save_memory(st)

            st2 = vlm_agent.VLMSession(session_id="v10b", memory_path=mpath)
            vlm_agent._load_memory(st2)
            self.assertEqual(st2.scenes["S06"].clue_b64, snap)
            picked = vlm_agent._select_clue_snapshots(st2, st2.scenes["S09"], max_n=2)
            self.assertEqual([s.id for s in picked], ["S06"])
            obs_p = {"id": "v10b/0", "size": [1600, 900], "inventory": []}
            pr = vlm_agent._build_user_prompt(
                st2, obs_p, st2.scenes["S09"], [], True,
                attached_clues=[(3, "S06 (monitor wall): The screens are lit in a strange order.")],
            )
            self.assertIn("VISUAL CLUE MEMORY ATTACHED", pr)
            self.assertIn("Image #3: S06 (monitor wall)", pr)

    def test_sliding_auto_detect_and_solve_astar(self):
        """Automatic 3x3 sliding-tile CV detector + exact A* solver with zero templates or API calls."""
        # Build a rich colorful 450x450 source picture so LAB border matching uniquely identifies all 8 tiles.
        pic = np.zeros((450, 450, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:450, 0:450]
        pic[:, :, 0] = np.clip((xx * 0.55 + np.sin(yy / 28.0) * 45 + 30), 0, 255).astype(np.uint8)
        pic[:, :, 1] = np.clip((yy * 0.55 + np.cos(xx / 31.0) * 45 + 25), 0, 255).astype(np.uint8)
        pic[:, :, 2] = np.clip(((450 - xx) * 0.45 + yy * 0.25), 0, 255).astype(np.uint8)
        cv2.circle(pic, (165, 175), 95, (30, 220, 240), -1)
        cv2.rectangle(pic, (230, 80), (410, 290), (210, 60, 140), 12)
        cv2.line(pic, (20, 380), (430, 60), (240, 240, 40), 14)

        tiles = {}
        for r in range(3):
            for c in range(3):
                val = r * 3 + c + 1
                if val < 9:
                    tiles[val] = pic[r * 150:(r + 1) * 150, c * 150:(c + 1) * 150].copy()

        bx, by, bw, bh = 575, 165, 450, 450

        def render_sliding(grid):
            frame = np.full((900, 1600, 3), 24, dtype=np.uint8)
            cv2.rectangle(frame, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4), (210, 210, 210), 4)
            for r in range(3):
                for c in range(3):
                    x0, y0 = bx + c * 150, by + r * 150
                    v = grid[r][c]
                    if v == 0:
                        frame[y0:y0 + 150, x0:x0 + 150] = (18, 18, 22)
                    else:
                        frame[y0:y0 + 150, x0:x0 + 150] = tiles[v]
                    cv2.rectangle(frame, (x0, y0), (x0 + 150, y0 + 150), (12, 12, 12), 4)
            # Active 'Solve the puzzle' flanking cyan HUD buttons
            cv2.circle(frame, (556, 850), 34, (220, 180, 40), -1)
            cv2.circle(frame, (1044, 850), 34, (220, 180, 40), -1)
            return frame

        # Scramble by 4 valid moves from solved goal [[1,2,3],[4,5,6],[7,8,0]]
        grid = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
        for mr, mc in ((2, 1), (1, 1), (1, 2), (0, 2)):
            zr, zc = next((r, c) for r in range(3) for c in range(3) if grid[r][c] == 0)
            grid[zr][zc], grid[mr][mc] = grid[mr][mc], grid[zr][zc]

        # Must reject a uniform 3x3 LED keypad (no empty recessed slot)
        keypad = np.full((900, 1600, 3), 24, dtype=np.uint8)
        cv2.rectangle(keypad, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4), (160, 130, 80), 4)
        for r in range(3):
            for c in range(3):
                x0, y0 = bx + c * 150, by + r * 150
                cv2.rectangle(keypad, (x0 + 8, y0 + 8), (x0 + 142, y0 + 142), (70, 110, 140), -1)
                cv2.rectangle(keypad, (x0 + 8, y0 + 8), (x0 + 142, y0 + 142), (30, 180, 220), 6)
                cv2.circle(keypad, (x0 + 75, y0 + 75), 14, (60, 220, 90), -1)
        cv2.circle(keypad, (556, 850), 34, (220, 180, 40), -1)
        cv2.circle(keypad, (1044, 850), 34, (220, 180, 40), -1)
        self.assertIsNone(puzzles.locate_sliding({"id": "kp/0"}, keypad))

        prev = None
        for step in range(10):
            if grid == [[1, 2, 3], [4, 5, 6], [7, 8, 0]]:
                break
            frame = render_sliding(grid)
            obs = {"id": f"sl/{step}", "size": [1600, 900], "scene": ["0x22"] * 32, "previous": prev}
            act = puzzles.decide(obs, frame)
            self.assertIsNotNone(act)
            op, xy = validate(act, f"sl/{step}", (1600, 900))
            self.assertEqual(op, "tap")
            tc = max(0, min(2, (xy[0] - bx) // 150))
            tr = max(0, min(2, (xy[1] - by) // 150))
            zr, zc = next((r, c) for r in range(3) for c in range(3) if grid[r][c] == 0)
            self.assertEqual(abs(tr - zr) + abs(tc - zc), 1, "Sliding move must tap neighbor of empty slot")
            grid[zr][zc], grid[tr][tc] = grid[tr][tc], grid[zr][zc]
            prev = {"policy": "models.puzzles:decide", "action": act, "change": 0.05}
        self.assertEqual(grid, [[1, 2, 3], [4, 5, 6], [7, 8, 0]], "Auto sliding-tile A* must solve 3x3 puzzle cleanly")

    def test_vlm_v109_cursor_invariant_and_unscanned_tool_guard(self):
        """V10.9: rejected use_item keeping S0 empty while S1 stays occupied NEVER shifts verified_inv,
        and an unscanned room NEVER enters TOOL mode claiming all objects were explored."""
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        inv_full = [
            {"slot": 0, "xy": [512, 840], "item": "h0"},
            {"slot": 1, "xy": [592, 840], "item": "h1"},
        ]
        # After picking up S0 (still stuck on cursor after rejection): slot 0 is missing while slot 1 remains!
        inv_still_held = [
            {"slot": 1, "xy": [592, 840], "item": "h1"},
        ]
        plan_use = {
            "scene_name": "Hall", "top_text": "", "pickup_item_name": "",
            "observed_clues": [], "reasoning": "Try S0",
            "action_type": "use_item", "x": 400, "y": 400,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        plan_tap = dict(plan_use, action_type="tap", reasoning="Explore")
        captured_prompts = []

        def fake_call(api_key, model, b64, prompt, **kw):
            captured_prompts.append(prompt)
            return plan_use if len(captured_prompts) == 1 else plan_tap

        obs0 = {"id": "v109/0", "size": [1600, 900], "scene": ["0x30"] * 32, "inventory": inv_full}
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=fake_call):
            st = vlm_agent._get_session(obs0)
            st.verified_inv = {0: "Screwdriver", 1: "Flashlight (+)"}
            st.inv_names = dict(st.verified_inv)
            st.inspected_slots = {0, 1}
            st.slot_hashes = {0: "h0", 1: "h1"}

            # Unscanned room (frontier_scanned=False) MUST NOT enter TOOL mode!
            a0 = vlm_agent.decide(obs0, img)  # selects S0
            self.assertEqual(validate(a0, "v109/0", (1600, 900)), ("tap", [512, 840]))
            self.assertNotIn("TOOL-MATCHING PHASE", captured_prompts[0])

            obs1 = dict(obs0, id="v109/1", inventory=inv_still_held,
                        previous={"policy": "models.vlm_agent:decide", "action": a0, "change": 0.002})
            a1 = vlm_agent.decide(obs1, img)  # step 2: taps world target (400, 400)
            self.assertEqual(validate(a1, "v109/1", (1600, 900)), ("tap", [640, 360]))

            # Simulate cursor visual diff (change=0.05) while S0 stays missing and S1 stays occupied!
            img_diff = img.copy()
            img_diff[300:460, 560:720] = 240
            obs2 = dict(obs0, id="v109/2", inventory=inv_still_held,
                        previous={"policy": "models.vlm_agent:decide", "action": a1, "change": 0.05})
            a2 = vlm_agent.decide(obs2, img_diff)  # MUST NOT shift S1->S0; MUST auto-drop back to S0!
            self.assertEqual(validate(a2, "v109/2", (1600, 900)), ("tap", [512, 840]))
            self.assertEqual(st.verified_inv.get(0), "Screwdriver")
            self.assertEqual(st.verified_inv.get(1), "Flashlight (+)")

    def test_v110_local_ocr_tooltip_and_zero_api_heal(self):
        """V11.0: Local WinRT OCR cleans diacritics, reads synthetic tooltips/banners,
        and performs 0-API rejection self-healing + prompt injection in vlm_agent."""
        import sys
        from perception import ocr
        self.assertEqual(ocr.clean_ocr_text("This item is of any üşe!"), "This item is of any use!")

        # Build a synthetic dark-slate tooltip + top narration frame (1600x900)
        frame = np.full((900, 1600, 3), 24, dtype=np.uint8)
        cv2.rectangle(frame, (700, 710), (960, 770), (53, 45, 38), -1)
        cv2.putText(frame, "Screwdriver", (720, 752), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(frame, "The room is dark.", (620, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (245, 245, 245), 2, cv2.LINE_AA)
        if sys.platform == "win32":
            self.assertEqual(ocr.read_tooltip(frame), "Screwdriver")
            self.assertEqual(ocr.read_top_narration(frame), "The room is dark.")

        # 0-API rejection self-healing in vlm_agent: drops stuck item WITHOUT calling _call_gemini!
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        obs_heal = {
            "id": "v110/0", "size": [1600, 900], "scene": ["0x40"] * 32,
            "inventory": [{"slot": 1, "xy": [592, 840], "item": "h1"}],
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_read_local_top_narration", return_value="This item is unlikely to be of any use in this situation."), \
             patch.object(vlm_agent, "_call_gemini") as mock_api:
            st = vlm_agent._get_session(obs_heal)
            st.confirmed_inv_count = 2
            st.verified_inv = {0: "Hammer", 1: "Cloth"}
            st.inv_names = dict(st.verified_inv)
            st.inspected_slots = {0, 1}
            act = vlm_agent.decide(obs_heal, img)
            self.assertEqual(validate(act, "v110/0", (1600, 900)), ("tap", [512, 840]))
            mock_api.assert_not_called()

    def test_v111_anytime_visual_fallback_and_puzzle_wait_guard(self):
        """V11.1: On transient 503 outage, normal rooms seamlessly use 0-API 6-feature visual
        affordance ranking inside VLMSession, while active 'Solve the puzzle' panels strictly wait."""
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        obs_room = {"id": "v111/0", "size": [1600, 900], "scene": ["0x50"] * 32, "inventory": []}
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=RuntimeError("All Gemini models failed: HTTP Error 503")):
            a0 = vlm_agent.decide(obs_room, img)
            op0, xy0 = validate(a0, "v111/0", (1600, 900))
            self.assertEqual(op0, "tap")
            self.assertGreater(vlm_agent._CLOUD_BACKOFF_UNTIL, 0.0)

        # Inside an active 'Solve the puzzle' HUD, transient 503 MUST strictly wait (never random-tap puzzle!)
        puz_img = np.full((900, 1600, 3), 24, dtype=np.uint8)
        cv2.circle(puz_img, (556, 850), 34, (220, 180, 40), -1)
        cv2.circle(puz_img, (1044, 850), 34, (220, 180, 40), -1)
        vlm_agent.reset_state()
        obs_puz = {"id": "v111p/0", "size": [1600, 900], "scene": ["0x60"] * 32, "inventory": []}
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_call_gemini", side_effect=RuntimeError("All Gemini models failed: HTTP Error 503")):
            ap = vlm_agent.decide(obs_puz, puz_img)
            self.assertEqual(ap, {"id": "v111p/0", "op": "wait"})

    def test_v112_symbolic_ontology_tool_match_zero_api(self):
        """V11.2: 0-API Symbolic Commonsense Tool Ontology matches OCR clues to verified tools
        and navigates 2-hop portals (S00 -> S02 -> S03) during cloud VLM outages."""
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        st = vlm_agent.VLMSession(session_id="v112")
        s00 = vlm_agent.VLMScene(id="S00", fp=[10] * 32, name="Hall", is_modal=False, portals={"S02": [(570, 560)]})
        s02 = vlm_agent.VLMScene(id="S02", fp=[20] * 32, name="Cannon", is_modal=True, portals={"S03": [(450, 360)]})
        s03 = vlm_agent.VLMScene(
            id="S03", fp=[30] * 32, name="Bracket", is_modal=True,
            clues=["With diligent effort, these screws can be removed."],
        )
        st.scenes = {"S00": s00, "S02": s02, "S03": s03}
        st.verified_inv = {0: "Screwdriver", 1: "Flashlight (+)"}
        st.inv_names = dict(st.verified_inv)
        inv = [
            {"slot": 0, "xy": [512, 840], "item": "h0"},
            {"slot": 1, "xy": [592, 840], "item": "h1"},
        ]
        obs = {"id": "v112/0", "size": [1600, 900], "scene": ["0x10"] * 32, "inventory": inv}

        # 2-hop nav from S00 -> S02 toward S03 (screws -> Screwdriver)
        act_nav = vlm_agent._decide_local_visual_fallback(
            st, obs, img, s00, [], False, None, 1600, 900, False,
        )
        op_n, xy_n = validate(act_nav, "v112/0", (1600, 900))
        self.assertEqual(op_n, "tap")
        self.assertAlmostEqual(xy_n[0], 911, delta=5)

        # Direct use_item S0 (Screwdriver) inside S03 modal
        act_use = vlm_agent._decide_local_visual_fallback(
            st, obs, img, s03, [], True, (500, 150, 600, 500), 1600, 900, False,
        )
        self.assertEqual(validate(act_use, "v112/0", (1600, 900)), ("tap", [512, 840]))
        self.assertIsNotNone(st.pending_step2)
        self.assertEqual(st.pending_step2["kind"], "use_item")
        self.assertEqual(st.pending_step2["slot"], 0)

        # V11.5: Stemmed lexical missing-part match ('handles' <-> 'Handles') + no substring false match ('cord' vs 'record')
        st.verified_inv = {0: "Scalpel", 1: "Handles"}
        st.inv_names = dict(st.verified_inv)
        s_rec = vlm_agent.VLMScene(id="S10", fp=[40] * 32, clues=["This is a patient record."])
        s_hnd = vlm_agent.VLMScene(id="S13", fp=[50] * 32, clues=["There are not enough handles on the compartment door."])
        self.assertIsNone(vlm_agent._symbolic_tool_match(st, s_rec, {0, 1}))
        self.assertEqual(vlm_agent._symbolic_tool_match(st, s_hnd, {0, 1}), (1, "Handles"))

    def test_v117_active_puzzle_scene_lock_and_lockpick_wood_reject(self):
        """V11.7: Active 'Solve the puzzle' state changes lock onto the SAME scene node
        (monotonic active_puzzle_steps, zero duplicate scenes) and lockpick rejects warm wood."""
        vlm_agent.reset_state()
        puz1 = np.full((900, 1600, 3), 24, dtype=np.uint8)
        cv2.circle(puz1, (556, 850), 34, (220, 180, 40), -1)
        cv2.circle(puz1, (1044, 850), 34, (220, 180, 40), -1)
        puz2 = puz1.copy()
        puz2[100:400, 200:500] = (90, 140, 200)  # big board visual shift on slider tap

        plan_tap = {
            "scene_name": "Slider Puzzle", "top_text": "Solve the puzzle", "pickup_item_name": "",
            "observed_clues": [], "reasoning": "Adjust slider",
            "action_type": "tap", "x": 300, "y": 520,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        obs0 = {"id": "v117/0", "size": [1600, 900], "scene": ["0x10"] * 32, "inventory": []}
        obs1 = {"id": "v117/1", "size": [1600, 900], "scene": ["0x90"] * 32, "inventory": []}
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_tap):
            a0 = vlm_agent.decide(obs0, puz1)
            obs1["previous"] = {"policy": "models.vlm_agent:decide", "action": a0, "change": 0.15}
            a1 = vlm_agent.decide(obs1, puz2)
            st = vlm_agent._SESSION
            self.assertEqual(len(st.scenes), 1, "Active puzzle slider move must NOT spawn duplicate scene!")
            self.assertEqual(st.active_puzzle_steps, 2, "active_puzzle_steps must advance monotonically")
            self.assertEqual(validate(a1, "v117/1", (1600, 900))[0], "tap")

    def test_v118_symbolic_combine_and_grounded_room_tool_match(self):
        """V11.8: 0-API (+) item-assembly commonsense matcher + clue-grounded non-modal target selection
        + stopword guard (no false 'ritual' loop)."""
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        st = vlm_agent.VLMSession(session_id="v118")
        s00 = vlm_agent.VLMScene(id="S00", fp=[10] * 32, name="Clearing", is_modal=False)
        s02 = vlm_agent.VLMScene(id="S02", fp=[20] * 32, name="Axe blade (+) assembly", is_modal=True)
        s04 = vlm_agent.VLMScene(
            id="S04", fp=[30] * 32, name="Riverbank Ritual Site", is_modal=False,
            clues=[
                "Is it some kind of ritual place?",
                "It looks like the base of this tree was eroded by beavers.",
            ],
            frontier=[
                ("ritual altar", 550, 450),
                ("large tree trunk", 160, 400),
                ("rock", 500, 720),
            ],
        )
        st.scenes = {"S00": s00, "S02": s02, "S04": s04}
        st.verified_inv = {0: "Ritual knife", 4: "Axe blade (+)", 6: "Handle"}
        st.inv_names = dict(st.verified_inv)
        inv = [
            {"slot": 0, "xy": [512, 840], "item": "h0"},
            {"slot": 4, "xy": [832, 840], "item": "h4"},
            {"slot": 6, "xy": [992, 840], "item": "h6"},
        ]
        obs = {"id": "v118/0", "size": [1600, 900], "scene": ["0x10"] * 32, "inventory": inv}

        # 1) Stopword guard: 'ritual place' must NOT trigger 'Ritual knife' match!
        self.assertIsNone(vlm_agent._symbolic_tool_match(st, s04, {0, 4, 6}))

        # 2) 0-API (+) assembly from room S00: opens S4 ('Axe blade (+)') for S6 ('Handle')
        a_open = vlm_agent._decide_local_visual_fallback(
            st, obs, img, s00, [], False, None, 1600, 900, False,
        )
        self.assertEqual(validate(a_open, "v118/0", (1600, 900)), ("tap", [832, 840]))

        # 3) Inside S02 ('Axe blade (+) assembly'): selects S6 ('Handle') with pending_step2 targeting center!
        a_asm = vlm_agent._decide_local_visual_fallback(
            st, obs, img, s02, [], True, None, 1600, 900, False,
        )
        self.assertEqual(validate(a_asm, "v118/0", (1600, 900)), ("tap", [992, 840]))
        self.assertIsNotNone(st.pending_step2)
        self.assertEqual(st.pending_step2["slot"], 6)
        self.assertEqual(st.pending_step2["combine_pair"], (4, 6))

        # 4) Once assembled into 'Axe', clue-grounded Step 0a in non-modal S04 targets 'large tree trunk (160,400)'
        #    rather than 'ritual altar (550,450)'!
        st.pending_step2 = None
        st.verified_inv = {0: "Ritual knife", 4: "Axe"}
        st.inv_names = dict(st.verified_inv)
        inv_axe = [
            {"slot": 0, "xy": [512, 840], "item": "h0"},
            {"slot": 4, "xy": [832, 840], "item": "h4a"},
        ]
        obs_axe = {"id": "v118/1", "size": [1600, 900], "scene": ["0x30"] * 32, "inventory": inv_axe}
        a_chop = vlm_agent._decide_local_visual_fallback(
            st, obs_axe, img, s04, s04.frontier, False, None, 1600, 900, False,
        )
        self.assertEqual(validate(a_chop, "v118/1", (1600, 900)), ("tap", [832, 840]))
        self.assertEqual(st.pending_step2["norm_pt"], (160, 400))

    def test_v119_minigame_hud_rejects_hint_lightbulb_and_detects_bar_scroll(self):
        """V11.9: _has_active_minigame_hud rejects normal rooms displaying the cyan Hint Lightbulb
        (even with blue inventory items!), and Step 2a catches 7->8+ inventory bar scrolls."""
        # 1) Normal room with cyan blue objects near slots S0/S6 AND cyan Hint Lightbulb -> MUST be False!
        room = np.full((900, 1600, 3), 24, dtype=np.uint8)
        cv2.circle(room, (556, 850), 34, (220, 180, 40), -1)  # blue scroll arrow / item at left
        cv2.circle(room, (1044, 850), 34, (220, 180, 40), -1)  # blue water lily at right
        cv2.circle(room, (1308, 850), 34, (220, 180, 40), -1)  # cyan Hint Lightbulb -> normal room!
        self.assertFalse(lockpick._has_active_minigame_hud(room))
        # Without Hint Lightbulb (replaced by gray Skip '>|' in 'Solve the puzzle') -> MUST be True!
        puz = room.copy()
        cv2.circle(puz, (1308, 850), 40, (90, 90, 90), -1)
        self.assertTrue(lockpick._has_active_minigame_hud(puz))

        # 2) Inventory bar scroll (all hashes shifted left by 1) MUST invalidate verified_inv, NOT treat as jitter!
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        inv_scrolled = [
            {"slot": 0, "xy": [512, 840], "item": "h1"},
            {"slot": 1, "xy": [592, 840], "item": "h2"},
            {"slot": 2, "xy": [672, 840], "item": "h3_new"},
        ]
        obs_sc = {"id": "v119/0", "size": [1600, 900], "scene": ["0x10"] * 32, "inventory": inv_scrolled}
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_call_gemini") as mock_api:
            st = vlm_agent._get_session(obs_sc)
            st.confirmed_inv_count = 3
            st.verified_inv = {0: "Knife", 1: "Candle", 2: "Handle"}
            st.inv_names = dict(st.verified_inv)
            st.slot_hashes = {0: "h0", 1: "h1", 2: "h2"}
            st.inspected_slots = {0, 1, 2}
            act = vlm_agent.decide(obs_sc, img)
            # Must detect shifted hashes -> invalidate S0..S2 -> inspect S0 via 0-API lift (never call API!)
            self.assertEqual(validate(act, "v119/0", (1600, 900)), ("tap", [512, 840]))
            self.assertEqual(len(st.verified_inv), 0)
            mock_api.assert_not_called()

    def test_v1110_plus_item_visual_upgrade_and_bright_centroid(self):
        """V11.10: VLM visual naming upgrades placeholder 'inspectable_Sk (+)' in verified_inv,
        and 0-API (+) assembly targets the bright foreground centroid of off-center floating items."""
        vlm_agent.reset_state()
        # Synthetic dark dimmed room with a bright off-center floating object at x=[460..660], y=[250..450]
        frame = np.full((900, 1600, 3), 14, dtype=np.uint8)
        frame[250:450, 460:660] = (180, 190, 200)  # bright floating (+) axe blade at center (560, 350)
        st = vlm_agent.VLMSession(session_id="v1110")
        s02 = vlm_agent.VLMScene(id="S02", fp=[20] * 32, name="Axe blade (+) assembly", is_modal=True)
        st.scenes = {"S02": s02}
        st.verified_inv = {3: "Axe blade (+)", 5: "Handle"}
        st.inv_names = dict(st.verified_inv)
        inv = [
            {"slot": 3, "xy": [752, 840], "item": "h3"},
            {"slot": 5, "xy": [912, 840], "item": "h5"},
        ]
        obs = {"id": "v1110/0", "size": [1600, 900], "scene": ["0x20"] * 32, "inventory": inv}
        act = vlm_agent._decide_local_visual_fallback(
            st, obs, frame, s02, [], True, None, 1600, 900, False,
        )
        self.assertEqual(validate(act, "v1110/0", (1600, 900)), ("tap", [912, 840]))
        self.assertIsNotNone(st.pending_step2)
        tx, ty = st.pending_step2["xy"]
        self.assertAlmostEqual(tx, 560, delta=6)
        self.assertAlmostEqual(ty, 350, delta=6)

        # Verify placeholder 'inspectable_S3 (+)' gets upgraded when VLM returns visual scene_name
        vlm_agent.reset_state()
        obs_up = {"id": "v1110u/0", "size": [1600, 900], "scene": ["0x25"] * 32, "inventory": inv}
        plan_up = {
            "scene_name": "Axe blade", "top_text": "", "pickup_item_name": "",
            "observed_clues": [], "reasoning": "Inspecting axe blade",
            "action_type": "back", "x": 926, "y": 945,
            "to_x": 0, "to_y": 0, "slot": 0, "slot2": 0, "backup_taps": [],
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_scan_room_frontier"), \
             patch.object(vlm_agent, "_scan_closeup_frontier"), \
             patch.object(vlm_agent, "_call_gemini", return_value=plan_up):
            stu = vlm_agent._get_session(obs_up)
            mb = vlm_agent._detect_closeup_box(frame)
            fp_u = vlm_agent._fingerprint(obs_up, frame, modal_box=mb)
            sc_u = vlm_agent.VLMScene(id="S01", fp=fp_u, name="item_S3 (+)", is_modal=True, frontier_scanned=True)
            stu.scenes = {"S01": sc_u}
            stu.verified_inv = {3: "inspectable_S3 (+)", 5: "Handle"}
            stu.inv_names = dict(stu.verified_inv)
            stu.inspected_slots = {3, 5}
            vlm_agent.decide(obs_up, frame)
            self.assertEqual(stu.verified_inv.get(3), "Axe blade (+)")

    def test_v1111_modal_clue_ocr_extraction(self):
        """V11.11: 0-API WinRT OCR extracts printed numeric codes & document text inside clue modals."""
        import sys
        frame = np.full((900, 1600, 3), 24, dtype=np.uint8)
        cv2.rectangle(frame, (480, 160), (1120, 620), (230, 225, 210), -1)
        cv2.rectangle(frame, (480, 160), (1120, 620), (180, 180, 180), 4)
        cv2.putText(frame, "Patient Record", (550, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (25, 25, 25), 3, cv2.LINE_AA)
        cv2.putText(frame, "Code 7458", (590, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 3, cv2.LINE_AA)
        if sys.platform == "win32":
            txt = vlm_agent._extract_modal_clue_text(frame, modal_box=(480, 160, 640, 460))
            self.assertIn("7458", txt)

    def test_v1112_last_slot_rejection_heal_and_short_banner(self):
        """V11.12: When the LAST slot (S1 of {S0,S1}) gets stuck on cursor with a short rejection
        banner ('More items are needed.'), 0-API OCR self-heal drops it to S1 even with no bar gap."""
        vlm_agent.reset_state()
        fg = FakeGame()
        img = fg.screenshot()
        # Only S0 occupied (S1 is stuck on cursor -> bar_has_gap is False, confirmed_inv_count already 1!)
        obs_stuck = {
            "id": "v1112/0", "size": [1600, 900], "scene": ["0x70"] * 32,
            "inventory": [{"slot": 0, "xy": [512, 840], "item": "h0"}],
        }
        with patch.object(vlm_agent, "get_api_key", return_value="fake-key"), \
             patch.object(vlm_agent, "_read_local_top_narration", return_value="More items are needed."), \
             patch.object(vlm_agent, "_call_gemini") as mock_api:
            st = vlm_agent._get_session(obs_stuck)
            st.confirmed_inv_count = 1
            st.verified_inv = {0: "Scalpel"}
            st.inv_names = {0: "Scalpel"}
            st.inspected_slots = {0}
            act = vlm_agent.decide(obs_stuck, img)
            # Must drop stuck item to first empty slot S1 (x=607 on 1600x900) with ZERO API calls!
            op, xy = validate(act, "v1112/0", (1600, 900))
            self.assertEqual(op, "tap")
            self.assertGreater(xy[0], 550)
            self.assertGreater(xy[1], 800)
            mock_api.assert_not_called()

    # ---------- 6. Policy chain + live summary evaluator ----------
    def test_default_policies_and_live_summary(self):
        self.assertEqual(POLICIES[0], "models.lights:decide")
        self.assertIn("models.puzzles:decide", POLICIES)
        self.assertIn("models.explorer_policy:decide", POLICIES)
        self.assertIn("models.ranker:decide", POLICIES)

        game = FakeGame()
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "session.jsonl"
            with log_path.open("w", encoding="utf-8") as f:
                run(game, lambda: None, [("models.explorer_policy:decide", explorer_policy.decide)], 5, 1, "probe", f, 0, simulated=True)
            summary = summarize_file(log_path)
            self.assertEqual(summary["transitions"], 5)
            self.assertGreaterEqual(summary["unique_scenes"], 1)
            self.assertEqual(summary["total_taps"], 5)
            self.assertIn("click_breakdown", summary)
            self.assertIn("hit_rate_pct", summary)


if __name__ == "__main__":
    unittest.main()
