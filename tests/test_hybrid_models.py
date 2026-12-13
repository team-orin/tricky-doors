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
from models import POLICIES, explorer_policy, lights, puzzles, ranker, vlm_agent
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
