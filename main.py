"""
Body Pose Matching Game
=======================
5-level game where the player mirrors target poses shown on screen.
Uses MediaPipe Pose for landmark detection and angle-based pose comparison
(angle constraints are scale/distance invariant unlike raw coordinate matching).
"""

import sys
import time
import math
import numpy as np

# ---------------------------------------------------------------------------
# Global layout constants (used in pre-computation and rendering)
# ---------------------------------------------------------------------------
PANEL_W, PANEL_H = 500, 700

try:
    import cv2
except ImportError:
    print("Missing: pip install opencv-python>=4.8.0")
    sys.exit(1)

try:
    import mediapipe as mp
except ImportError:
    print("Missing: pip install mediapipe>=0.10.0")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Pose definitions — angle constraints between body segment triplets
# Each constraint: angle at joint b formed by points a-b-c
# Using MediaPipe Pose landmark indices:
#   11=left_shoulder  12=right_shoulder
#   13=left_elbow     14=right_elbow
#   15=left_wrist     16=right_wrist
#   23=left_hip       24=right_hip
#   25=left_knee      26=right_knee
#   27=left_ankle     28=right_ankle
# ---------------------------------------------------------------------------

POSES = {
    1: {
        "name": "Arms Up!",
        "description": "Raise BOTH arms straight above your head",
        "hold_duration": 1.5,
        "threshold": 0.75,
        "angle_constraints": [
            # Left arm straight (elbow angle)
            {"joints": (11, 13, 15), "target": 170, "tolerance": 25},
            # Right arm straight (elbow angle)
            {"joints": (12, 14, 16), "target": 170, "tolerance": 25},
            # Left arm raised — nose(0)-shoulder(11)-elbow(13) ~66° when arm is up
            {"joints": (0, 11, 13),  "target": 66,  "tolerance": 30},
            # Right arm raised
            {"joints": (0, 12, 14),  "target": 66,  "tolerance": 30},
        ],
        # Normalized stick figure key points for rendering (x, y) in 0..1 space
        # These approximate the pose visually for the target panel
        "figure": {
            "joints": {
                0:  (0.50, 0.10),  # head
                11: (0.40, 0.30),  # left_shoulder
                12: (0.60, 0.30),  # right_shoulder
                13: (0.30, 0.18),  # left_elbow  (arm up)
                14: (0.70, 0.18),  # right_elbow
                
                
                23: (0.43, 0.55),  # left_hip
                24: (0.57, 0.55),  # right_hip
                25: (0.43, 0.75),  # left_knee
                26: (0.57, 0.75),  # right_knee
                27: (0.43, 0.95),  # left_ankle
                28: (0.57, 0.95),  # right_ankle
            }
        }
    },
    2: {
        "name": "T-Pose!",
        "description": "Extend both arms straight out to your sides",
        "hold_duration": 2.0,
        "threshold": 0.78,
        "angle_constraints": [
            # Arms straight (elbow angles)
            {"joints": (11, 13, 15), "target": 170, "tolerance": 20},
            {"joints": (12, 14, 16), "target": 170, "tolerance": 20},
            # Arm horizontal — nose(0)-shoulder-elbow ~117° when arm is level
            {"joints": (0, 11, 13),  "target": 117, "tolerance": 25},
            {"joints": (0, 12, 14),  "target": 117, "tolerance": 25},
        ],
        "figure": {
            "joints": {
                0:  (0.50, 0.10),
                11: (0.40, 0.30),
                12: (0.60, 0.30),
                13: (0.22, 0.30),  # elbow at shoulder height, out to side
                14: (0.78, 0.30),
                
                
                23: (0.43, 0.55),
                24: (0.57, 0.55),
                25: (0.43, 0.75),
                26: (0.57, 0.75),
                27: (0.43, 0.95),
                28: (0.57, 0.95),
            }
        }
    },
    3: {
        "name": "Left Arm Up!",
        "description": "Raise your LEFT arm up, keep RIGHT arm down",
        "hold_duration": 2.0,
        "threshold": 0.80,
        "angle_constraints": [
            # Left arm straight
            {"joints": (11, 13, 15), "target": 170, "tolerance": 25},
            # Left arm raised — nose-shoulder-elbow ~66°
            {"joints": (0, 11, 13),  "target": 66,  "tolerance": 30},
            # Right arm mostly straight (hanging at side)
            {"joints": (12, 14, 16), "target": 165, "tolerance": 25},
            # Right arm down — nose-shoulder-elbow ~155° when arm hangs down
            {"joints": (0, 12, 14),  "target": 155, "tolerance": 30},
        ],
        "figure": {
            "joints": {
                0:  (0.50, 0.10),
                11: (0.40, 0.30),
                12: (0.60, 0.30),
                13: (0.30, 0.18),  # left elbow up
                14: (0.65, 0.45),  # right elbow down
                
                
                23: (0.43, 0.55),
                24: (0.57, 0.55),
                25: (0.43, 0.75),
                26: (0.57, 0.75),
                27: (0.43, 0.95),
                28: (0.57, 0.95),
            }
        }
    },
    4: {
        "name": "Hands on Hips!",
        "description": "Put both hands on your hips, elbows out",
        "hold_duration": 2.5,
        "threshold": 0.75,
        "angle_constraints": [
            # Left elbow bent ~90°
            {"joints": (11, 13, 15), "target": 90,  "tolerance": 50},
            # Right elbow bent ~90°
            {"joints": (12, 14, 16), "target": 90,  "tolerance": 50},
            # Elbow out to the side — hip-shoulder-elbow: realistically ~115° when hands on hips
            {"joints": (23, 11, 13), "target": 115, "tolerance": 50},
            {"joints": (24, 12, 14), "target": 115, "tolerance": 50},
        ],
        "figure": {
            "joints": {
                0:  (0.50, 0.10),
                11: (0.40, 0.30),
                12: (0.60, 0.30),
                13: (0.28, 0.45),  # elbows out to sides
                14: (0.72, 0.45),
                15: (0.40, 0.55),  # wrists at hips
                16: (0.60, 0.55),
                23: (0.43, 0.55),
                24: (0.57, 0.55),
                25: (0.43, 0.75),
                26: (0.57, 0.75),
                27: (0.43, 0.95),
                28: (0.57, 0.95),
            }
        }
    },
    5: {
        "name": "Victory Pose!",
        "description": "Raise both arms in a V-shape above your head",
        "hold_duration": 3.0,
        "threshold": 0.85,
        "angle_constraints": [
            # Arms mostly straight
            {"joints": (11, 13, 15), "target": 165, "tolerance": 20},
            {"joints": (12, 14, 16), "target": 165, "tolerance": 20},
            # Arms raised in V — nose-shoulder-elbow ~65° (same elevation as arms-up but
            # the arm-straight constraint above + description guide the V shape visually)
            {"joints": (0, 11, 13),  "target": 65,  "tolerance": 25},
            {"joints": (0, 12, 14),  "target": 65,  "tolerance": 25},
        ],
        "figure": {
            "joints": {
                0:  (0.50, 0.10),
                11: (0.40, 0.30),
                12: (0.60, 0.30),
                13: (0.28, 0.15),  # elbows angled out-up
                14: (0.72, 0.15),
                
                
                23: (0.43, 0.55),
                24: (0.57, 0.55),
                25: (0.43, 0.75),
                26: (0.57, 0.75),
                27: (0.43, 0.95),
                28: (0.57, 0.95),
            }
        }
    },
}

# Skeleton connections to draw (pairs of landmark indices)
SKELETON_CONNECTIONS = [
    (11, 12),   # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso sides
    (23, 24),            # hips
    (23, 25), (25, 27),  # left leg
    (24, 26), (26, 28),  # right leg
]

# Which landmark indices are involved in pose evaluation (derived dynamically)
EVALUATED_JOINTS = set()
for pose in POSES.values():
    for c in pose["angle_constraints"]:
        EVALUATED_JOINTS.update(c["joints"])

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
C_NAVY       = (46,  10,  10)    # dark navy background (BGR)
C_CYAN       = (255, 220,  50)   # bright cyan (BGR)
C_WHITE      = (255, 255, 255)
C_GREEN      = (80,  200,  80)
C_RED        = (80,   80, 200)
C_YELLOW     = (80,  200, 200)
C_GRAY       = (120, 120, 120)
C_GHOST      = (220, 200, 100)   # ghost overlay color (BGR pale cyan)
C_DARK       = (20,   15,  15)
C_ORANGE     = (50,  150, 230)

# ---------------------------------------------------------------------------
# Pre-computed arc lookup table (avoids per-frame trig in hold-timer ring)
# 120 points covering a full circle, starting at the top (-90°)
# ---------------------------------------------------------------------------
_ARC_RAD  = np.radians(np.arange(0, 361, 3) - 90)
_ARC_COS  = np.cos(_ARC_RAD).astype(np.float32)
_ARC_SIN  = np.sin(_ARC_RAD).astype(np.float32)

# ---------------------------------------------------------------------------
# Pre-computed gradient background for the game panel
# Computed once at import time; blitted each frame with a single array copy.
# ---------------------------------------------------------------------------
def _build_game_bg() -> np.ndarray:
    t = np.linspace(0.0, 1.0, PANEL_H, dtype=np.float32)[:, None]  # (H,1)
    c1 = np.array([10, 10, 46], dtype=np.float32)
    c2 = np.array([5,   5, 20], dtype=np.float32)
    row_colors = (c1 + (c2 - c1) * t).astype(np.uint8)              # (H,3)
    bg = np.broadcast_to(row_colors[:, None, :], (PANEL_H, PANEL_W, 3))
    return np.ascontiguousarray(bg)

_GAME_BG = _build_game_bg()


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def angle_between(a, b, c) -> float:
    """
    Compute the angle (degrees) at vertex b in the triangle a-b-c.
    Uses dot product of vectors b->a and b->c.
    """
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag_ba = math.hypot(*ba)
    mag_bc = math.hypot(*bc)
    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_a))


def lm_xy(landmarks, idx):
    """Extract (x, y) from MediaPipe NormalizedLandmarkList."""
    lm = landmarks[idx]
    return (lm.x, lm.y)


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def draw_text_centered(canvas, text, cx, cy, font_scale, color, thickness=2,
                        font=cv2.FONT_HERSHEY_DUPLEX):
    (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.putText(canvas, text, (cx - w // 2, cy + h // 2),
                font, font_scale, color, thickness, cv2.LINE_AA)


def draw_glow_circle(canvas, center, radius, color, alpha=0.6, layers=3):
    """Draw a glowing circle by overlaying translucent expanding rings."""
    overlay = canvas.copy()
    for i in range(layers):
        r = radius + i * 4
        a = int(alpha * 255 / (i + 1))
        cv2.circle(overlay, center, r, color, 2)
    cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)
    cv2.circle(canvas, center, radius, color, -1)


# ---------------------------------------------------------------------------
# PoseAnalyzer
# ---------------------------------------------------------------------------

class PoseAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,      # fastest model; accuracy is fine for pose matching
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def process(self, frame):
        """
        Run MediaPipe Pose on frame (expects BGR, no flip needed).
        Returns (landmarks_list_or_None, lm_array_or_None, vis_array_or_None, results)
        lm_array  — (33, 2) float32 array of (x, y) normalised coords
        vis_array — (33,)  float32 array of per-landmark visibility scores
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.pose.process(rgb)
        if results.pose_landmarks:
            lms = results.pose_landmarks.landmark
            lm_array  = np.array([(lm.x, lm.y)      for lm in lms], dtype=np.float32)
            vis_array = np.array([lm.visibility       for lm in lms], dtype=np.float32)
            return lms, lm_array, vis_array, results
        return None, None, None, results

    def compute_match_score(self, lm_array, vis_array, pose_def):
        """
        Vectorized angle evaluation for all constraints in one numpy pass.
        Constraints where any joint has visibility < 0.5 are skipped so that
        off-screen landmarks (e.g. hips in an upper-body shot) don't drag the
        score to zero.
        Returns (mean_score: float, per_joint_status: dict[int -> bool])
        """
        constraints = pose_def["angle_constraints"]
        idx_arr = np.array([c["joints"]     for c in constraints], dtype=np.int32)   # (N,3)
        targets  = np.array([c["target"]    for c in constraints], dtype=np.float32)
        tols     = np.array([c["tolerance"] for c in constraints], dtype=np.float32)

        # Only evaluate constraints where all three joints are confidently detected
        min_vis = vis_array[idx_arr].min(axis=1)  # (N,) minimum visibility per constraint
        valid   = min_vis >= 0.5

        if not np.any(valid):
            return 0.0, {}

        pts_a = lm_array[idx_arr[:, 0]]
        pts_b = lm_array[idx_arr[:, 1]]
        pts_c = lm_array[idx_arr[:, 2]]

        ba = pts_a - pts_b
        bc = pts_c - pts_b
        dot   = np.sum(ba * bc, axis=1)
        norms = np.maximum(np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1), 1e-6)
        actuals = np.degrees(np.arccos(np.clip(dot / norms, -1.0, 1.0)))

        diffs   = np.abs(actuals - targets)
        scores  = np.maximum(0.0, 1.0 - diffs / tols)
        correct = diffs <= tols  # (N,) bool

        per_joint_correct = {}
        for ci, c in enumerate(constraints):
            if not valid[ci]:
                continue
            ok = bool(correct[ci])
            for idx in c["joints"]:
                if idx not in per_joint_correct:
                    per_joint_correct[idx] = ok
                else:
                    per_joint_correct[idx] = per_joint_correct[idx] and ok

        return float(np.mean(scores[valid])), per_joint_correct


# ---------------------------------------------------------------------------
# GhostRenderer — draws target pose skeleton over camera feed
# ---------------------------------------------------------------------------

class GhostRenderer:
    def draw_ghost(self, canvas, pose_def, alpha=0.35, pulsing=False):
        """
        Project the pose figure's normalized coords onto canvas and draw
        a semi-transparent skeleton overlay to guide alignment.
        Pulsing=True adds a brighter glow when player is close to matching.
        """
        h, w = canvas.shape[:2]
        joints = pose_def["figure"]["joints"]

        overlay = canvas.copy()

        # Scale: use 70% of canvas height, centered horizontally
        fig_h = int(h * 0.78)
        fig_w = int(w * 0.55)
        off_x = (w - fig_w) // 2
        off_y = int(h * 0.05)

        def proj(nx, ny):
            return (int(off_x + nx * fig_w), int(off_y + ny * fig_h))

        color = C_GHOST if not pulsing else C_CYAN
        line_thick = 3 if not pulsing else 4

        # Skeleton lines
        for a_idx, b_idx in SKELETON_CONNECTIONS:
            if a_idx in joints and b_idx in joints:
                ax, ay = joints[a_idx]
                bx, by = joints[b_idx]
                pt_a = proj(ax, ay)
                pt_b = proj(bx, by)
                cv2.line(overlay, pt_a, pt_b, color, line_thick, cv2.LINE_AA)

        # Joint circles
        for idx, (nx, ny) in joints.items():
            pt = proj(nx, ny)
            r = 5 if idx != 0 else 12  # head is larger
            cv2.circle(overlay, pt, r, color, -1, cv2.LINE_AA)

        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)


# ---------------------------------------------------------------------------
# StickFigureRenderer — draws clean target pose on game panel
# ---------------------------------------------------------------------------

class StickFigureRenderer:
    def draw_target_pose(self, canvas, pose_def, cx, cy, size=160):
        """
        Draw a clean glowing stick figure centered at (cx,cy) within 'size' pixels.
        """
        joints = pose_def["figure"]["joints"]
        h_scale = size
        w_scale = int(size * 0.75)

        def proj(nx, ny):
            return (int(cx - w_scale // 2 + nx * w_scale),
                    int(cy - h_scale // 2 + ny * h_scale))

        # Draw twice for glow effect: thick dim layer + thin bright layer
        for pass_idx in range(2):
            thick = 6 - pass_idx * 3
            col = lerp_color(C_CYAN, C_WHITE, pass_idx * 0.5)

            for a_idx, b_idx in SKELETON_CONNECTIONS:
                if a_idx in joints and b_idx in joints:
                    ax, ay = joints[a_idx]
                    bx, by = joints[b_idx]
                    cv2.line(canvas, proj(ax, ay), proj(bx, by),
                             col, thick, cv2.LINE_AA)

            for idx, (nx, ny) in joints.items():
                pt = proj(nx, ny)
                r = 10 if idx == 0 else 5
                cv2.circle(canvas, pt, r + pass_idx * 0, col, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# HoldTimer
# ---------------------------------------------------------------------------

class HoldTimer:
    def __init__(self):
        self.start_time = None
        self.progress = 0.0  # 0.0 → 1.0

    def update(self, above_threshold: bool, hold_duration: float) -> float:
        if above_threshold:
            if self.start_time is None:
                self.start_time = time.time()
            elapsed = time.time() - self.start_time
            self.progress = min(1.0, elapsed / hold_duration)
        else:
            self.reset()
        return self.progress

    def reset(self):
        self.start_time = None
        self.progress = 0.0

    def is_complete(self, hold_duration: float) -> bool:
        if self.start_time is None:
            return False
        return (time.time() - self.start_time) >= hold_duration


# ---------------------------------------------------------------------------
# Game States
# ---------------------------------------------------------------------------

STATE_WAIT          = "WAIT"
STATE_INTRO         = "INTRO"
STATE_LEVEL_PREVIEW = "LEVEL_PREVIEW"
STATE_PLAYING       = "PLAYING"
STATE_LEVEL_COMPLETE= "LEVEL_COMPLETE"
STATE_VICTORY       = "VICTORY"


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------

class Game:
    def __init__(self):
        self.state = STATE_WAIT
        self.current_level = 1
        self.state_start = time.time()
        self.game_start = time.time()

        self.analyzer = PoseAnalyzer()
        self.ghost = GhostRenderer()
        self.stick = StickFigureRenderer()
        self.hold_timer = HoldTimer()

        # Per-level stats
        self.level_stats = {}   # level -> {time_s, best_score, attempts}
        self.level_start = None
        self.best_score_this_level = 0.0
        self.attempts_this_level = 0

        self.last_score = 0.0
        self.last_joint_status = {}

        # Intro countdown
        self.intro_done = False

        # Flash state for level complete
        self.flash_frames = 0

        # Total attempts across all levels (for stats)
        self.total_time = 0.0

        # Preview of last completed level
        self.last_level_stats_display = None

    def _state_elapsed(self):
        return time.time() - self.state_start

    def _enter_state(self, state):
        self.state = state
        self.state_start = time.time()

    def _current_pose(self):
        return POSES[self.current_level]

    def update(self, lm_array=None, vis_array=None):
        """Update game logic given current landmark arrays (may be None)."""
        score = 0.0
        joint_status = {}

        if lm_array is not None and vis_array is not None:
            score, joint_status = self.analyzer.compute_match_score(
                lm_array, vis_array, self._current_pose()
            )

        self.last_score = score
        self.last_joint_status = joint_status

        pose_def = self._current_pose()
        threshold = pose_def["threshold"]
        hold_dur = pose_def["hold_duration"]

        if self.state == STATE_WAIT:
            pass  # waiting for keypress — no auto-transition

        elif self.state == STATE_INTRO:
            # Wait for countdown (3s)
            if self._state_elapsed() >= 4.0:
                self._enter_state(STATE_LEVEL_PREVIEW)

        elif self.state == STATE_LEVEL_PREVIEW:
            if self._state_elapsed() >= 2.5:
                self._enter_state(STATE_PLAYING)
                self.level_start = time.time()
                self.best_score_this_level = 0.0
                self.attempts_this_level = 0
                self.hold_timer.reset()

        elif self.state == STATE_PLAYING:
            if score > self.best_score_this_level:
                self.best_score_this_level = score

            above = score >= threshold
            hold_prog = self.hold_timer.update(above, hold_dur)

            if self.hold_timer.is_complete(hold_dur):
                # Level complete
                elapsed = time.time() - self.level_start
                self.level_stats[self.current_level] = {
                    "time_s": elapsed,
                    "best_score": self.best_score_this_level,
                }
                self.last_level_stats_display = (elapsed, self.best_score_this_level)
                self.hold_timer.reset()
                self.flash_frames = 30
                self._enter_state(STATE_LEVEL_COMPLETE)

        elif self.state == STATE_LEVEL_COMPLETE:
            self.flash_frames = max(0, self.flash_frames - 1)
            if self._state_elapsed() >= 2.5:
                if self.current_level < 5:
                    self.current_level += 1
                    self._enter_state(STATE_LEVEL_PREVIEW)
                else:
                    self.total_time = time.time() - self.game_start
                    self._enter_state(STATE_VICTORY)

        # VICTORY state is terminal (user presses Q)

    def render(self, camera_frame):
        """
        Render full game frame: left=game panel, right=camera panel.
        Returns combined (700 x 1000) frame.
        """
        game_canvas = _GAME_BG.copy()
        cam_canvas  = np.empty((PANEL_H, PANEL_W, 3), dtype=np.uint8)

        # Render camera panel
        if camera_frame is not None:
            cv2.resize(camera_frame, (PANEL_W, PANEL_H), dst=cam_canvas)
        else:
            cam_canvas[:] = (20, 20, 20)

        if self.state == STATE_WAIT:
            self._render_wait(game_canvas, cam_canvas)
        elif self.state == STATE_INTRO:
            self._render_intro(game_canvas, cam_canvas)
        elif self.state == STATE_LEVEL_PREVIEW:
            self._render_level_preview(game_canvas, cam_canvas)
        elif self.state == STATE_PLAYING:
            self._render_playing(game_canvas, cam_canvas)
        elif self.state == STATE_LEVEL_COMPLETE:
            self._render_level_complete(game_canvas, cam_canvas)
        elif self.state == STATE_VICTORY:
            self._render_victory(game_canvas, cam_canvas)

        # Combine panels
        combined = np.hstack([game_canvas, cam_canvas])

        # Divider line
        cv2.line(combined, (PANEL_W, 0), (PANEL_W, PANEL_H), C_CYAN, 2)

        return combined

    # ------------------------------------------------------------------
    # State renderers
    # ------------------------------------------------------------------

    def _render_wait(self, game, cam):
        pulse = 0.5 + 0.5 * math.sin(time.time() * 2.5)
        title_col = lerp_color(C_CYAN, C_WHITE, pulse)

        draw_text_centered(game, "POSE MATCH", 250, 200, 1.6, title_col, 3)
        draw_text_centered(game, "CHALLENGE",  250, 255, 1.4, C_WHITE,   2)

        cv2.line(game, (80, 285), (420, 285), C_CYAN, 2)

        draw_text_centered(game, "5 seviyeli poz eslestirme oyunu", 250, 340, 0.6, C_GRAY, 1)

        blink_col = lerp_color(C_YELLOW, C_DARK, pulse)
        draw_text_centered(game, "Baslamak icin bir tusa basin", 250, 480, 0.85, blink_col, 2)
        draw_text_centered(game, "Yeniden baslatmak icin  R", 250, 650, 0.6, C_GRAY, 1)

        cv2.putText(cam, "Kameraya tam vucut gorunecek sekilde durun",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1, cv2.LINE_AA)

    def _render_intro(self, game, cam):
        elapsed = self._state_elapsed()

        draw_text_centered(game, "POSE MATCH", 250, 150, 1.6, C_CYAN, 3)
        draw_text_centered(game, "CHALLENGE", 250, 200, 1.4, C_WHITE, 2)

        cv2.line(game, (80, 230), (420, 230), C_CYAN, 2)

        draw_text_centered(game, "Stand back so your", 250, 290, 0.7, C_GRAY, 1)
        draw_text_centered(game, "FULL BODY is visible", 250, 320, 0.7, C_WHITE, 2)
        draw_text_centered(game, "5 levels to conquer!", 250, 360, 0.65, C_GRAY, 1)

        # Countdown
        remaining = max(0, 4.0 - elapsed)
        if remaining > 1.0:
            num = int(math.ceil(remaining - 1))
            num_str = str(num)
            draw_text_centered(game, num_str, 250, 500, 4.0, C_YELLOW, 6)
        else:
            draw_text_centered(game, "GO!", 250, 500, 3.5, C_GREEN, 5)

        # Camera feed with simple overlay
        cv2.putText(cam, "Position yourself so full body is visible",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1, cv2.LINE_AA)

    def _render_level_preview(self, game, cam):
        pose_def = self._current_pose()
        elapsed = self._state_elapsed()

        draw_text_centered(game, f"LEVEL {self.current_level} / 5",
                           250, 60, 1.0, C_YELLOW, 2)
        draw_text_centered(game, pose_def["name"], 250, 110, 1.3, C_CYAN, 3)

        # Big stick figure
        self.stick.draw_target_pose(game, pose_def, 250, 320, size=260)

        # Description
        desc = pose_def["description"]
        words = desc.split()
        line1 = " ".join(words[:4]) if len(words) > 4 else desc
        line2 = " ".join(words[4:]) if len(words) > 4 else ""
        draw_text_centered(game, line1, 250, 580, 0.7, C_WHITE, 1)
        if line2:
            draw_text_centered(game, line2, 250, 610, 0.7, C_WHITE, 1)

        # Hold info
        hold_s = pose_def["hold_duration"]
        thresh = int(pose_def["threshold"] * 100)
        draw_text_centered(game, f"Hold for {hold_s}s  |  Match >= {thresh}%",
                           250, 650, 0.55, C_GRAY, 1)

        # Fade bar (shows time left in preview)
        fade_prog = min(1.0, elapsed / 2.5)
        bar_w = int(400 * fade_prog)
        cv2.rectangle(game, (50, 680), (50 + bar_w, 695), C_CYAN, -1)

        # Ghost on camera
        self.ghost.draw_ghost(cam, pose_def, alpha=0.45)
        draw_text_centered(cam, "Get ready...", 250, 40, 0.9, C_YELLOW, 2)

    def _render_playing(self, game, cam):
        pose_def = self._current_pose()
        score = self.last_score
        threshold = pose_def["threshold"]
        hold_dur = pose_def["hold_duration"]
        hold_prog = self.hold_timer.progress
        above = score >= threshold

        # ---- Game panel ----

        # Level indicator
        draw_text_centered(game, f"LEVEL {self.current_level} / 5",
                           250, 35, 0.8, C_YELLOW, 2)

        # Target pose stick figure (top)
        self.stick.draw_target_pose(game, pose_def, 250, 165, size=200)

        # Pose name
        draw_text_centered(game, pose_def["name"], 250, 285, 0.9, C_CYAN, 2)

        # ---- Circular hold timer (center of panel) ----
        ring_cx, ring_cy = 250, 430
        ring_r = 70

        # Background ring
        cv2.circle(game, (ring_cx, ring_cy), ring_r, (40, 40, 40), 8)

        # Score arc (maps score 0..1 to color red→yellow→green)
        if score < 0.5:
            arc_col = lerp_color(C_RED, C_YELLOW, score * 2)
        else:
            arc_col = lerp_color(C_YELLOW, C_GREEN, (score - 0.5) * 2)

        # Hold progress arc (filled clockwise) — uses pre-computed lookup table
        if hold_prog > 0:
            n_pts = max(2, int(len(_ARC_COS) * hold_prog))
            xs = (ring_cx + ring_r * _ARC_COS[:n_pts]).astype(np.int32)
            ys = (ring_cy + ring_r * _ARC_SIN[:n_pts]).astype(np.int32)
            pts_arr = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
            cv2.polylines(game, [pts_arr], False,
                          lerp_color(C_GREEN, C_CYAN, hold_prog), 10, cv2.LINE_AA)

        # Threshold indicator tick
        tick_angle = math.radians(-90 + 360 * threshold)
        tx = int(ring_cx + (ring_r + 12) * math.cos(tick_angle))
        ty = int(ring_cy + (ring_r + 12) * math.sin(tick_angle))
        cv2.circle(game, (tx, ty), 5, C_WHITE, -1)

        # Score percentage text inside ring
        pct_text = f"{int(score * 100)}%"
        draw_text_centered(game, pct_text, ring_cx, ring_cy - 10, 1.2, arc_col, 2)
        if above:
            hold_text = "HOLD!" if hold_prog < 1.0 else "GREAT!"
            draw_text_centered(game, hold_text, ring_cx, ring_cy + 22, 0.7, C_GREEN, 2)
        else:
            draw_text_centered(game, "Match pose", ring_cx, ring_cy + 22, 0.6, C_GRAY, 1)

        # Description at bottom
        draw_text_centered(game, pose_def["description"], 250, 560, 0.58, C_WHITE, 1)

        # Hold duration info
        thresh_pct = int(threshold * 100)
        draw_text_centered(game,
                           f"Hold {hold_dur}s above {thresh_pct}%",
                           250, 595, 0.55, C_GRAY, 1)

        # Best score this level
        draw_text_centered(game,
                           f"Best: {int(self.best_score_this_level * 100)}%",
                           250, 630, 0.6, C_CYAN, 1)

        # ---- Camera panel ----

        # Ghost overlay
        pulsing = score > 0.70
        self.ghost.draw_ghost(cam, pose_def, alpha=0.35 + 0.15 * pulsing,
                              pulsing=pulsing)

        # Draw live skeleton with colored joints
        if self.last_joint_status:
            self._draw_live_skeleton(cam, self.last_joint_status)

        # Vertical score bar on left edge
        bar_h = int(620 * score)
        bar_color = arc_col
        cv2.rectangle(cam, (8, 680), (22, 60), (40, 40, 40), -1)
        cv2.rectangle(cam, (8, 680 - bar_h), (22, 680), bar_color, -1)
        cv2.rectangle(cam, (8, 60), (22, 680), C_GRAY, 1)

        # HOLD flash text on camera
        if above:
            flash_alpha = 0.5 + 0.5 * math.sin(time.time() * 6)
            flash_col = lerp_color(C_GREEN, C_WHITE, flash_alpha)
            draw_text_centered(cam, "HOLD!", 380, 650, 1.2, flash_col, 3)

        # Score text on camera
        cv2.putText(cam, f"Score: {int(score*100)}%",
                    (30, 660), cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_WHITE, 2, cv2.LINE_AA)

    def _draw_live_skeleton(self, canvas, joint_status):
        """
        Draw the player's skeleton on camera canvas using stored landmarks from
        the analyzer. We cache landmarks for this purpose.
        This is called after storing landmarks in self._last_landmarks.
        """
        landmarks = getattr(self, '_last_landmarks', None)
        if landmarks is None:
            return

        h, w = canvas.shape[:2]

        def lm_pt(idx):
            lm = landmarks[idx]
            # Mirror x for selfie view
            return (int((1.0 - lm.x) * w), int(lm.y * h))

        LEG_LANDMARKS = {25, 26, 27, 28}  # knees and ankles
        if self.current_level != 4:
            LEG_LANDMARKS |= {23, 24}  # hide hips except for Hands on Hips

        # Draw skeleton lines (skip leg connections)
        for a_idx, b_idx in SKELETON_CONNECTIONS:
            if a_idx in LEG_LANDMARKS or b_idx in LEG_LANDMARKS:
                continue
            try:
                pt_a = lm_pt(a_idx)
                pt_b = lm_pt(b_idx)
                cv2.line(canvas, pt_a, pt_b, (150, 150, 150), 2, cv2.LINE_AA)
            except Exception:
                pass

        # Draw joint circles with color coding (skip leg landmarks)
        for idx in range(33):
            if idx in LEG_LANDMARKS:
                continue
            try:
                lm = landmarks[idx]
                if lm.visibility < 0.5:
                    continue
                pt = lm_pt(idx)
                if idx == 0:
                    col = C_WHITE
                    r = 8
                elif idx in EVALUATED_JOINTS:
                    correct = joint_status.get(idx, False)
                    col = C_GREEN if correct else C_RED
                    r = 7
                else:
                    col = C_GRAY
                    r = 4
                cv2.circle(canvas, pt, r, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, r + 1, C_WHITE, 1, cv2.LINE_AA)
            except Exception:
                pass

    def _render_level_complete(self, game, cam):
        pose_def = self._current_pose()

        # Flash green
        if self.flash_frames > 0:
            flash_t = self.flash_frames / 30.0
            overlay = game.copy()
            overlay[:] = (40, 160, 40)
            cv2.addWeighted(overlay, flash_t * 0.5, game, 1 - flash_t * 0.5, 0, game)

        draw_text_centered(game, "LEVEL COMPLETE!", 250, 200, 1.2, C_WHITE, 3)
        draw_text_centered(game, f"Level {self.current_level}", 250, 270, 0.9, C_CYAN, 2)

        # Check mark
        draw_text_centered(game, "OK", 250, 360, 3.0, C_GREEN, 5)

        # Stats
        if self.last_level_stats_display:
            t_s, best = self.last_level_stats_display
            draw_text_centered(game,
                               f"Completed in {t_s:.1f}s",
                               250, 470, 0.8, C_WHITE, 1)
            draw_text_centered(game,
                               f"Best match: {int(best * 100)}%",
                               250, 510, 0.8, C_YELLOW, 1)

        if self.current_level < 5:
            draw_text_centered(game, f"Next: Level {self.current_level + 1}",
                               250, 580, 0.75, C_GRAY, 1)
        else:
            draw_text_centered(game, "Final level done!", 250, 580, 0.85, C_CYAN, 2)

        # Camera just shows live feed
        cv2.putText(cam, "Great job!", (180, 350),
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, C_GREEN, 3, cv2.LINE_AA)

    def _render_victory(self, game, cam):
        # Animated background tint
        t = time.time()
        pulse = 0.5 + 0.5 * math.sin(t * 2)
        overlay = game.copy()
        overlay[:] = lerp_color((10, 40, 10), (10, 80, 10), pulse)
        cv2.addWeighted(overlay, 0.3, game, 0.7, 0, game)

        draw_text_centered(game, "YOU WIN!", 250, 80, 2.0, C_YELLOW, 4)
        draw_text_centered(game, "All 5 Poses Mastered!", 250, 145, 0.8, C_WHITE, 2)

        cv2.line(game, (60, 165), (440, 165), C_CYAN, 1)

        # Per-level stats
        total_score = 0
        for lvl in range(1, 6):
            stats = self.level_stats.get(lvl, {"time_s": 0, "best_score": 0})
            t_s = stats["time_s"]
            best = stats["best_score"]
            lvl_score = max(0, 100 - int(t_s))
            total_score += lvl_score
            pose_name = POSES[lvl]["name"]
            y = 200 + (lvl - 1) * 60
            draw_text_centered(game, f"Lv{lvl}: {pose_name}", 175, y, 0.6, C_CYAN, 1)
            draw_text_centered(game,
                               f"{t_s:.1f}s | {int(best*100)}% | +{lvl_score}pts",
                               350, y, 0.55, C_WHITE, 1)

        cv2.line(game, (60, 510), (440, 510), C_GRAY, 1)

        mins = int(self.total_time // 60)
        secs = int(self.total_time % 60)
        draw_text_centered(game,
                           f"Total time: {mins:02d}:{secs:02d}",
                           250, 545, 0.75, C_GRAY, 1)
        draw_text_centered(game,
                           f"FINAL SCORE: {total_score}",
                           250, 590, 1.1, C_YELLOW, 2)

        draw_text_centered(game, "Press Q to quit", 250, 660, 0.7, C_GRAY, 1)

        # Camera: confetti-like dots
        for _ in range(15):
            rx = np.random.randint(0, 500)
            ry = np.random.randint(0, 700)
            rc = (np.random.randint(100, 255),
                  np.random.randint(100, 255),
                  np.random.randint(100, 255))
            cv2.circle(cam, (rx, ry), 6, rc, -1)

        draw_text_centered(cam, "CONGRATULATIONS!", 250, 350, 1.1, C_YELLOW, 3)
        draw_text_centered(cam, "You are a Pose Master!", 250, 400, 0.8, C_WHITE, 2)

    def render_no_body(self, game_canvas, cam_canvas):
        """Overlay for when no body is detected during PLAYING."""
        overlay = cam_canvas.copy()
        overlay[:] = (0, 0, 60)
        cv2.addWeighted(overlay, 0.4, cam_canvas, 0.6, 0, cam_canvas)
        draw_text_centered(cam_canvas, "Step back —", 250, 310, 1.0, C_YELLOW, 2)
        draw_text_centered(cam_canvas, "full body must be visible", 250, 360, 0.75, C_WHITE, 2)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Please check your camera connection.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    cv2.namedWindow("Pose Match Challenge", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Pose Match Challenge",
                          cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    game = Game()
    analyzer = game.analyzer

    prev_time = time.time()
    body_detected = False

    print("Starting Pose Match Challenge!")
    print("Press Q to quit at any time.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read from webcam.")
            break

        # Process pose on un-flipped frame (landmark x-coords are flipped in lm_pt)
        landmarks, lm_array, vis_array, _ = analyzer.process(frame)

        # Mirror frame for selfie-style display only
        frame = cv2.flip(frame, 1)

        body_detected = landmarks is not None
        game._last_landmarks = landmarks  # None or landmark list for skeleton drawing

        # Update game state
        if game.state == STATE_PLAYING:
            if body_detected:
                game.update(lm_array, vis_array)
            else:
                # Pause hold timer — no body in frame
                game.hold_timer.reset()
        else:
            game.update(lm_array, vis_array)

        # Render
        combined = game.render(frame if body_detected or game.state != STATE_PLAYING else None)

        # Show no-body warning overlay on camera panel if needed
        if game.state == STATE_PLAYING and not body_detected:
            # Overlay warning on the camera side (right half)
            cam_region = combined[:, 500:]
            game.render_no_body(None, cam_region)

        # FPS display (top-left of combined frame)
        now = time.time()
        fps = 1.0 / max(0.001, now - prev_time)
        prev_time = now
        cv2.putText(combined, f"FPS: {fps:.0f}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

        cv2.imshow("Pose Match Challenge", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        if key == ord('r') or key == ord('R'):
            game = Game()
            analyzer = game.analyzer
        elif key != 255 and game.state == STATE_WAIT:
            # Any key (except Q/R already handled) starts the game
            game._enter_state(STATE_INTRO)

    cap.release()
    cv2.destroyAllWindows()
    print("Thanks for playing!")


if __name__ == "__main__":
    main()
