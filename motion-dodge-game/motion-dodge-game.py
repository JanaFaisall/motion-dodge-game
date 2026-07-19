"""BALL COLOR GAME - Improved OpenCV version.

Controls:
- Click START, enter two player names, then start the match.
- Move in front of the webcam to control the blue player circle.
- Avoid the falling colored balls.
- Player 1 plays first, then Player 2 plays.
- The higher score wins; equal scores result in a draw.
- Press R on the final results screen to replay.
- Press M on the final results screen to return to the menu.
- Automatic IoU learning runs during gameplay; press P only to save metrics.
- Press Q or ESC to quit.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np

WINDOW_NAME = "Ball Color Game"
HIGH_SCORE_FILE = Path(__file__).with_name("ball_color_high_score.txt")
METRICS_CSV_FILE = Path(__file__).with_name("collision_metrics_samples.csv")
METRICS_JSON_FILE = Path(__file__).with_name("collision_metrics_summary.json")

START_LIVES = 3
PLAYER_RADIUS = 40
BALL_MIN_RADIUS = 14
BALL_MAX_RADIUS = 27
INITIAL_BALL_SPEED = 4.0
MAX_BALL_SPEED = 14.0
SPAWN_INTERVAL = 0.85
INVINCIBILITY_SECONDS = 1.25
INITIAL_IOU_COLLISION_THRESHOLD = 0.05
MIN_IOU_COLLISION_THRESHOLD = 0.01
MAX_IOU_COLLISION_THRESHOLD = 0.60
THRESHOLD_SMOOTHING = 0.35

BALL_COLORS = [
    (40, 70, 255),
    (0, 210, 255),
    (60, 220, 80),
    (230, 90, 60),
    (210, 60, 210),
]


class MetricsTracker:
    def __init__(self) -> None:
        self.tp = self.tn = self.fp = self.fn = 0
        self.samples: list[dict[str, object]] = []
        self.iou_collision_threshold = INITIAL_IOU_COLLISION_THRESHOLD
        self.learning_steps = 0

    @staticmethod
    def _divide(a: float, b: float) -> float:
        return a / b if b else 0.0

    def record(
        self,
        predicted: bool,
        actual: bool,
        player: str,
        score: int,
        iou_value: float,
    ) -> str:
        if predicted and actual:
            result = "TP"; self.tp += 1
        elif predicted and not actual:
            result = "FP"; self.fp += 1
        elif not predicted and actual:
            result = "FN"; self.fn += 1
        else:
            result = "TN"; self.tn += 1

        self.samples.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "player": player,
            "score": score,
            "predicted_collision": int(predicted),
            "actual_collision": int(actual),
            "iou": round(iou_value, 4),
            "result": result,
        })
        return result

    def calculate(self) -> dict[str, float | int]:
        total = self.tp + self.tn + self.fp + self.fn
        accuracy = self._divide(self.tp + self.tn, total)
        precision = self._divide(self.tp, self.tp + self.fp)
        recall = self._divide(self.tp, self.tp + self.fn)
        f1 = self._divide(2 * precision * recall, precision + recall)
        iou_values = [float(sample["iou"]) for sample in self.samples]
        average_iou = self._divide(sum(iou_values), len(iou_values))
        max_iou = max(iou_values, default=0.0)
        positive_iou_values = [value for value in iou_values if value > 0.0]
        average_positive_iou = self._divide(
            sum(positive_iou_values),
            len(positive_iou_values),
        )
        return {
            "samples": total, "TP": self.tp, "TN": self.tn, "FP": self.fp, "FN": self.fn,
            "accuracy": round(accuracy, 4), "precision": round(precision, 4),
            "recall": round(recall, 4), "f1_score": round(f1, 4),
            "accuracy_percent": round(accuracy * 100, 2),
            "precision_percent": round(precision * 100, 2),
            "recall_percent": round(recall * 100, 2),
            "f1_percent": round(f1 * 100, 2),
            "average_iou": round(average_iou, 4),
            "average_iou_percent": round(average_iou * 100, 2),
            "average_positive_iou": round(average_positive_iou, 4),
            "average_positive_iou_percent": round(average_positive_iou * 100, 2),
            "max_iou": round(max_iou, 4),
            "max_iou_percent": round(max_iou * 100, 2),
            "iou_collision_threshold": round(self.iou_collision_threshold, 4),
            "learning_steps": self.learning_steps,
        }

    def save(self) -> None:
        if self.samples:
            with METRICS_CSV_FILE.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(self.samples[0].keys()))
                writer.writeheader()
                writer.writerows(self.samples)
        METRICS_JSON_FILE.write_text(json.dumps(self.calculate(), indent=2), encoding="utf-8")


class OnlineIoULearner:
    """Learns an IoU collision threshold automatically from gameplay.

    During gameplay, the model continuously learns from IoU collision samples.
    The longer the player plays, the more training examples are collected and
    the better the collision predictions can become.

    The game physics (circle collision) provide the automatic ground-truth
    label, so the player does not need to press 1 or 0.
    """

    def __init__(self) -> None:
        self.threshold = INITIAL_IOU_COLLISION_THRESHOLD
        self.samples: list[tuple[float, bool]] = []
        self.training_steps = 0
        self.best_balanced_accuracy = 0.0
        self.last_sample_time = 0.0
        self.sample_interval = 0.10
        self.max_samples = 1200

    def predict(self, iou_value: float) -> bool:
        return iou_value >= self.threshold

    def observe(
        self,
        iou_value: float,
        actual_collision: bool,
        now: float,
    ) -> bool:
        """Automatically add a gameplay sample and update the IoU threshold.

        Returns True when a new sample was recorded.
        """
        # Record normal frames at a controlled rate, but never skip a collision.
        if not actual_collision and now - self.last_sample_time < self.sample_interval:
            return False

        self.last_sample_time = now
        iou_value = float(np.clip(iou_value, 0.0, 1.0))
        self.samples.append((iou_value, bool(actual_collision)))
        if len(self.samples) > self.max_samples:
            self.samples = self.samples[-self.max_samples:]

        self.training_steps += 1

        # Refit periodically, and immediately whenever a real collision occurs.
        if self.training_steps % 8 != 0 and not actual_collision:
            return True

        values = np.asarray([value for value, _ in self.samples], dtype=np.float32)
        labels = np.asarray([actual for _, actual in self.samples], dtype=bool)

        # A useful threshold requires both collision and non-collision examples.
        if not labels.any() or labels.all():
            return True

        candidates = np.linspace(
            MIN_IOU_COLLISION_THRESHOLD,
            MAX_IOU_COLLISION_THRESHOLD,
            120,
            dtype=np.float32,
        )
        predictions = values[:, None] >= candidates[None, :]

        positives = labels[:, None]
        negatives = ~positives
        tp = np.sum(predictions & positives, axis=0)
        fn = np.sum((~predictions) & positives, axis=0)
        tn = np.sum((~predictions) & negatives, axis=0)
        fp = np.sum(predictions & negatives, axis=0)

        positive_recall = tp / np.maximum(1, tp + fn)
        negative_recall = tn / np.maximum(1, tn + fp)
        balanced_accuracy = (positive_recall + negative_recall) / 2.0

        best_index = int(np.argmax(balanced_accuracy))
        best_threshold = float(candidates[best_index])
        best_score = float(balanced_accuracy[best_index])

        # Smooth the update so the threshold changes gradually during play.
        self.threshold = (
            (1.0 - THRESHOLD_SMOOTHING) * self.threshold
            + THRESHOLD_SMOOTHING * best_threshold
        )
        self.threshold = float(np.clip(
            self.threshold,
            MIN_IOU_COLLISION_THRESHOLD,
            MAX_IOU_COLLISION_THRESHOLD,
        ))
        self.best_balanced_accuracy = max(
            self.best_balanced_accuracy,
            best_score,
        )
        return True


class FallingBall:
    def __init__(self, width: int, speed: float, previous_x: int | None = None) -> None:
        self.radius = random.randint(BALL_MIN_RADIUS, BALL_MAX_RADIUS)

        # Spawn across the complete screen, including the middle.
        # A random lane plus jitter gives balanced coverage without looking patterned.
        lane_count = 9
        lane = random.randrange(lane_count)
        lane_center = int((lane + 0.5) * width / lane_count)
        jitter = random.randint(-width // 18, width // 18)
        self.x = int(np.clip(lane_center + jitter, self.radius, width - self.radius))

        # Avoid repeatedly spawning in almost the same horizontal position.
        if previous_x is not None and abs(self.x - previous_x) < self.radius * 2:
            self.x = random.randint(self.radius, width - self.radius)

        self.y = -self.radius - random.randint(0, 55)
        self.speed = speed * random.uniform(0.86, 1.22)
        self.color = random.choice(BALL_COLORS)
        self.trail_length = random.randint(18, 42)

    def update(self, frame_scale: float) -> None:
        self.y += self.speed * frame_scale

    def draw(self, frame: np.ndarray) -> None:
        center = (int(self.x), int(self.y))

        # Neon pixel-style trail.
        trail_color = tuple(max(0, int(c * 0.55)) for c in self.color)
        cv2.line(
            frame,
            (center[0], center[1] - self.radius - self.trail_length),
            (center[0], center[1] - self.radius // 2),
            trail_color,
            max(3, self.radius // 4),
            cv2.LINE_8,
        )

        cv2.circle(frame, center, self.radius + 4, (65, 15, 90), -1, cv2.LINE_8)
        cv2.circle(frame, center, self.radius, self.color, -1, cv2.LINE_8)
        cv2.circle(frame, center, self.radius, (255, 220, 255), 2, cv2.LINE_8)
        shine = max(3, self.radius // 4)
        cv2.rectangle(
            frame,
            (center[0] - self.radius // 3, center[1] - self.radius // 2),
            (center[0] - self.radius // 3 + shine, center[1] - self.radius // 2 + shine),
            (255, 255, 255),
            -1,
        )


class BallColorGame:
    def __init__(self) -> None:
        # The camera is opened only after START is pressed.
        # This keeps the Main Menu as a real opening screen instead of
        # immediately showing the webcam.
        self.cap = None
        self.width = 960
        self.height = 540
        self.previous_gray = None

        self.state = "menu"
        self.start_button = (0, 0, 0, 0)
        self.restart_button=(0,0,0,0)
        self.menu_button=(0,0,0,0)
        self.mouse_clicked = False
        self.high_score = self.load_high_score()
        self.metrics = MetricsTracker()
        self.iou_learner = OnlineIoULearner()
        self.last_collision_prediction = False
        self.last_iou = 0.0
        self.metric_message = ""
        self.metric_message_until = 0.0

        # Match data.
        self.game_mode = 1
        self.player_names = ["", ""]
        self.player_scores = [0, 0]
        self.current_player = 0
        self.active_name_field = 0

        self.single_player_button = (0, 0, 0, 0)
        self.two_players_button = (0, 0, 0, 0)
        self.next_player_button = (0, 0, 0, 0)
        self.play_again_button = (0, 0, 0, 0)
        self.final_menu_button = (0, 0, 0, 0)

        self.reset_game()

        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self.mouse_callback)

    @staticmethod
    def prepare_gray(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (21, 21), 0)

    def load_high_score(self) -> int:
        try:
            return max(0, int(HIGH_SCORE_FILE.read_text(encoding="utf-8").strip()))
        except (FileNotFoundError, ValueError, OSError):
            return 0

    def save_high_score(self) -> None:
        try:
            HIGH_SCORE_FILE.write_text(str(self.high_score), encoding="utf-8")
        except OSError as error:
            print(f"Could not save high score: {error}")

    def reset_game(self) -> None:
        self.score = 0
        self.lives = START_LIVES
        self.balls: list[FallingBall] = []
        self.ball_speed = INITIAL_BALL_SPEED
        self.last_spawn_time = time.monotonic()
        self.last_frame_time = time.monotonic()
        self.invincible_until = 0.0
        self.player_position = [self.width // 2, self.height - 80]
        self.countdown_started_at = 0.0
        self.last_spawn_x: int | None = None
        self.last_collision_prediction = False
        self.last_iou = 0.0

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.state == "menu":
            x1, y1, x2, y2 = self.start_button
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.state = "mode_select"

        elif self.state == "mode_select":
            sx1, sy1, sx2, sy2 = self.single_player_button
            tx1, ty1, tx2, ty2 = self.two_players_button

            if sx1 <= x <= sx2 and sy1 <= y <= sy2:
                self.game_mode = 1
                self.player_names = ["", ""]
                self.player_scores = [0, 0]
                self.current_player = 0
                self.active_name_field = 0
                self.state = "name_entry"

            elif tx1 <= x <= tx2 and ty1 <= y <= ty2:
                self.game_mode = 2
                self.player_names = ["", ""]
                self.player_scores = [0, 0]
                self.current_player = 0
                self.active_name_field = 0
                self.state = "name_entry"

        elif self.state == "name_entry":
            if self.game_mode == 1:
                if 275 <= x <= 685 and 245 <= y <= 305:
                    self.active_name_field = 0
                elif 345 <= x <= 615 and 370 <= y <= 435:
                    if self.player_names[0].strip():
                        self.current_player = 0
                        self.player_scores = [0, 0]
                        self.begin_countdown()
            else:
                if 275 <= x <= 685 and 205 <= y <= 265:
                    self.active_name_field = 0
                elif 275 <= x <= 685 and 300 <= y <= 360:
                    self.active_name_field = 1
                elif 345 <= x <= 615 and 405 <= y <= 470:
                    if all(name.strip() for name in self.player_names):
                        self.current_player = 0
                        self.player_scores = [0, 0]
                        self.begin_countdown()

        elif self.state == "between_players":
            x1, y1, x2, y2 = self.next_player_button
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.current_player = 1
                self.begin_countdown()

        elif self.state == "final_results":
            px1, py1, px2, py2 = self.play_again_button
            mx1, my1, mx2, my2 = self.final_menu_button

            if px1 <= x <= px2 and py1 <= y <= py2:
                self.player_scores = [0, 0]
                self.current_player = 0
                self.begin_countdown()
            elif mx1 <= x <= mx2 and my1 <= y <= my2:
                self.close_camera()
                self.state = "menu"


    def open_camera(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            return True

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            self.cap = None
            return False

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (self.width, self.height))
        self.previous_gray = self.prepare_gray(frame)
        return True

    def close_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.previous_gray = None

    def begin_countdown(self) -> None:
        if not self.open_camera():
            self.state = "camera_error"
            self.mouse_clicked = False
            return
        self.reset_game()
        self.countdown_started_at = time.monotonic()
        self.state = "countdown"
        self.mouse_clicked = False

    def detect_player(self, frame: np.ndarray) -> tuple[int, int]:
        current_gray = self.prepare_gray(frame)
        difference = cv2.absdiff(self.previous_gray, current_gray)
        _, threshold = cv2.threshold(difference, 24, 255, cv2.THRESH_BINARY)
        threshold = cv2.dilate(threshold, None, iterations=3)

        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Use all meaningful moving regions as one body silhouette instead of
        # tracking a hand-sized contour. This makes the game respond to the
        # person's overall movement in front of the camera.
        valid_contours = [c for c in contours if cv2.contourArea(c) > 700]

        if valid_contours:
            points = np.vstack(valid_contours)
            x, y, w, h = cv2.boundingRect(points)
            if w * h > 4000:
                target_x = x + w // 2
                target_y = y + h // 2

                # Smooth full-body movement to reduce webcam jitter.
                self.player_position[0] = int(0.78 * self.player_position[0] + 0.22 * target_x)
                self.player_position[1] = int(0.78 * self.player_position[1] + 0.22 * target_y)

        self.previous_gray = current_gray
        self.player_position[0] = int(np.clip(self.player_position[0], PLAYER_RADIUS, self.width - PLAYER_RADIUS))
        self.player_position[1] = int(np.clip(self.player_position[1], PLAYER_RADIUS + 75, self.height - PLAYER_RADIUS))
        return self.player_position[0], self.player_position[1]

    @staticmethod
    def circles_collide(
        player_x: int,
        player_y: int,
        player_radius: int,
        ball: FallingBall,
    ) -> bool:
        distance = math.hypot(player_x - ball.x, player_y - ball.y)
        return distance < player_radius + ball.radius - 5

    @staticmethod
    def box_iou(
        box_a: tuple[float, float, float, float],
        box_b: tuple[float, float, float, float],
    ) -> float:
        """Return IoU between two boxes in (x1, y1, x2, y2) format."""
        x_left = max(box_a[0], box_b[0])
        y_top = max(box_a[1], box_b[1])
        x_right = min(box_a[2], box_b[2])
        y_bottom = min(box_a[3], box_b[3])

        intersection_width = max(0.0, x_right - x_left)
        intersection_height = max(0.0, y_bottom - y_top)
        intersection_area = intersection_width * intersection_height

        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        union_area = area_a + area_b - intersection_area

        return intersection_area / union_area if union_area > 0.0 else 0.0

    @staticmethod
    def circle_box(
        center_x: float,
        center_y: float,
        radius: float,
    ) -> tuple[float, float, float, float]:
        """Convert a circle to its surrounding bounding box."""
        return (
            center_x - radius,
            center_y - radius,
            center_x + radius,
            center_y + radius,
        )

    def update_game(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        elapsed = max(0.001, now - self.last_frame_time)
        self.last_frame_time = now
        frame_scale = min(2.3, elapsed * 60.0)

        player_x, player_y = self.detect_player(frame)

        # Increase difficulty gradually.
        self.ball_speed = min(MAX_BALL_SPEED, INITIAL_BALL_SPEED + self.score * 0.075)
        spawn_delay = max(0.30, SPAWN_INTERVAL - self.score * 0.006)

        if now - self.last_spawn_time >= spawn_delay:
            new_ball = FallingBall(self.width, self.ball_speed, self.last_spawn_x)
            self.last_spawn_x = new_ball.x
            self.balls.append(new_ball)
            self.last_spawn_time = now

        for ball in self.balls:
            ball.update(frame_scale)

        remaining_balls: list[FallingBall] = []
        collision_happened = False

        player_box = self.circle_box(
            player_x,
            player_y,
            PLAYER_RADIUS,
        )
        self.last_iou = max(
            (
                self.box_iou(
                    player_box,
                    self.circle_box(ball.x, ball.y, ball.radius),
                )
                for ball in self.balls
                if ball.y - ball.radius <= self.height
            ),
            default=0.0,
        )

        # The current learned IoU threshold predicts whether a collision occurred.
        self.last_collision_prediction = (
            now >= self.invincible_until
            and self.iou_learner.predict(self.last_iou)
        )

        # The game physics automatically provide the training label.
        # No 1/0 keyboard input is needed: every sampled gameplay moment trains
        # the IoU learner, so longer play creates more training examples.
        actual_collision_now = any(
            now >= self.invincible_until
            and ball.y - ball.radius <= self.height
            and self.circles_collide(player_x, player_y, PLAYER_RADIUS, ball)
            for ball in self.balls
        )

        if self.balls and now >= self.invincible_until:
            sample_recorded = self.iou_learner.observe(
                self.last_iou,
                actual_collision_now,
                now,
            )
            if sample_recorded:
                player_name = (
                    self.player_names[self.current_player]
                    or f"PLAYER {self.current_player + 1}"
                )
                self.metrics.record(
                    self.last_collision_prediction,
                    actual_collision_now,
                    player_name,
                    self.score,
                    self.last_iou,
                )
                self.metrics.iou_collision_threshold = self.iou_learner.threshold
                self.metrics.learning_steps = self.iou_learner.training_steps

        for ball in self.balls:
            if ball.y - ball.radius > self.height:
                self.score += 1
                if self.score > self.high_score:
                    self.high_score = self.score
                    self.save_high_score()
                continue

            # Collision checking is only executed in the playing state.
            if now >= self.invincible_until and self.circles_collide(
                player_x, player_y, PLAYER_RADIUS, ball
            ):
                collision_happened = True
                continue

            remaining_balls.append(ball)

        self.balls = remaining_balls

        if collision_happened:
            self.lives -= 1
            self.invincible_until = now + INVINCIBILITY_SECONDS
            self.balls.clear()
            self.last_spawn_time = now
            if self.lives <= 0:
                self.player_scores[self.current_player] = self.score
                self.high_score = max(self.high_score, self.score)
                self.save_high_score()
                self.close_camera()

                if self.game_mode == 1:
                    self.state = "final_results"
                elif self.current_player == 0:
                    self.state = "between_players"
                else:
                    self.state = "final_results"

        self.draw_game(frame, player_x, player_y, now)

    @staticmethod
    def pixel_text(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float,
                   color: tuple[int, int, int], thickness: int = 2,
                   shadow: tuple[int, int, int] = (70, 15, 100)) -> None:
        x, y = origin
        cv2.putText(frame, text, (x + 4, y + 5), cv2.FONT_HERSHEY_DUPLEX,
                    scale, shadow, thickness + 3, cv2.LINE_8)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, color, thickness, cv2.LINE_8)

    @classmethod
    def centered_pixel_text(
        cls,
        frame: np.ndarray,
        text: str,
        center_x: int,
        baseline_y: int,
        scale: float,
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)[0]
        cls.pixel_text(
            frame,
            text,
            (center_x - size[0] // 2, baseline_y),
            scale,
            color,
            thickness,
        )

    @staticmethod
    def draw_pixel_cloud(frame: np.ndarray, x: int, y: int, size: int = 8) -> None:
        light = (245, 150, 255)
        dark = (190, 70, 220)
        blocks = [(0,2),(1,1),(2,1),(3,2),(4,2),(1,2),(2,2),(2,0)]
        for bx, by in blocks:
            cv2.rectangle(frame, (x+bx*size, y+by*size),
                          (x+(bx+1)*size-1, y+(by+1)*size-1), light, -1)
        cv2.rectangle(frame, (x+size, y+2*size), (x+4*size-1, y+3*size-1), dark, 2)

    @staticmethod
    def draw_pixel_ball(frame: np.ndarray, center: tuple[int, int], radius: int,
                        color: tuple[int, int, int]) -> None:
        x, y = center
        step = max(4, radius // 5)
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_8)
        cv2.circle(frame, center, radius, (255, 210, 255), 3, cv2.LINE_8)
        cv2.rectangle(frame, (x-radius//3, y-radius//2),
                      (x-radius//3+step, y-radius//2+step), (255,255,255), -1)
        cv2.rectangle(frame, (x+radius//4, y+radius//5),
                      (x+radius//4+step, y+radius//5+step), (120,20,120), -1)

    def draw_panel(self, frame: np.ndarray) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (14, 12), (self.width - 14, 92), (78, 20, 122), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (14, 12), (self.width - 14, 92), (255, 215, 40), 3, cv2.LINE_8)

        player_name = self.player_names[self.current_player] or f"PLAYER {self.current_player + 1}"
        self.centered_pixel_text(
            frame,
            f"TURN: {player_name}",
            self.width // 2,
            34,
            0.47,
            (255, 220, 90),
            1,
        )

        self.pixel_text(frame, f"SCORE {self.score}", (30, 72), 0.62, (255,255,255), 2)
        self.pixel_text(frame, f"HIGH {self.high_score}", (220, 72), 0.62, (80,230,255), 2)
        self.pixel_text(frame, f"SPEED {self.ball_speed:.1f}", (430, 72), 0.62, (255,255,255), 2)
        self.pixel_text(frame, "LIVES", (680, 72), 0.60, (255,255,255), 2)

        for index in range(START_LIVES):
            color = (55, 70, 255) if index < self.lives else (80, 55, 95)
            self.draw_heart(frame, (800 + index * 43, 62), 12, color)


    @staticmethod
    def draw_heart(frame: np.ndarray, center: tuple[int, int], size: int, color: tuple[int, int, int]) -> None:
        x, y = center
        # Chunky pixel-style heart.
        unit = max(2, size // 4)
        pattern = [
            "0110110",
            "1111111",
            "1111111",
            "0111110",
            "0011100",
            "0001000",
        ]
        for row, line in enumerate(pattern):
            for col, bit in enumerate(line):
                if bit == "1":
                    cv2.rectangle(frame,
                                  (x + (col-3)*unit, y + (row-2)*unit),
                                  (x + (col-2)*unit-1, y + (row-1)*unit-1),
                                  color, -1)

    def draw_game(self, frame: np.ndarray, player_x: int, player_y: int, now: float) -> None:
        for ball in self.balls:
            ball.draw(frame)

        visible = now >= self.invincible_until or int(now * 10) % 2 == 0
        if visible:
            self.draw_pixel_ball(frame, (player_x, player_y), PLAYER_RADIUS, (245, 65, 175))
            cv2.circle(frame, (player_x, player_y), PLAYER_RADIUS, (255, 235, 255), 4, cv2.LINE_8)
            cv2.rectangle(frame, (player_x-17, player_y-11), (player_x-8, player_y-2), (30,15,45), -1)
            cv2.rectangle(frame, (player_x+8, player_y-11), (player_x+17, player_y-2), (30,15,45), -1)

        self.draw_panel(frame)

        self.pixel_text(
            frame,
            (
                f"AUTO-TRAIN  P=SAVE  "
                f"IoU={self.last_iou:.2f}  "
                f"TH={self.iou_learner.threshold:.2f}  "
                f"SAMPLES={self.iou_learner.training_steps}"
            ),
            (25, self.height - 18),
            0.38,
            (255, 255, 255),
            1,
        )
        if time.monotonic() < self.metric_message_until:
            self.centered_pixel_text(
                frame,
                self.metric_message,
                self.width // 2,
                125,
                0.50,
                (255, 225, 70),
                2,
            )

        if now < self.invincible_until:
            self.pixel_text(frame, "-1 LIFE!", (self.width // 2 - 105, 125), 1.0, (70,80,255), 3)

    def draw_menu(self, frame: np.ndarray) -> None:
        # Rich neon pixel-art menu. Camera stays closed on this screen.
        top = np.array([52, 8, 92], dtype=np.float32)
        bottom = np.array([126, 22, 154], dtype=np.float32)
        for y in range(self.height):
            t = y / max(1, self.height - 1)
            frame[y, :] = (top * (1 - t) + bottom * t).astype(np.uint8)

        # Outer neon frame.
        cv2.rectangle(frame, (10, 10), (self.width - 11, self.height - 11), (235, 70, 255), 3, cv2.LINE_8)
        cv2.rectangle(frame, (17, 17), (self.width - 18, self.height - 18), (80, 225, 255), 1, cv2.LINE_8)

        # Stars, sparkles, and colorful meteor streaks.
        stars = [
            (60, 55, (255, 230, 70)), (135, 120, (80, 230, 255)),
            (235, 55, (255, 100, 220)), (715, 62, (90, 255, 150)),
            (830, 115, (255, 190, 40)), (905, 62, (80, 220, 255)),
            (90, 285, (255, 120, 210)), (870, 260, (120, 255, 180)),
            (300, 315, (255, 220, 70)), (660, 305, (90, 220, 255)),
        ]
        for sx, sy, color in stars:
            cv2.rectangle(frame, (sx - 2, sy - 7), (sx + 2, sy + 7), color, -1)
            cv2.rectangle(frame, (sx - 7, sy - 2), (sx + 7, sy + 2), color, -1)

        for x1, y1, x2, y2, color in [
            (170, 80, 210, 38, (255, 85, 190)),
            (760, 100, 805, 48, (70, 220, 255)),
            (110, 220, 145, 180, (40, 255, 150)),
            (840, 210, 885, 165, (255, 185, 35)),
        ]:
            cv2.line(frame, (x1, y1), (x2, y2), color, 5, cv2.LINE_8)
            cv2.circle(frame, (x1, y1), 7, color, -1)

        self.draw_pixel_cloud(frame, 24, 74, 9)
        self.draw_pixel_cloud(frame, self.width - 180, 70, 9)

        # Decorative balls spread around the composition.
        self.draw_pixel_ball(frame, (115, 178), 25, (245, 65, 175))
        self.draw_pixel_ball(frame, (845, 178), 25, (20, 165, 255))
        self.draw_pixel_ball(frame, (170, 350), 21, (60, 220, 80))
        self.draw_pixel_ball(frame, (790, 350), 21, (210, 60, 210))

        # Centered title hierarchy.
        self.centered_pixel_text(frame, "COLOR BALL", self.width // 2, 92, 1.18, (80, 235, 255), 3)
        self.centered_pixel_text(frame, "GAME", self.width // 2, 195, 2.55, (35, 230, 255), 5)
        self.centered_pixel_text(frame, "MOVE YOUR BODY  •  DODGE THE BALLS", self.width // 2, 238, 0.63, (255, 255, 255), 2)

        # Main button.
        button_width, button_height = 330, 72
        x1 = self.width // 2 - button_width // 2
        y1 = 270
        x2, y2 = x1 + button_width, y1 + button_height
        self.start_button = (x1, y1, x2, y2)

        cv2.rectangle(frame, (x1 + 8, y1 + 9), (x2 + 8, y2 + 9), (45, 5, 70), -1)
        cv2.rectangle(frame, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), (80, 225, 255), 2, cv2.LINE_8)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 50, 165), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 225, 55), 4, cv2.LINE_8)
        self.centered_pixel_text(frame, "START GAME", self.width // 2, y1 + 48, 0.68, (255, 255, 255), 2)

        # Pixel ground and skyline to remove empty space.
        skyline_y = self.height - 92
        random.seed(17)
        for x in range(0, self.width, 38):
            h = random.randint(25, 68)
            cv2.rectangle(frame, (x, skyline_y - h), (x + 30, skyline_y), (43, 12, 76), -1)
            for wy in range(skyline_y - h + 8, skyline_y - 5, 13):
                for wx in range(x + 7, x + 27, 12):
                    cv2.rectangle(frame, (wx, wy), (wx + 4, wy + 5), random.choice([(255, 185, 45), (240, 75, 190), (65, 210, 255)]), -1)
        random.seed()

        cv2.rectangle(frame, (0, self.height - 72), (self.width, self.height), (24, 78, 87), -1)
        cv2.rectangle(frame, (0, self.height - 72), (self.width, self.height - 65), (45, 235, 115), -1)
        for x in range(0, self.width, 18):
            cv2.rectangle(frame, (x, self.height - 80 - (x % 3) * 3), (x + 8, self.height - 65), (35, 190, 100), -1)
            cv2.circle(frame, (x + 12, self.height - 70), 3, random.choice(BALL_COLORS), -1)

        # High-score card is drawn LAST so the skyline never covers it.
        card_width = 270
        card_height = 64
        card_x1 = self.width // 2 - card_width // 2
        card_y1 = 365
        card_x2 = card_x1 + card_width
        card_y2 = card_y1 + card_height

        # Strong shadow and layered neon borders.
        cv2.rectangle(
            frame,
            (card_x1 + 9, card_y1 + 10),
            (card_x2 + 9, card_y2 + 10),
            (25, 3, 45),
            -1,
        )
        cv2.rectangle(
            frame,
            (card_x1 - 5, card_y1 - 5),
            (card_x2 + 5, card_y2 + 5),
            (80, 225, 255),
            2,
            cv2.LINE_8,
        )
        cv2.rectangle(
            frame,
            (card_x1, card_y1),
            (card_x2, card_y2),
            (45, 7, 75),
            -1,
        )
        cv2.rectangle(
            frame,
            (card_x1, card_y1),
            (card_x2, card_y2),
            (255, 220, 45),
            4,
            cv2.LINE_8,
        )
        cv2.rectangle(
            frame,
            (card_x1 + 8, card_y1 + 8),
            (card_x2 - 8, card_y2 - 8),
            (205, 75, 255),
            2,
            cv2.LINE_8,
        )

        # Trophy made from simple pixel shapes so it renders on every computer.
        trophy_x = card_x1 + 24
        trophy_y = card_y1 + 18
        gold = (40, 220, 255)
        cv2.rectangle(frame, (trophy_x, trophy_y), (trophy_x + 20, trophy_y + 16), gold, -1)
        cv2.rectangle(frame, (trophy_x - 8, trophy_y + 3), (trophy_x, trophy_y + 15), gold, 3)
        cv2.rectangle(frame, (trophy_x + 20, trophy_y + 3), (trophy_x + 26, trophy_y + 15), gold, 3)
        cv2.rectangle(frame, (trophy_x + 8, trophy_y + 16), (trophy_x + 12, trophy_y + 26), gold, -1)
        cv2.rectangle(frame, (trophy_x + 3, trophy_y + 26), (trophy_x + 18, trophy_y + 31), gold, -1)

        self.centered_pixel_text(
            frame,
            "HIGH SCORE",
            self.width // 2 + 28,
            card_y1 + 24,
            0.48,
            (255, 225, 70),
            2,
        )
        self.centered_pixel_text(
            frame,
            str(self.high_score),
            self.width // 2 + 28,
            card_y1 + 52,
            0.74,
            (70, 240, 255),
            3,
        )

        self.centered_pixel_text(frame, "ESC  •  EXIT", self.width // 2, self.height - 25, 0.44, (245, 220, 255), 1)


    def draw_countdown(self, frame: np.ndarray) -> None:
        elapsed = time.monotonic() - self.countdown_started_at
        labels = ["3", "2", "1", "GO!"]
        index = min(3, int(elapsed))
        label = labels[index]

        overlay = np.zeros_like(frame)
        overlay[:] = (95, 18, 135)
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)
        cv2.rectangle(frame, (self.width//2-150, 115), (self.width//2+150, 405), (255,215,45), 5)
        scale = 4.5 if label != "GO!" else 3.0
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, scale, 8)[0]
        self.pixel_text(frame, label, ((self.width-size[0])//2, 305), scale,
                        (50,230,255), 8)
        self.centered_pixel_text(frame, "GET READY!", self.width // 2, 370, 0.78,
                                 (255,255,255), 2)

        if elapsed >= 4.0:
            self.previous_gray = self.prepare_gray(frame)
            self.last_frame_time = time.monotonic()
            self.last_spawn_time = time.monotonic()
            self.state = "playing"

    def draw_game_over(self, frame: np.ndarray) -> None:
        overlay = np.zeros_like(frame)
        overlay[:] = (65, 8, 105)
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)

        # Confetti fills the background.
        random.seed(self.score + self.high_score + 77)
        for _ in range(85):
            x = random.randint(20, self.width - 20)
            y = random.randint(20, self.height - 20)
            color = random.choice(BALL_COLORS + [(255, 225, 55), (255, 255, 255)])
            cv2.rectangle(frame, (x, y), (x + 4, y + 8), color, -1)
        random.seed()

        cv2.rectangle(frame, (150, 55), (810, 480), (255, 80, 220), 4, cv2.LINE_8)
        cv2.rectangle(frame, (160, 65), (800, 470), (45, 8, 78), -1)
        cv2.rectangle(frame, (170, 75), (790, 460), (80, 225, 255), 2, cv2.LINE_8)

        self.centered_pixel_text(frame, "GAME OVER!", self.width // 2, 155, 1.75, (50, 225, 255), 4)

        cv2.rectangle(frame, (270, 185), (690, 300), (70, 15, 110), -1)
        cv2.rectangle(frame, (270, 185), (690, 300), (210, 80, 255), 2)
        self.centered_pixel_text(frame, f"SCORE  {self.score}", self.width // 2, 230, 0.88, (255, 255, 255), 2)
        self.centered_pixel_text(frame, f"HIGH SCORE  {self.high_score}", self.width // 2, 278, 0.72, (80, 235, 255), 2)

        self.restart_button = (235, 335, 455, 400)
        self.menu_button = (505, 335, 725, 400)

        rx1, ry1, rx2, ry2 = self.restart_button
        mx1, my1, mx2, my2 = self.menu_button

        cv2.rectangle(frame, (rx1 + 6, ry1 + 7), (rx2 + 6, ry2 + 7), (35, 5, 65), -1)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (235, 50, 165), -1)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 225, 55), 3)
        self.centered_pixel_text(frame, "RESTART", (rx1 + rx2) // 2, ry1 + 43, 0.64, (255, 255, 255), 2)

        cv2.rectangle(frame, (mx1 + 6, my1 + 7), (mx2 + 6, my2 + 7), (35, 5, 65), -1)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), (35, 135, 235), -1)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), (80, 235, 255), 3)
        self.centered_pixel_text(frame, "MAIN MENU", (mx1 + mx2) // 2, my1 + 43, 0.57, (255, 255, 255), 2)

        self.centered_pixel_text(frame, "R: RESTART   •   M: MENU   •   Q: EXIT", self.width // 2, 438, 0.42, (245, 220, 255), 1)


    def draw_mode_select(self, frame: np.ndarray) -> None:
        top = np.array([48, 7, 88], dtype=np.float32)
        bottom = np.array([125, 18, 145], dtype=np.float32)
        for y in range(self.height):
            t = y / max(1, self.height - 1)
            frame[y, :] = (top * (1 - t) + bottom * t).astype(np.uint8)

        cv2.rectangle(frame, (14, 14), (self.width - 15, self.height - 15), (235, 70, 255), 3)
        cv2.rectangle(frame, (22, 22), (self.width - 23, self.height - 23), (80, 225, 255), 1)

        for x, y, color in [
            (85, 80, (255, 220, 55)), (170, 145, (70, 230, 255)),
            (805, 90, (255, 80, 210)), (875, 170, (80, 255, 150)),
            (110, 420, (255, 130, 60)), (850, 430, (150, 90, 255)),
        ]:
            cv2.rectangle(frame, (x - 2, y - 8), (x + 2, y + 8), color, -1)
            cv2.rectangle(frame, (x - 8, y - 2), (x + 8, y + 2), color, -1)

        self.centered_pixel_text(frame, "SELECT MODE", self.width // 2, 125, 1.45, (60, 230, 255), 3)
        self.centered_pixel_text(frame, "CHOOSE HOW YOU WANT TO PLAY", self.width // 2, 175, 0.54, (255, 255, 255), 2)

        self.single_player_button = (245, 225, 715, 300)
        self.two_players_button = (245, 335, 715, 410)

        for button, title, subtitle, fill, border in [
            (self.single_player_button, "SINGLE PLAYER", "PLAY ALONE AND BEAT THE HIGH SCORE", (235, 50, 165), (255, 225, 55)),
            (self.two_players_button, "TWO PLAYERS", "TAKE TURNS AND FIND THE WINNER", (35, 140, 235), (80, 235, 255)),
        ]:
            x1, y1, x2, y2 = button
            cv2.rectangle(frame, (x1 + 8, y1 + 9), (x2 + 8, y2 + 9), (25, 5, 50), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 3)
            self.centered_pixel_text(frame, title, self.width // 2, y1 + 33, 0.78, (255, 255, 255), 2)
            self.centered_pixel_text(frame, subtitle, self.width // 2, y1 + 59, 0.36, (245, 230, 255), 1)

        self.centered_pixel_text(frame, "CLICK A MODE TO CONTINUE", self.width // 2, 470, 0.42, (235, 220, 255), 1)

    def draw_name_entry(self, frame: np.ndarray) -> None:
        top = np.array([48, 7, 88], dtype=np.float32)
        bottom = np.array([125, 18, 145], dtype=np.float32)
        for y in range(self.height):
            t = y / max(1, self.height - 1)
            frame[y, :] = (top * (1 - t) + bottom * t).astype(np.uint8)

        cv2.rectangle(frame, (14, 14), (self.width - 15, self.height - 15), (235, 70, 255), 3)
        cv2.rectangle(frame, (22, 22), (self.width - 23, self.height - 23), (80, 225, 255), 1)

        for x, y, color in [
            (85, 80, (255, 220, 55)), (170, 145, (70, 230, 255)),
            (805, 90, (255, 80, 210)), (875, 170, (80, 255, 150)),
            (110, 420, (255, 130, 60)), (850, 430, (150, 90, 255)),
        ]:
            cv2.rectangle(frame, (x - 2, y - 8), (x + 2, y + 8), color, -1)
            cv2.rectangle(frame, (x - 8, y - 2), (x + 8, y + 2), color, -1)

        title = "SINGLE PLAYER" if self.game_mode == 1 else "TWO PLAYER MATCH"
        subtitle = "ENTER YOUR NAME" if self.game_mode == 1 else "ENTER BOTH NAMES"
        self.centered_pixel_text(frame, title, self.width // 2, 95, 1.15, (60, 230, 255), 3)
        self.centered_pixel_text(frame, subtitle, self.width // 2, 142, 0.60, (255, 255, 255), 2)

        if self.game_mode == 1:
            boxes = [(275, 245, 685, 305)]
            labels = ["PLAYER NAME"]
            start_button = (345, 370, 615, 435)
        else:
            boxes = [(275, 205, 685, 265), (275, 300, 685, 360)]
            labels = ["PLAYER 1", "PLAYER 2"]
            start_button = (345, 405, 615, 470)

        for index, (x1, y1, x2, y2) in enumerate(boxes):
            active = index == self.active_name_field
            border = (255, 225, 55) if active else (170, 80, 255)
            fill = (75, 18, 112) if active else (50, 10, 82)

            self.centered_pixel_text(frame, labels[index], self.width // 2, y1 - 18, 0.48, border, 1)
            cv2.rectangle(frame, (x1 + 6, y1 + 7), (x2 + 6, y2 + 7), (30, 5, 55), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 3)

            shown_name = self.player_names[index]
            color = (255, 255, 255)
            if not shown_name:
                shown_name = "TYPE NAME..."
                color = (150, 135, 170)

            self.centered_pixel_text(frame, shown_name, self.width // 2, y1 + 40, 0.68, color, 2)

        x1, y1, x2, y2 = start_button
        ready = self.player_names[0].strip() if self.game_mode == 1 else all(name.strip() for name in self.player_names)
        button_color = (235, 50, 165) if ready else (95, 65, 110)
        border_color = (255, 225, 55) if ready else (130, 110, 140)

        cv2.rectangle(frame, (x1 + 7, y1 + 8), (x2 + 7, y2 + 8), (30, 5, 55), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), button_color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 3)
        self.centered_pixel_text(frame, "START GAME" if self.game_mode == 1 else "START MATCH", self.width // 2, y1 + 43, 0.68, (255, 255, 255), 2)

        self.centered_pixel_text(
            frame,
            "TYPE NAME • ENTER TO START",
            self.width // 2,
            510,
            0.40,
            (235, 220, 255),
            1,
        )


    def draw_between_players(self, frame: np.ndarray) -> None:
        frame[:] = (78, 12, 118)

        for y in range(self.height):
            shade = int(25 * y / self.height)
            frame[y, :, 0] = np.clip(frame[y, :, 0] + shade, 0, 255)

        cv2.rectangle(frame, (120, 55), (840, 485), (245, 70, 230), 4)
        cv2.rectangle(frame, (132, 67), (828, 473), (45, 8, 75), -1)
        cv2.rectangle(frame, (145, 80), (815, 460), (80, 225, 255), 2)

        first_name = self.player_names[0] or "PLAYER 1"
        second_name = self.player_names[1] or "PLAYER 2"

        self.centered_pixel_text(frame, "ROUND 1 COMPLETE!", self.width // 2, 145, 1.25, (60, 230, 255), 3)
        self.centered_pixel_text(frame, first_name, self.width // 2, 215, 0.82, (255, 225, 70), 2)
        self.centered_pixel_text(frame, f"SCORE: {self.player_scores[0]}", self.width // 2, 270, 1.05, (255, 255, 255), 3)

        self.centered_pixel_text(frame, f"NEXT: {second_name}", self.width // 2, 325, 0.72, (255, 120, 220), 2)

        self.next_player_button = (315, 360, 645, 430)
        x1, y1, x2, y2 = self.next_player_button
        cv2.rectangle(frame, (x1 + 7, y1 + 8), (x2 + 7, y2 + 8), (30, 5, 55), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 140, 235), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 235, 255), 3)
        self.centered_pixel_text(frame, "PLAYER 2 START", self.width // 2, y1 + 46, 0.68, (255, 255, 255), 2)

        self.centered_pixel_text(frame, "PRESS ENTER OR CLICK", self.width // 2, 455, 0.43, (235, 220, 255), 1)

    def draw_final_results(self, frame: np.ndarray) -> None:
        frame[:] = (62, 8, 100)

        random.seed(self.player_scores[0] * 31 + self.player_scores[1] * 17 + 9)
        for _ in range(110):
            x = random.randint(15, self.width - 15)
            y = random.randint(15, self.height - 15)
            color = random.choice(BALL_COLORS + [(255, 225, 55), (255, 255, 255)])
            cv2.rectangle(frame, (x, y), (x + 4, y + 9), color, -1)
        random.seed()

        cv2.rectangle(frame, (105, 35), (855, 500), (245, 70, 230), 4)
        cv2.rectangle(frame, (118, 48), (842, 487), (42, 7, 70), -1)
        cv2.rectangle(frame, (132, 62), (828, 473), (80, 225, 255), 2)

        if self.game_mode == 1:
            name = self.player_names[0] or "PLAYER"
            score = self.player_scores[0]

            self.centered_pixel_text(frame, "GAME OVER!", self.width // 2, 125, 1.30, (255, 110, 220), 3)
            self.centered_pixel_text(frame, name, self.width // 2, 185, 0.82, (255, 225, 70), 2)

            cv2.rectangle(frame, (280, 220), (680, 335), (70, 15, 105), -1)
            cv2.rectangle(frame, (280, 220), (680, 335), (210, 80, 255), 3)
            self.centered_pixel_text(frame, f"SCORE: {score}", self.width // 2, 268, 0.95, (255, 255, 255), 3)
            self.centered_pixel_text(frame, f"HIGH SCORE: {self.high_score}", self.width // 2, 315, 0.66, (70, 240, 255), 2)

        else:
            score1, score2 = self.player_scores
            name1 = self.player_names[0] or "PLAYER 1"
            name2 = self.player_names[1] or "PLAYER 2"

            if score1 > score2:
                result_text = f"{name1} WINS!"
                winner_color = (60, 230, 255)
            elif score2 > score1:
                result_text = f"{name2} WINS!"
                winner_color = (60, 230, 255)
            else:
                result_text = "IT'S A DRAW!"
                winner_color = (255, 225, 70)

            self.centered_pixel_text(frame, "FINAL RESULTS", self.width // 2, 112, 1.02, (255, 120, 220), 3)
            self.centered_pixel_text(frame, result_text, self.width // 2, 170, 1.18, winner_color, 3)

            cards = [
                (175, 205, 445, 315, name1, score1, (235, 50, 165)),
                (515, 205, 785, 315, name2, score2, (35, 140, 235)),
            ]
            for x1, y1, x2, y2, name, score, color in cards:
                cv2.rectangle(frame, (x1 + 6, y1 + 7), (x2 + 6, y2 + 7), (25, 5, 50), -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 15, 105), -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                self.centered_pixel_text(frame, name, (x1 + x2) // 2, y1 + 38, 0.58, (255, 225, 70), 2)
                self.centered_pixel_text(frame, str(score), (x1 + x2) // 2, y1 + 88, 1.05, (255, 255, 255), 3)

        self.play_again_button = (220, 365, 455, 430)
        self.final_menu_button = (505, 365, 740, 430)

        px1, py1, px2, py2 = self.play_again_button
        mx1, my1, mx2, my2 = self.final_menu_button

        cv2.rectangle(frame, (px1 + 6, py1 + 7), (px2 + 6, py2 + 7), (25, 5, 50), -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (235, 50, 165), -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 225, 55), 3)
        self.centered_pixel_text(frame, "PLAY AGAIN", (px1 + px2) // 2, py1 + 43, 0.56, (255, 255, 255), 2)

        cv2.rectangle(frame, (mx1 + 6, my1 + 7), (mx2 + 6, my2 + 7), (25, 5, 50), -1)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), (35, 140, 235), -1)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), (80, 235, 255), 3)
        self.centered_pixel_text(frame, "MAIN MENU", (mx1 + mx2) // 2, my1 + 43, 0.56, (255, 255, 255), 2)

        self.centered_pixel_text(frame, "R: PLAY AGAIN • M: MENU", self.width // 2, 462, 0.42, (235, 220, 255), 1)


    def record_metric_label(self, actual_collision: bool) -> None:
        """Manual labels are no longer needed; training is automatic."""
        del actual_collision

    def print_and_save_metrics(self) -> None:
        self.metrics.save()
        r = self.metrics.calculate()
        
        print(f"Learned IoU threshold: {r['iou_collision_threshold']}")
        print(f"Online learning steps: {r['learning_steps']}")
        print(f"Best balanced accuracy: {self.iou_learner.best_balanced_accuracy:.3f}")
        print(f"Saved CSV : {METRICS_CSV_FILE}")
        print(f"Saved JSON: {METRICS_JSON_FILE}\n")

    def draw_camera_error(self, frame: np.ndarray) -> None:
        frame[:] = (20, 20, 30)
        cv2.putText(frame, "CAMERA ERROR", (self.width // 2 - 190, 210),
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, (50, 70, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, "Press M to return to Main Menu", (self.width // 2 - 230, 285),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 245), 2, cv2.LINE_AA)

    def run(self) -> None:
        try:
            while True:
                if self.state == "menu":
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    self.draw_menu(frame)

                elif self.state == "mode_select":
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    self.draw_mode_select(frame)

                elif self.state == "name_entry":
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    self.draw_name_entry(frame)

                elif self.state == "between_players":
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    self.draw_between_players(frame)

                elif self.state == "final_results":
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    self.draw_final_results(frame)

                elif self.state == "camera_error":
                    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    self.draw_camera_error(frame)

                else:
                    if self.cap is None:
                        self.state = "camera_error"
                        continue

                    ok, frame = self.cap.read()
                    if not ok:
                        self.close_camera()
                        self.state = "camera_error"
                        continue

                    frame = cv2.flip(frame, 1)
                    frame = cv2.resize(frame, (self.width, self.height))

                    if self.state == "countdown":
                        self.draw_countdown(frame)
                    elif self.state == "playing":
                        self.update_game(frame)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

                if self.state == "playing" and key == ord("p"):
                    self.print_and_save_metrics()

                if self.state == "name_entry":
                    if self.game_mode == 2 and key == 9:
                        self.active_name_field = 1 - self.active_name_field
                    elif key in (8, 127):
                        self.player_names[self.active_name_field] = self.player_names[self.active_name_field][:-1]
                    elif key in (10, 13):
                        if self.game_mode == 1:
                            if self.player_names[0].strip():
                                self.current_player = 0
                                self.player_scores = [0, 0]
                                self.begin_countdown()
                        else:
                            if all(name.strip() for name in self.player_names):
                                self.current_player = 0
                                self.player_scores = [0, 0]
                                self.begin_countdown()
                            else:
                                self.active_name_field = 1 if self.player_names[0].strip() else 0
                    elif 32 <= key <= 126:
                        char = chr(key)
                        current = self.player_names[self.active_name_field]
                        if len(current) < 14:
                            self.player_names[self.active_name_field] = current + char

                elif self.state == "between_players" and key in (10, 13, ord("n")):
                    self.current_player = 1
                    self.begin_countdown()

                elif self.state == "final_results":
                    if key == ord("r"):
                        self.player_scores = [0, 0]
                        self.current_player = 0
                        self.begin_countdown()
                    elif key == ord("m"):
                        self.close_camera()
                        self.state = "menu"

                elif self.state == "camera_error" and key == ord("m"):
                    self.state = "menu"

                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.high_score = max(self.high_score, self.score)
            self.save_high_score()
            self.print_and_save_metrics()
            self.close_camera()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        BallColorGame().run()
    except RuntimeError as error:
        print(error)
