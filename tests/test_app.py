"""Test de fumée de la boucle principale (app.run) : caméra et détecteur de main simulés,
actionneur en simulation (--dry-run), avec et sans --log, avec --hand left.

Ce test manquait : le 2026-12-22, airdesk plantait dès la première image avec --log, car
app.py lisait un attribut de l'ancienne machine (anchor_distance). Les tests de la machine
seule ne couvrent pas le câblage de app.py.

Scénario (une image toutes les 33 ms) : main ouverte (activation), pincement pouce-index,
main ouverte, pincement pouce-majeur, main ouverte, pincement à trois doigts, main ouverte.
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import airdesk.app as app
from airdesk.actuator.screen import ScreenRect
from airdesk.capture.camera import Frame
from airdesk.perception.hand_tracker import Hand
from airdesk.session_log import SessionLog

WIDTH = 640
HEIGHT = 480
FRAME_MS = 33

# Bouts de l'index (8) et du majeur (12) de la main synthétique.
INDEX_TIP = (0.44, 0.35, 0.0)
MIDDLE_TIP = (0.50, 0.35, 0.0)
THUMB_OPEN = (0.30, 0.52, 0.0)
THUMB_POSITIONS = {
    "ouverte": THUMB_OPEN,
    "index": INDEX_TIP,  # pouce sur le bout de l'index
    "majeur": MIDDLE_TIP,  # pouce sur le bout du majeur
    "trois": (0.47, 0.35, 0.0),  # pouce entre les bouts de l'index et du majeur
}
# (posture, nombre d'images)
SCENARIO = [
    ("ouverte", 20), ("index", 8), ("ouverte", 12), ("majeur", 8), ("ouverte", 12),
    ("trois", 10), ("ouverte", 12),
]


def landmarks(posture: str):
    """Main verticale, doigts tendus, point de pointage (9) au centre de la zone."""
    pts = [(0.0, 0.0, 0.0)] * 21
    pts[0] = (0.50, 0.80, 0.0)
    columns = [0.44, 0.50, 0.56, 0.62]
    fingers = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    for i in range(4):
        mcp, pip, dip, tip = fingers[i]
        pts[mcp] = (columns[i], 0.60, 0.0)
        pts[pip] = (columns[i], 0.50, 0.0)
        pts[dip] = (columns[i], 0.45, 0.0)
        pts[tip] = (columns[i], 0.35, 0.0)
    pts[1] = (0.40, 0.72, 0.0)
    pts[2] = (0.36, 0.65, 0.0)
    pts[3] = (0.34, 0.58, 0.0)
    pts[4] = THUMB_POSITIONS[posture]
    return pts


def postures():
    sequence = []
    for posture, count in SCENARIO:
        sequence += [posture] * count
    return sequence


class FakeInfo:
    backend = "faux"
    width = WIDTH
    height = HEIGHT
    pixel_format = "BGR"
    fps = 30.0

    def summary(self) -> dict:
        return {"backend": "faux", "width": WIDTH, "height": HEIGHT}


class FakeCamera:
    """Remplace capture.Camera : un nombre fini d'images noires, puis fin du flux."""

    def __init__(self, *args, **kwargs):
        self.info = FakeInfo()
        self.attempts = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def frames(self):
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for i in range(len(postures())):
            yield Frame(bgr=image, rgb=image, timestamp_ms=i * FRAME_MS)


def make_fake_tracker(label: str):
    """Remplace perception.HandTracker. `label` : étiquette BRUTE de MediaPipe (« Left » =
    main droite de l'utilisateur, image en miroir)."""

    class FakeTracker:
        def __init__(self, *args, **kwargs):
            self.frame = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def detect(self, rgb, timestamp_ms, max_hands=None):
            posture = postures()[self.frame]
            self.frame += 1
            return [Hand(landmarks(posture), label, 0.95)]

    return FakeTracker


@pytest.fixture
def fake_system(monkeypatch, tmp_path):
    """Ni webcam, ni MediaPipe, ni fenêtre, ni API système ; logs dans tmp_path."""
    monkeypatch.setattr(app, "Camera", FakeCamera)
    monkeypatch.setattr(app, "detect_screen", lambda which: ScreenRect(0, 0, 1920, 1080))
    monkeypatch.setattr(app, "resolve_double_click_ms", lambda value: 500.0)
    monkeypatch.setattr(app.cv2, "imshow", lambda name, image: None)
    monkeypatch.setattr(app.cv2, "waitKey", lambda delay: -1)
    monkeypatch.setattr(app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(app, "SessionLog", lambda metadata: SessionLog(metadata, folder=tmp_path))
    return tmp_path


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("hand_side, label", [("right", "Left"), ("left", "Right")])
def test_main_loop_runs_the_three_pinches(fake_system, monkeypatch, capsys, log, hand_side,
                                          label):
    monkeypatch.setattr(app, "HandTracker", make_fake_tracker(label))
    app.run(dry_run=True, show_preview=True, log=log, hand_side=hand_side)
    out = capsys.readouterr().out
    assert "[simulation] clic gauche en" in out
    assert "[simulation] clic droit en" in out
    assert "début du glisser" in out
    assert "[simulation] bouton gauche relâché" in out
    assert "double-clic" not in out  # pincements brefs : pas d'appui long

    if log:
        logs = list(fake_system.glob("*.csv"))
        assert len(logs) == 1
        with open(logs[0], encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(postures())
        gestures = []
        for row in rows:
            if row["gesture"]:
                gestures.append(row["gesture"])
        assert gestures == ["clic", "clic droit", "glisser"]
        assert rows[-1]["pilot_side"] == hand_side
        # Le script d'analyse doit relire ce log du nouveau format sans planter.
        script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_log.py"
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        result = subprocess.run([sys.executable, str(script), str(logs[0])],
                                capture_output=True, text=True, encoding="utf-8", env=env,
                                timeout=60)
        assert result.returncode == 0, result.stderr
        assert "Gestes reconnus : clic 1, double-clic 0, clic droit 1, glisser 1" in result.stdout
