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
    "deux": (0.60, 0.66, 0.0),  # défilement : pouce replié contre la paume, loin des doigts
}
# (posture, nombre d'images)
SCENARIO = [
    ("ouverte", 20), ("index", 8), ("ouverte", 12), ("majeur", 8), ("ouverte", 12),
    ("trois", 10), ("ouverte", 12),
]


def landmarks(posture: str, dx: float = 0.0, dy: float = 0.0):
    """Main verticale, doigts tendus, point de pointage (9) au centre de la zone (décalée de
    `dx`, `dy`). Posture « deux » : annulaire et auriculaire repliés vers la paume."""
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
    if posture == "deux":
        for i in (2, 3):  # annulaire et auriculaire repliés : bouts revenus vers la paume
            mcp, pip, dip, tip = fingers[i]
            pts[pip] = (columns[i], 0.55, 0.0)
            pts[dip] = (columns[i], 0.60, 0.0)
            pts[tip] = (columns[i], 0.62, 0.0)
    shifted = []
    for x, y, z in pts:
        shifted.append((x + dx, y + dy, z))
    return shifted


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

    frame_count = len(postures())  # remplacé par le test de reprise

    def frames(self):
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for i in range(self.frame_count):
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
    assert "[simulation] double-clic" not in out  # pincements brefs : pas d'appui long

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


# --- Reprise par la main dominante, les deux mains restant dans le champ ---------------------
# Rejoue le défaut du log 2026-12-22_16-07-43 (47 125 et 63 016 ms) : après la reprise par la
# droite, le suivi repassait en mode 1 main, MediaPipe renvoyait la gauche, la main pilote
# disparaissait 3 images sur 4.

LEFT_DX = -0.20  # main gauche de l'utilisateur, à gauche de l'image (en miroir)
RIGHT_DX = 0.15
# (main gauche présente, posture de la main droite ou None)
TAKEOVER_SCENARIO = (
    [(True, None)] * 25  # la gauche seule, ouverte : elle s'active (dominante absente)
    + [(True, "ouverte")] * 20  # la droite entre, ouverte : reprise après 300 ms
    + [(True, "ouverte")] * 20
    + [(True, "index")] * 8  # la droite clique, la gauche toujours là
    + [(True, "ouverte")] * 60  # 2 s avec les deux mains
)


class FakeMediaPipeTwoHands:
    """Comme MediaPipe : en mode 2 mains, toutes les mains ; en mode 1 main, UNE seule, celle
    qu'il suivait déjà (la gauche, vue la première)."""

    def __init__(self, *args, **kwargs):
        self.frame = 0
        self.tracked = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def detect(self, rgb, timestamp_ms, max_hands=None):
        left_present, right_posture = TAKEOVER_SCENARIO[self.frame]
        self.frame += 1
        hands = []
        if left_present:
            hands.append(Hand(landmarks("ouverte", LEFT_DX), "Right", 0.95))  # main gauche
        if right_posture is not None:
            hands.append(Hand(landmarks(right_posture, RIGHT_DX), "Left", 0.95))  # droite
        if max_hands == 2 or len(hands) <= 1:
            if hands and self.tracked is None:
                self.tracked = hands[0].handedness
            return hands
        for h in hands:
            if h.handedness == self.tracked:
                return [h]
        return [hands[0]]


def test_dominant_takeover_keeps_the_right_hand_without_holes(fake_system, monkeypatch, capsys):
    monkeypatch.setattr(app, "HandTracker", FakeMediaPipeTwoHands)
    monkeypatch.setattr(FakeCamera, "frame_count", len(TAKEOVER_SCENARIO))
    app.run(dry_run=True, show_preview=True, log=True, hand_side="right")
    assert "[simulation] clic gauche en" in capsys.readouterr().out
    with open(list(fake_system.glob("*.csv"))[0], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    takeover = None
    for i in range(len(rows)):
        if rows[i]["takeover"] == "1":
            takeover = i
    assert takeover is not None
    assert rows[takeover - 1]["pilot_side"] == "left"  # la gauche pilotait avant
    after = rows[takeover:]
    holes = []
    for row in after:
        if row["hand_present"] != "1" or row["pilot_side"] != "right":
            holes.append(row["timestamp_ms"])
    assert holes == []  # la droite pilote à chaque image, sans clignotement
    gestures = []
    for row in after:
        if row["gesture"]:
            gestures.append(row["gesture"])
    assert gestures == ["clic"]


# --- Défilement à deux doigts dans la vraie boucle ------------------------------------------
# (posture, décalage vertical de la main) : activation, posture deux doigts immobile
# (entrée en défilement), la main monte (le contenu suit : défilement vers le bas en sens
# naturel), sortie main ouverte, puis un clic pour vérifier que la souris marche encore.
SCROLL_SCENARIO = (
    [("ouverte", 0.0)] * 20
    + [("deux", 0.0)] * 8
    + [("deux", -0.008 * i) for i in range(1, 21)]
    # Sortie après exit_grace_ms (150 ms), puis post_exit_block_ms (400 ms) sans pincement.
    + [("ouverte", -0.16)] * 22
    + [("index", -0.16)] * 8
    + [("ouverte", -0.16)] * 10
)


class FakeScrollTracker:
    def __init__(self, *args, **kwargs):
        self.frame = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def detect(self, rgb, timestamp_ms, max_hands=None):
        posture, dy = SCROLL_SCENARIO[self.frame]
        self.frame += 1
        return [Hand(landmarks(posture, dy=dy), "Left", 0.95)]


def test_two_finger_scroll_in_the_main_loop(fake_system, monkeypatch, capsys):
    """Défilement façon pavé tactile : le contenu suit la main, le curseur aussi."""
    monkeypatch.setattr(app, "HandTracker", FakeScrollTracker)
    monkeypatch.setattr(FakeCamera, "frame_count", len(SCROLL_SCENARIO))
    app.run(dry_run=True, show_preview=True, log=True, hand_side="right")
    out = capsys.readouterr().out
    assert "[simulation] défilement vertical" in out
    assert "vers le bas" in out  # main qui monte, sens naturel : le contenu monte
    assert "vers le haut" not in out
    assert "[simulation] clic gauche en" in out  # la souris marche après le défilement
    with open(list(fake_system.glob("*.csv"))[0], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    scrolling = [r for r in rows if r["state"] == "defilement"]
    assert scrolling
    moving = [r for r in scrolling if "moveto" in r["events"]]
    assert len(moving) >= len(scrolling) - 9  # le curseur suit la main pendant le défilement
    assert any(r["scroll_axis"] == "v" for r in scrolling)
    assert sum(float(r["scroll_dy"] or 0) for r in rows) < 0
    assert all(r["scroll_dx"] == "" for r in rows)
    assert rows[len(rows) - 1]["state"] != "defilement"
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_log.py"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run([sys.executable, str(script),
                             str(list(fake_system.glob("*.csv"))[0])],
                            capture_output=True, text=True, encoding="utf-8", env=env,
                            timeout=60)
    assert result.returncode == 0, result.stderr
    assert "Défilements : 1" in result.stdout
    assert "délai entrée -> premier cran" in result.stdout


# --- Scénario mixte : trait vertical -> molette, traits horizontaux -> flèches ---------------
# (posture, décalage x, décalage y) ; entre les traits, main ouverte (débrayage). Deux traits
# horizontaux vers la gauche, longs (1 taille de main chacun) : une flèche par trait.
MIXED_SCENARIO = (
    [("ouverte", 0.0, 0.0)] * 20
    + [("deux", 0.0, 0.0)] * 8
    + [("deux", 0.0, -0.008 * i) for i in range(1, 21)]  # trait vertical vers le haut
    + [("ouverte", 0.0, -0.16)] * 20
    + [("deux", 0.0, -0.16)] * 8
    + [("deux", -0.008 * i, -0.16) for i in range(1, 26)]  # 1er trait vers la gauche
    + [("ouverte", -0.2, -0.16)] * 20  # main ouverte : débrayage
    + [("deux", -0.2, -0.16)] * 8
    + [("deux", -0.2 - 0.008 * i, -0.16) for i in range(1, 26)]  # 2e trait
    + [("ouverte", -0.4, -0.16)] * 10
)


class FakeMixedTracker(FakeScrollTracker):
    def detect(self, rgb, timestamp_ms, max_hands=None):
        posture, dx, dy = MIXED_SCENARIO[self.frame]
        self.frame += 1
        return [Hand(landmarks(posture, dx=dx, dy=dy), "Left", 0.95)]


def test_vertical_wheel_and_horizontal_arrows_in_the_main_loop(fake_system, monkeypatch,
                                                                 capsys):
    monkeypatch.setattr(app, "HandTracker", FakeMixedTracker)
    monkeypatch.setattr(FakeCamera, "frame_count", len(MIXED_SCENARIO))
    app.run(dry_run=True, show_preview=False, log=True, hand_side="right")
    out = capsys.readouterr().out
    assert "Défilement à deux doigts : vertical molette, horizontal flèches" in out
    assert "[simulation] défilement vertical" in out  # trait vertical : molette
    # Main vers la gauche : diapositive suivante ; une seule flèche par trait, 2 traits.
    assert out.count("[simulation] flèche droite") == 2
    assert "flèche gauche" not in out
    assert "défilement horizontal" not in out  # pas de molette horizontale
    with open(list(fake_system.glob("*.csv"))[0], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [r["scroll_key"] for r in rows if r["scroll_key"]]
    assert keys == ["right", "right"]
