"""Test de fumée de scripts/record_gestures.py : la VRAIE boucle d'enregistrement du protocole
5, avec une fausse caméra et un faux suivi de main (aucune webcam, aucune fenêtre).

Ce test manquait : le 2026-12-22, le protocole 5 plantait dès la première image sans main
(une boucle sur les vitesses de fermeture écrasait la variable `tracker`).
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from airdesk.capture.camera import Frame
from airdesk.config import load_config
from airdesk.gesture_analysis import read_dataset
from airdesk.perception.hand_tracker import Hand
from airdesk.scroll_analysis import read_scroll_dataset, replay_all

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import record_gestures  # noqa: E402

WIDTH = 640
HEIGHT = 480
FRAME_MS = 33


class FakeInfo:
    width = WIDTH
    height = HEIGHT

    def summary(self) -> dict:
        return {"index": 0, "backend": "faux", "width": WIDTH, "height": HEIGHT}


class FakeCamera:
    """Images noires toutes les 33 ms, sans fin (comme Camera.frames())."""

    info = FakeInfo()

    def frames(self):
        t = 0
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        while True:
            yield Frame(bgr=image, rgb=image, timestamp_ms=t)
            t += FRAME_MS


def synthetic_landmarks(pinch: bool):
    """Main verticale (poignet en bas), pouce sur l'index si `pinch`."""
    pts = [(0.0, 0.0, 0.0)] * 21
    pts[0] = (0.50, 0.80, 0.0)
    columns = [0.44, 0.50, 0.55, 0.60]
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
    pts[4] = pts[8] if pinch else (0.30, 0.52, 0.0)
    return pts


class FakeTracker:
    """Une main droite (étiquette MediaPipe « Left ») sur deux images sur trois, pincée une
    fois sur deux ; la 3e image est SANS main : c'est le cas qui plantait."""

    def __init__(self):
        self.calls = 0

    def detect(self, rgb, timestamp_ms, max_hands=None):
        self.calls += 1
        if self.calls % 3 == 0:
            return []
        return [Hand(synthetic_landmarks(pinch=self.calls % 2 == 0), "Left", 0.9)]


@pytest.fixture
def session(tmp_path):
    plan = record_gestures.protocol_sequences(5, ["right", "left"])
    csv_path, metadata = record_gestures.record_session(
        cam=FakeCamera(), tracker=FakeTracker(), cfg=load_config(local_path=None), plan=plan,
        participant="P99", protocol=5, hands=["right", "left"], seconds=0.1,
        countdown_s=0.05, dataset_dir=tmp_path, pause_ms=50,
        display=lambda image: False, now=datetime(2026, 12, 22, 16, 0, 0),
    )
    return plan, csv_path, metadata


def test_protocol_5_records_every_sequence_with_all_columns(session):
    plan, csv_path, metadata = session
    assert csv_path.name == "2026-12-22_16-00-00.csv"
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert header == record_gestures.dataset_columns()
    for name in ("hand_side", "pinch_middle", "pinch_middle_3d", "closing_speed_middle",
                 "closing_speed_middle_3d", "x20", "z20"):
        assert name in header
    for row in rows[1:]:
        assert len(row) == len(header)  # même nombre de colonnes avec ou sans main

    records = []
    for row in rows[1:]:
        records.append(dict(zip(header, row, strict=True)))
    expected_labels = []
    for _, seq in plan:
        expected_labels.append(seq.label)
    labels = []
    for record in records:
        if record["label"] not in labels:
            labels.append(record["label"])
    assert labels == expected_labels  # 9 séquences main droite + 13 main gauche
    assert len(labels) == 22
    with_hand = [r for r in records if r["hand_present"] == "1"]
    without_hand = [r for r in records if r["hand_present"] == "0"]
    assert with_hand and without_hand  # les deux cas sont passés par la boucle
    assert with_hand[0]["hand_side"] == "right"
    assert with_hand[0]["pinch_middle"] != ""


def test_protocol_5_json_lists_the_completed_sequences(session):
    plan, csv_path, metadata = session
    saved = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["dataset"]["protocol_version"] == 5
    assert saved["dataset"]["hands"] == ["right", "left"]
    assert len(saved["dataset"]["completed"]) == len(plan)
    assert saved["dataset"]["completed"] == metadata["dataset"]["completed"]


def test_the_recorded_file_can_be_analysed(session):
    _, csv_path, _ = session
    samples = read_dataset(csv_path)
    assert any(s.hand_side == "right" and s.pinch_middle is not None for s in samples)


def test_run_phase_refuses_positional_arguments():
    with pytest.raises(TypeError):
        record_gestures.run_phase(iter([]), FakeTracker(), None, 1.0, None, 1, 1, 100, None)


# --- Protocole 6 : défilement à deux doigts --------------------------------------------------


def test_protocol_6_records_every_sequence_and_can_be_analysed(tmp_path):
    plan = record_gestures.protocol_sequences(6, ["right", "left"])
    assert len(plan) == 22  # 11 séquences par main
    csv_path, metadata = record_gestures.record_session(
        cam=FakeCamera(), tracker=FakeTracker(), cfg=load_config(local_path=None), plan=plan,
        participant="P99", protocol=6, hands=["right", "left"], seconds=0.1,
        countdown_s=0.05, dataset_dir=tmp_path, pause_ms=50,
        display=lambda image: False, now=datetime(2026, 12, 22, 17, 0, 0),
    )
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert "index_middle_gap" in header
    for row in rows[1:]:
        assert len(row) == len(header)
    assert len(metadata["dataset"]["completed"]) == 22
    assert metadata["dataset"]["protocol_version"] == 6
    labels = set()
    for row in rows[1:]:
        labels.add(row[0])
    assert "defil_vertical_profil_main_gauche" in labels
    assert "main_repos_profil_main_droite" in labels
    samples = read_scroll_dataset(csv_path)
    replays = replay_all(samples, load_config(local_path=None).pinch,
                         load_config(local_path=None).fingers,
                         load_config(local_path=None).scroll)
    assert len(replays) == 22
