"""Tests de l'actionneur : clics épinglés (ClickAt), glisser (PressAt), boutons, sans toucher
à la vraie souris."""

import pytest

from airdesk.actuator import wheel_windows
from airdesk.actuator.base import Actuator, DryRunActuator, describe_click
from airdesk.actuator.screen import ScreenRect
from airdesk.interpretation.state_machine import (
    Click,
    ClickAt,
    KeyPress,
    MoveTo,
    Press,
    PressAt,
    Release,
    Scroll,
)


class RecordingActuator(Actuator):
    """Faux actionneur : enregistre les appels au lieu d'agir sur le système."""

    def __init__(self):
        super().__init__(1000, ScreenRect(0, 0, 1001, 501))  # pixels ronds : 0,5 -> 500
        self.calls = []

    def move_to(self, x_px, y_px):
        self.calls.append(("move_to", x_px, y_px))

    def click(self, button="left", count=1):
        self.calls.append(("click", button, count))

    def press(self, button="left"):
        self.calls.append(("press", button))

    def release(self, button="left"):
        self.calls.append(("release", button))


def test_click_at_goes_to_the_contact_point_clicks_then_follows_the_hand():
    """Ce que la machine émet pour un clic : ClickAt au point du contact, puis MoveTo vers
    la main. Le curseur fait un aller-retour, le bouton n'est jamais tenu."""
    a = RecordingActuator()
    a.apply(ClickAt(0.5, 0.5))
    a.apply(MoveTo(0.52, 0.5))
    assert a.calls == [("move_to", 500, 250), ("click", "left", 1), ("move_to", 520, 250)]


def test_right_click_and_double_click_buttons():
    a = RecordingActuator()
    a.apply(ClickAt(0.5, 0.5, "right", 1))
    a.apply(ClickAt(0.5, 0.5, "left", 2))
    assert a.calls == [("move_to", 500, 250), ("click", "right", 1),
                       ("move_to", 500, 250), ("click", "left", 2)]


def test_press_at_starts_a_drag_at_the_contact_point():
    a = RecordingActuator()
    a.apply(PressAt(0.5, 0.5))
    a.apply(MoveTo(0.6, 0.5))  # bouton enfoncé : c'est le glisser
    a.apply(Release())
    assert a.calls == [("move_to", 500, 250), ("press", "left"), ("move_to", 600, 250),
                       ("release", "left")]


def test_relative_clicks_do_not_move():
    a = RecordingActuator()
    a.apply(Click("right", 1))
    a.apply(Press())
    a.apply(Release())
    assert a.calls == [("click", "right", 1), ("press", "left"), ("release", "left")]


def test_dry_run_descriptions_are_in_french():
    assert describe_click("left", 1) == "clic gauche"
    assert describe_click("left", 2) == "double-clic gauche"
    assert describe_click("right", 1) == "clic droit"


# --- Défilement : accumulateur, molette haute résolution, simulation ---------------------------


class WheelRecorder(RecordingActuator):
    def __init__(self, resolution):
        super().__init__()
        self.wheel_resolution = resolution

    def wheel(self, units_x, units_y):
        self.calls.append(("wheel", units_x, units_y))


def test_notch_accumulator_keeps_the_fractions():
    """Crans entiers (pynput) : 0,3 cran par image -> un cran toutes les 3 à 4 images, rien
    de perdu."""
    a = WheelRecorder(resolution=1)
    for _ in range(10):
        a.apply(Scroll(0.0, -0.3))
    assert a.calls == [("wheel", 0, -1)] * 3  # -3,0 cran : 3 crans, reste 0
    assert a._wheel_rest_y == pytest.approx(0.0, abs=1e-9)


def test_high_resolution_sends_fractions_of_120():
    a = WheelRecorder(resolution=120)
    a.apply(Scroll(0.0, 0.25))  # un quart de cran = 30 unités
    a.apply(Scroll(-0.1, 0.0))  # -12 unités
    assert a.calls == [("wheel", 0, 30), ("wheel", -12, 0)]


def test_reset_scroll_forgets_the_fractions():
    a = WheelRecorder(resolution=1)
    a.apply(Scroll(0.0, 0.6))
    a.reset_scroll()
    a.apply(Scroll(0.0, 0.6))
    assert a.calls == []  # 0,6 puis 0,6 sans cumul : aucun cran entier


def test_dry_run_prints_the_simulated_scroll(capsys):
    a = DryRunActuator(1000)
    a.apply(Scroll(0.0, -2.0))
    a.apply(Scroll(1.0, 0.0))
    out = capsys.readouterr().out
    assert "défilement vertical : 2 cran(s) vers le bas" in out
    assert "défilement horizontal : 1 cran(s) vers la droite" in out


def test_windows_wheel_input_structure():
    """SendInput : mouseData est un DWORD ; -30 (molette vers le bas, quart de cran) est passé
    en complément à deux sur 32 bits."""
    down = wheel_windows.wheel_input(-30, horizontal=False)
    assert down.type == wheel_windows.INPUT_MOUSE
    assert down.u.mi.dwFlags == wheel_windows.MOUSEEVENTF_WHEEL
    assert down.u.mi.mouseData == 2**32 - 30
    right = wheel_windows.wheel_input(120, horizontal=True)
    assert right.u.mi.dwFlags == wheel_windows.MOUSEEVENTF_HWHEEL
    assert right.u.mi.mouseData == 120



# --- Flèches du clavier (défilement horizontal par défaut) -------------------------------------


class KeyRecorder(RecordingActuator):
    def key(self, name):
        self.calls.append(("key", name))


def test_key_press_is_sent_to_the_keyboard():
    a = KeyRecorder()
    a.apply(KeyPress("right"))
    a.apply(KeyPress("down"))
    assert a.calls == [("key", "right"), ("key", "down")]


def test_dry_run_prints_the_simulated_arrow(capsys):
    a = DryRunActuator(1000)
    a.apply(KeyPress("right"))
    a.apply(KeyPress("left"))
    out = capsys.readouterr().out
    assert "[simulation] flèche droite" in out
    assert "[simulation] flèche gauche" in out
