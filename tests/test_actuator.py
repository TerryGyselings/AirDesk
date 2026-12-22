"""Tests de l'actionneur : clics épinglés (ClickAt), glisser (PressAt), boutons, sans toucher
à la vraie souris."""

from airdesk.actuator.base import Actuator, describe_click
from airdesk.actuator.screen import ScreenRect
from airdesk.interpretation.state_machine import (
    Click,
    ClickAt,
    MoveTo,
    Press,
    PressAt,
    Release,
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
