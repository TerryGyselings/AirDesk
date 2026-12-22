"""Pilotage de la vraie souris avec pynput (Windows, macOS, Linux X11).

- macOS : autoriser le terminal (ou l'éditeur) dans
  Réglages Système > Confidentialité et sécurité > Accessibilité.
- Linux Wayland : l'injection d'événements est bloquée par le système ; lancer une session X11.
"""

from __future__ import annotations

from pynput.mouse import Button, Controller

from airdesk.actuator.base import Actuator
from airdesk.actuator.screen import ScreenRect

# Boutons de la machine à états -> boutons de pynput.
BUTTONS = {"left": Button.left, "right": Button.right}


class MouseActuator(Actuator):
    def __init__(self, pixels_per_frame_width: float, screen: ScreenRect | None = None):
        super().__init__(pixels_per_frame_width, screen)
        self._mouse = Controller()

    def move_by(self, dx_px: int, dy_px: int) -> None:
        self._mouse.move(dx_px, dy_px)

    def move_to(self, x_px: int, y_px: int) -> None:
        self._mouse.position = (x_px, y_px)

    def click(self, button: str = "left", count: int = 1) -> None:
        # count = 2 : pynput envoie deux clics rapides, que le système voit comme un
        # double-clic (même point, bien sous son délai de double-clic).
        self._mouse.click(BUTTONS[button], count)

    def press(self, button: str = "left") -> None:
        self._mouse.press(BUTTONS[button])

    def release(self, button: str = "left") -> None:
        self._mouse.release(BUTTONS[button])
