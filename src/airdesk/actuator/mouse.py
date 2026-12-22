"""Pilotage de la vraie souris (et des flèches du clavier) avec pynput (Windows, macOS,
Linux X11).

- macOS : autoriser le terminal (ou l'éditeur) dans
  Réglages Système > Confidentialité et sécurité > Accessibilité.
- Linux Wayland : l'injection d'événements est bloquée par le système ; lancer une session X11.
"""

from __future__ import annotations

from pynput.keyboard import Controller as KeyboardController
from pynput.keyboard import Key
from pynput.mouse import Button, Controller

from airdesk.actuator import wheel_windows
from airdesk.actuator.base import Actuator
from airdesk.actuator.screen import ScreenRect

# Boutons de la machine à états -> boutons de pynput.
BUTTONS = {"left": Button.left, "right": Button.right}
# Flèches de la machine à états (défilement par flèches) -> touches de pynput.
ARROW_KEYS = {"left": Key.left, "right": Key.right, "up": Key.up, "down": Key.down}


class MouseActuator(Actuator):
    def __init__(self, pixels_per_frame_width: float, screen: ScreenRect | None = None):
        super().__init__(pixels_per_frame_width, screen)
        self._mouse = Controller()
        self._keyboard = KeyboardController()
        # Molette haute résolution par SendInput sous Windows (fractions de cran) ; sinon
        # pynput, par crans entiers (l'accumulateur de Actuator.scroll garde les fractions).
        self._high_resolution = wheel_windows.available()
        self.wheel_resolution = wheel_windows.WHEEL_DELTA if self._high_resolution else 1

    def key(self, name: str) -> None:
        # PowerPoint en diaporama et Canva ignorent la molette horizontale mais suivent les
        # flèches : défilement horizontal par flèches (scroll.horizontal_output).
        self._keyboard.press(ARROW_KEYS[name])
        self._keyboard.release(ARROW_KEYS[name])

    def wheel(self, units_x: int, units_y: int) -> None:
        if self._high_resolution:
            wheel_windows.send_wheel(units_x, units_y)
        else:
            self._mouse.scroll(units_x, units_y)  # pynput : y > 0 = haut, x > 0 = droite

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
