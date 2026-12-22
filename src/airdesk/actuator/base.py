"""Interface commune des actionneurs."""

from __future__ import annotations

from airdesk.actuator.screen import ScreenRect
from airdesk.interpretation.state_machine import (
    Click,
    ClickAt,
    Event,
    Move,
    MoveTo,
    Press,
    PressAt,
    Release,
)

# Libellés du mode simulation.
BUTTON_NAMES = {"left": "gauche", "right": "droit"}


class Actuator:
    """Classe de base : convertit les événements en pixels, puis délègue.

    - Pointage relatif (Move, comme un pavé tactile) : un déplacement de la main sur toute la
      largeur de l'image déplace le curseur de `pixels_per_frame_width` pixels.
    - Pointage absolu (MoveTo) : une fraction de l'écran (0 à 1) devient une position en
      pixels de `screen`.
    - Clic épinglé (ClickAt) : le curseur est placé au point du contact, puis le clic
      complet (appui + relâchement, `count` fois) est envoyé. La machine à états émet juste
      après un MoveTo vers la main : le curseur fait un aller-retour instantané.
    - Début de glisser (PressAt) : curseur au point du contact, puis bouton enfoncé ; les
      MoveTo suivants déplacent le curseur bouton enfoncé (c'est le glisser).
    """

    def __init__(self, pixels_per_frame_width: float, screen: ScreenRect | None = None):
        self.gain = pixels_per_frame_width
        self.screen = screen
        self._rest_x = 0.0  # fractions de pixel accumulées, pour ne pas les perdre
        self._rest_y = 0.0

    def to_pixels(self, u: float, v: float) -> tuple[int, int]:
        if self.screen is None:
            raise RuntimeError("Pointage absolu sans écran : passer `screen` à l'actionneur.")
        return self.screen.to_pixels(u, v)

    def apply(self, event: Event) -> None:
        if isinstance(event, Move):
            fx = event.dx * self.gain + self._rest_x
            fy = event.dy * self.gain + self._rest_y
            px = int(fx)
            py = int(fy)
            self._rest_x = fx - px
            self._rest_y = fy - py
            if px != 0 or py != 0:
                self.move_by(px, py)
        elif isinstance(event, MoveTo):
            x, y = self.to_pixels(event.u, event.v)
            self.move_to(x, y)
        elif isinstance(event, Click):
            self.click(event.button, event.count)
        elif isinstance(event, ClickAt):
            x, y = self.to_pixels(event.u, event.v)
            self.click_at(x, y, event.button, event.count)
        elif isinstance(event, Press):
            self.press(event.button)
        elif isinstance(event, Release):
            self.release(event.button)
        elif isinstance(event, PressAt):
            x, y = self.to_pixels(event.u, event.v)
            self.press_at(x, y)

    def click_at(self, x_px: int, y_px: int, button: str = "left", count: int = 1) -> None:
        """Clic complet au point épinglé : on y place le curseur, puis on clique."""
        self.move_to(x_px, y_px)
        self.click(button, count)

    def press_at(self, x_px: int, y_px: int) -> None:
        """Bouton gauche enfoncé au point du contact (début d'un glisser)."""
        self.move_to(x_px, y_px)
        self.press("left")

    # À implémenter par chaque actionneur concret.
    def move_by(self, dx_px: int, dy_px: int) -> None:
        raise NotImplementedError

    def move_to(self, x_px: int, y_px: int) -> None:
        raise NotImplementedError

    def click(self, button: str = "left", count: int = 1) -> None:
        raise NotImplementedError

    def press(self, button: str = "left") -> None:
        raise NotImplementedError

    def release(self, button: str = "left") -> None:
        raise NotImplementedError


def describe_click(button: str, count: int) -> str:
    """("left", 2) -> "double-clic gauche" (mode simulation)."""
    name = "clic"
    if count == 2:
        name = "double-clic"
    elif count > 2:
        name = f"{count} clics"
    return f"{name} {BUTTON_NAMES.get(button, button)}"


class DryRunActuator(Actuator):
    """N'agit pas sur le système : affiche seulement les actions. Pour tester sans risque."""

    def move_by(self, dx_px: int, dy_px: int) -> None:
        pass  # trop verbeux à afficher à 30 images/s

    def move_to(self, x_px: int, y_px: int) -> None:
        pass

    def click(self, button: str = "left", count: int = 1) -> None:
        print(f"[simulation] {describe_click(button, count)}")

    def press(self, button: str = "left") -> None:
        print(f"[simulation] bouton {BUTTON_NAMES.get(button, button)} enfoncé")

    def release(self, button: str = "left") -> None:
        print(f"[simulation] bouton {BUTTON_NAMES.get(button, button)} relâché")

    def click_at(self, x_px: int, y_px: int, button: str = "left", count: int = 1) -> None:
        print(f"[simulation] {describe_click(button, count)} en ({x_px}, {y_px})")

    def press_at(self, x_px: int, y_px: int) -> None:
        print(f"[simulation] bouton gauche enfoncé en ({x_px}, {y_px}) : début du glisser")
