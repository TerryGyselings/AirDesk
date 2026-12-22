"""Interface commune des actionneurs."""

from __future__ import annotations

from airdesk.actuator.screen import ScreenRect
from airdesk.interpretation.state_machine import (
    Click,
    ClickAt,
    Event,
    KeyPress,
    Move,
    MoveTo,
    Press,
    PressAt,
    Release,
    Scroll,
)

# Libellés du mode simulation.
BUTTON_NAMES = {"left": "gauche", "right": "droit"}
ARROW_NAMES = {"left": "flèche gauche", "right": "flèche droite", "up": "flèche haut",
               "down": "flèche bas"}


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
    - Défilement (Scroll, en crans réels) : un ACCUMULATEUR garde les fractions, et l'on
      envoie des unités entières de molette. `wheel_resolution` = unités par cran : 120 pour
      la molette haute résolution de Windows (WHEEL_DELTA), 1 pour des crans entiers.
    """

    wheel_resolution = 1  # unités de molette par cran (voir wheel)

    def __init__(self, pixels_per_frame_width: float, screen: ScreenRect | None = None):
        self.gain = pixels_per_frame_width
        self.screen = screen
        self._rest_x = 0.0  # fractions de pixel accumulées, pour ne pas les perdre
        self._rest_y = 0.0
        self._wheel_rest_x = 0.0  # fractions d'unité de molette accumulées
        self._wheel_rest_y = 0.0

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
        elif isinstance(event, Scroll):
            self.scroll(event.dx, event.dy)
        elif isinstance(event, KeyPress):
            self.key(event.key)

    def scroll(self, dx_notches: float, dy_notches: float) -> None:
        """Crans réels -> unités entières de molette, avec accumulateur : 0,3 + 0,3 + 0,3 +
        0,3 cran font 1 cran entier (en crans) ou 36 + 36 + 36 + 36 unités (à 120 par cran),
        sans rien perdre."""
        fx = dx_notches * self.wheel_resolution + self._wheel_rest_x
        fy = dy_notches * self.wheel_resolution + self._wheel_rest_y
        ux = whole_units(fx)
        uy = whole_units(fy)
        self._wheel_rest_x = fx - ux
        self._wheel_rest_y = fy - uy
        if ux != 0 or uy != 0:
            self.wheel(ux, uy)

    def reset_scroll(self) -> None:
        """Oublie les fractions accumulées (fin d'un défilement)."""
        self._wheel_rest_x = 0.0
        self._wheel_rest_y = 0.0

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

    def wheel(self, units_x: int, units_y: int) -> None:
        """Molette : `units_x` / `units_y` en unités de `wheel_resolution` (y > 0 = haut,
        x > 0 = droite)."""
        raise NotImplementedError

    def key(self, name: str) -> None:
        """Pression (appui + relâchement) d'une flèche : "left", "right", "up", "down"."""
        raise NotImplementedError


def whole_units(value: float) -> int:
    """Partie entière vers zéro (le reste garde le signe), avec une tolérance pour les
    erreurs d'arrondi des nombres à virgule : 10 x 0,3 vaut 2,9999999... en machine, et
    doit donner 3 crans, pas 2."""
    if value >= 0:
        return int(value + 1e-9)
    return int(value - 1e-9)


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

    def key(self, name: str) -> None:
        print(f"[simulation] {ARROW_NAMES.get(name, name)}")

    def wheel(self, units_x: int, units_y: int) -> None:
        # Simulation en crans entiers (wheel_resolution = 1) : une ligne par cran cumulé.
        if units_y != 0:
            direction = "haut" if units_y > 0 else "bas"
            print(f"[simulation] défilement vertical : {abs(units_y)} cran(s) vers le "
                  f"{direction}")
        if units_x != 0:
            direction = "la droite" if units_x > 0 else "la gauche"
            print(f"[simulation] défilement horizontal : {abs(units_x)} cran(s) vers "
                  f"{direction}")
