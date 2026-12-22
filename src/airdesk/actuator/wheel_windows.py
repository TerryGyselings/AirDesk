"""Molette haute résolution sous Windows, par SendInput (dépendance système : ici seulement).

Windows accepte des mouvements de molette en fractions de cran : `mouseData` est exprimé en
unités de WHEEL_DELTA = 120 par cran, et une valeur plus petite (par exemple 30 = un quart
de cran) donne un défilement fluide dans les applications qui le gèrent (navigateurs,
éditeurs récents) ; les autres cumulent jusqu'à 120. Sens de Windows :
- MOUSEEVENTF_WHEEL : valeur positive = molette vers le haut (on remonte dans la page) ;
- MOUSEEVENTF_HWHEEL : valeur positive = défilement vers la droite.
C'est la même convention que l'événement Scroll de la machine à états.

Référence : documentation Win32 de SendInput et MOUSEINPUT (Microsoft Learn).
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

WHEEL_DELTA = 120
INPUT_MOUSE = 0
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUTUNION(ctypes.Union):
    # MOUSEINPUT est le plus grand membre de l'union INPUT de Win32 : la taille est juste.
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def wheel_input(units: int, horizontal: bool) -> INPUT:
    """Structure INPUT d'un mouvement de molette de `units` (1/120 de cran, signé).

    mouseData est un DWORD (non signé) : une valeur négative est passée en complément à
    deux sur 32 bits, comme l'attend Windows."""
    flags = MOUSEEVENTF_HWHEEL if horizontal else MOUSEEVENTF_WHEEL
    mouse = MOUSEINPUT(0, 0, units & 0xFFFFFFFF, flags, 0, None)
    return INPUT(INPUT_MOUSE, _INPUTUNION(mi=mouse))


def available() -> bool:
    """Vrai si SendInput est utilisable (Windows)."""
    if sys.platform != "win32":
        return False
    try:
        return hasattr(ctypes.windll.user32, "SendInput")
    except (AttributeError, OSError):
        return False


def send_wheel(units_x: int, units_y: int) -> None:
    """Envoie la molette verticale puis horizontale (unités de 1/120 de cran)."""
    send = ctypes.windll.user32.SendInput
    if units_y != 0:
        event = wheel_input(units_y, horizontal=False)
        send(1, ctypes.byref(event), ctypes.sizeof(INPUT))
    if units_x != 0:
        event = wheel_input(units_x, horizontal=True)
        send(1, ctypes.byref(event), ctypes.sizeof(INPUT))
