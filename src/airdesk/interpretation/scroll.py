"""Défilement à deux doigts, comme sur un pavé tactile : logique pure, sans E/S.

Trois briques, utilisées par la machine à états (state_machine.py) :

1. `scroll_posture` : la main fait-elle la posture « deux doigts » ? Index et majeur tendus
   (collés ou légèrement écartés), annulaire et auriculaire repliés, pouce LOIN de l'index et
   du majeur et qui ne s'en approche pas. C'est la posture du glisser à trois doigts, pouce
   écarté : seul le pouce distingue les deux gestes (voir docs/journal.md du 2026-12-22).
2. `ScrollTracker` : transforme le déplacement du point suivi (milieu des bouts de l'index
   et du majeur) en crans de molette. Bande morte (tremblement), verrouillage d'axe, gain,
   sens naturel.
3. `absorb_offset` / `clamp_offset` : à la sortie du défilement, le curseur figé est loin de
   la main ; l'écart se résorbe avec le mouvement de la main, sans retard ni saut.

Convention des crans (comme la molette de Windows) : dy > 0 = molette vers le haut (on
remonte dans la page, le contenu descend) ; dx > 0 = défilement vers la droite (le contenu
part à gauche). En sens naturel, le contenu suit la main : main qui monte -> contenu qui
monte -> dy < 0.
"""

from __future__ import annotations

import math

from airdesk.config import ScrollConfig

# Raisons d'un refus de la posture (colonne scroll_posture du log), dans l'ordre testé.
POSTURE_OK = "oui"
BLOCK_FINGERS_FOLDED = "doigts_replies"  # index ou majeur pas assez tendu
BLOCK_OTHERS_OPEN = "autres_ouverts"  # annulaire ou auriculaire tendu (main ouverte)
BLOCK_THUMB_NEAR = "pouce_proche"  # pouce près de l'index ou du majeur (pincement ?)
BLOCK_THUMB_CLOSING = "pouce_approche"  # pouce qui se rapproche (pincement qui commence)
BLOCK_V_SIGN = "doigts_ecartes"  # index et majeur trop écartés (un V)

AXIS_VERTICAL = "v"
AXIS_HORIZONTAL = "h"


def scroll_posture(features, closing_speed: float | None, cfg: ScrollConfig) -> str | None:
    """None si la main fait la posture « deux doigts », sinon la première condition qui
    manque (BLOCK_...). `closing_speed` : vitesse de fermeture pouce-index (règle F), None
    si inconnue (ne bloque pas)."""
    ext = features.finger_extensions
    if ext[0] < cfg.min_finger_extension or ext[1] < cfg.min_finger_extension:
        return BLOCK_FINGERS_FOLDED
    if ext[2] >= cfg.max_folded_extension or ext[3] >= cfg.max_folded_extension:
        return BLOCK_OTHERS_OPEN
    if features.pinch_ratio < cfg.min_thumb_distance or \
            features.pinch_middle < cfg.min_thumb_distance:
        return BLOCK_THUMB_NEAR
    if closing_speed is not None and closing_speed > cfg.max_thumb_closing_speed:
        return BLOCK_THUMB_CLOSING
    if features.index_middle_gap > cfg.max_index_middle_gap:
        return BLOCK_V_SIGN
    return None


class ScrollTracker:
    """Déplacement du point suivi -> crans de molette.

    - `start(point)` : nouvel ancrage (entrée en défilement, ou reprise après un débrayage) :
      aucun saut, on ne compte que le mouvement à partir d'ici.
    - Bande morte (`dead_zone`) : la position filtrée ne bouge que si la main s'écarte de plus
      de dead_zone ; elle suit alors la main en restant à dead_zone derrière. Le tremblement
      est supprimé, les mouvements lents restent (contrairement à un seuil de vitesse).
    - Verrouillage d'axe : rien n'est émis tant que le déplacement depuis l'ancrage reste
      sous `axis_lock_distance` ; au-delà, l'axe dominant est verrouillé jusqu'au prochain
      `start`, et l'on compte à partir du point de verrouillage (pas de bond au démarrage).
    - Changement d'axe (`relock_ratio`, 2026-12-22) : une fois l'axe verrouillé, on garde les
      derniers déplacements sur un parcours de `axis_lock_distance`. Si le mouvement sur
      l'autre axe y dépasse relock_ratio fois celui de l'axe verrouillé, on bascule (aucun
      cran pour cette image), puis on vide la fenêtre. Un arc, du bruit ou un aller-retour
      sur le même axe ne font pas basculer (voir tests/test_scroll.py).
    - Crans = déplacement sur l'axe (tailles de main) x `gain`, signe selon `natural`.

    Mode JOYSTICK (`cfg.mode`, défaut depuis le 2026-12-22) : le décalage de la main depuis
    l'ancre donne une VITESSE (voir joystick_rate), convertie en crans avec le temps réel
    entre deux images (indépendant de la cadence). Main tenue décalée vers le haut = le
    contenu monte en continu ; retour dans la zone morte = arrêt. Plus de retour à l'envers
    comme en pavé tactile (test réel : l'utilisateur gardait la posture pendant le retour,
    et les épisodes mélangeaient les deux sens). Verrouillage et changement d'axe sur le
    décalage, mêmes réglages.

    Les points sont en unités homogènes (x multiplié par l'aspect, comme y), `size` est la
    taille de main dans les mêmes unités.
    """

    def __init__(self, cfg: ScrollConfig):
        self.cfg = cfg
        self.axis: str | None = None
        self._anchor: tuple[float, float] | None = None
        self._filtered: tuple[float, float] | None = None
        self._last: tuple[float, float] | None = None  # position filtrée déjà convertie
        # Derniers déplacements (|dx|, |dy|), en tailles de main, depuis le verrouillage.
        self._recent: list[tuple[float, float]] = []
        self._last_t_ms: float | None = None  # joystick : instant de l'image précédente

    def start(self, point: tuple[float, float], keep_axis: bool = False,
              t_ms: float | None = None) -> None:
        """Nouvel ancrage (entrée en défilement)."""
        self._anchor = point
        self._filtered = point
        self._last = point
        self._recent = []
        self._last_t_ms = t_ms
        if not keep_axis:
            self.axis = None

    def resume(self, point: tuple[float, float], t_ms: float | None = None) -> None:
        """Reprise après un court trou de posture (pendant exit_grace_ms). Pavé tactile :
        nouvel ancrage (le mouvement fait pendant le trou ne compte pas), axe gardé.
        Joystick : même ancre (le décalage tenu garde sa vitesse), seul le temps repart."""
        if self.cfg.mode == "joystick" and self._anchor is not None:
            self._last_t_ms = t_ms
            return
        self.start(point, keep_axis=True, t_ms=t_ms)

    def update(self, point: tuple[float, float], size: float,
               t_ms: float | None = None) -> tuple[float, float]:
        """Crans (dx, dy) à émettre pour cette image (`t_ms` : instant de l'image, utilisé
        par le mode joystick)."""
        if self._anchor is None:
            self.start(point, t_ms=t_ms)
            return (0.0, 0.0)
        size = size if size > 1e-6 else 1e-6
        if self.cfg.mode == "joystick":
            return self._update_joystick(point, size, t_ms)
        self._filtered = dead_band(self._filtered, point, self.cfg.dead_zone * size)
        if self.axis is None:
            dx = self._filtered[0] - self._anchor[0]
            dy = self._filtered[1] - self._anchor[1]
            if math.hypot(dx, dy) / size < self.cfg.axis_lock_distance:
                return (0.0, 0.0)
            self.axis = AXIS_VERTICAL if abs(dy) >= abs(dx) else AXIS_HORIZONTAL
            self._last = self._filtered  # on compte à partir du point de verrouillage
            return (0.0, 0.0)
        move_x = (self._filtered[0] - self._last[0]) / size
        move_y = (self._filtered[1] - self._last[1]) / size
        self._last = self._filtered
        if self._relock(move_x, move_y):
            return (0.0, 0.0)  # basculement d'axe : pas de cran pour cette image
        sign = 1.0 if self.cfg.natural else -1.0
        if self.axis == AXIS_VERTICAL:
            # Image : y vers le bas. Main qui monte (move_y < 0), sens naturel : dy < 0.
            return (0.0, sign * move_y * self.cfg.gain)
        # Image en miroir : x vers la droite de l'utilisateur. Main vers la droite, sens
        # naturel : le contenu va à droite, on découvre la gauche : dx < 0.
        return (-sign * move_x * self.cfg.gain, 0.0)


    def _update_joystick(self, point, size: float, t_ms: float | None) -> tuple[float, float]:
        """Joystick : décalage depuis l'ancre -> vitesse -> crans pendant dt."""
        offset_x = (point[0] - self._anchor[0]) / size
        offset_y = (point[1] - self._anchor[1]) / size
        dt_s = 0.0
        if t_ms is not None and self._last_t_ms is not None:
            dt_s = max(0.0, (t_ms - self._last_t_ms) / 1000.0)
        self._last_t_ms = t_ms
        distance = math.hypot(offset_x, offset_y)
        if self.axis is None:
            if distance < self.cfg.axis_lock_distance:
                return (0.0, 0.0)
            self.axis = AXIS_VERTICAL if abs(offset_y) >= abs(offset_x) else AXIS_HORIZONTAL
        elif self.cfg.relock_ratio > 0 and distance >= self.cfg.axis_lock_distance:
            # Changement d'axe sur le décalage : l'autre composante domine nettement.
            if self.axis == AXIS_VERTICAL:
                locked, other = abs(offset_y), abs(offset_x)
            else:
                locked, other = abs(offset_x), abs(offset_y)
            if other > self.cfg.relock_ratio * locked:
                self.axis = AXIS_HORIZONTAL if self.axis == AXIS_VERTICAL else AXIS_VERTICAL
                return (0.0, 0.0)  # basculement : pas de cran pour cette image
        value = offset_y if self.axis == AXIS_VERTICAL else offset_x
        notches = joystick_rate(abs(value), self.cfg) * dt_s
        if notches == 0:
            return (0.0, 0.0)
        sign = 1.0 if self.cfg.natural else -1.0
        direction = 1.0 if value > 0 else -1.0
        if self.axis == AXIS_VERTICAL:
            # Main décalée vers le haut (value < 0), sens naturel : contenu qui monte, dy < 0.
            return (0.0, sign * direction * notches)
        # Main décalée vers la droite, sens naturel : dx < 0 (comme le pavé tactile).
        return (-sign * direction * notches, 0.0)

    def _relock(self, move_x: float, move_y: float) -> bool:
        """Ajoute le déplacement à la fenêtre glissante et bascule d'axe si l'autre axe y
        domine nettement. Renvoie True si l'axe vient de changer."""
        if self.cfg.relock_ratio <= 0 or (move_x == 0 and move_y == 0):
            return False
        self._recent.append((abs(move_x), abs(move_y)))
        # On ne garde que le dernier parcours de axis_lock_distance (au moins un déplacement).
        window = self.cfg.axis_lock_distance
        while len(self._recent) > 1 and path_length(self._recent[1:]) >= window:
            self._recent.pop(0)
        if path_length(self._recent) < self.cfg.axis_lock_distance:
            return False  # pas encore assez de parcours pour juger
        sum_x = 0.0
        sum_y = 0.0
        for dx, dy in self._recent:
            sum_x += dx
            sum_y += dy
        if self.axis == AXIS_VERTICAL:
            locked, other = sum_y, sum_x
        else:
            locked, other = sum_x, sum_y
        if other <= self.cfg.relock_ratio * locked:
            return False
        self.axis = AXIS_HORIZONTAL if self.axis == AXIS_VERTICAL else AXIS_VERTICAL
        self._recent = []
        return True


def joystick_rate(offset: float, cfg: ScrollConfig) -> float:
    """Vitesse de défilement (crans / s) pour un décalage `offset` (tailles de main, >= 0) :
    0 dans la zone morte, puis joystick_gain x (offset - zone morte) ^ joystick_exponent,
    plafonnée à joystick_max_rate. Un exposant > 1 donne de la précision près du centre
    (défilement lent) et de la vitesse loin (comme le « transfer function » des souris)."""
    excess = offset - cfg.joystick_dead_zone
    if excess <= 0:
        return 0.0
    return min(cfg.joystick_max_rate, cfg.joystick_gain * excess ** cfg.joystick_exponent)


def path_length(moves: list[tuple[float, float]]) -> float:
    """Longueur d'un parcours fait de déplacements (|dx|, |dy|)."""
    total = 0.0
    for dx, dy in moves:
        total += math.hypot(dx, dy)
    return total


def dead_band(filtered: tuple[float, float], point: tuple[float, float],
              width: float) -> tuple[float, float]:
    """Filtre à bande morte (hystérésis de position) : `filtered` ne bouge que si `point`
    s'en écarte de plus de `width`, et le suit alors à distance `width`."""
    dx = point[0] - filtered[0]
    dy = point[1] - filtered[1]
    distance = math.hypot(dx, dy)
    if distance <= width:
        return filtered
    k = (distance - width) / distance
    return (filtered[0] + k * dx, filtered[1] + k * dy)


def absorb_offset(offset: tuple[float, float], hand_move: tuple[float, float],
                  ratio: float) -> tuple[float, float]:
    """Écart curseur - main après le mouvement de la main `hand_move` (fractions d'écran).

    Le curseur affiché vaut main + écart ; il se déplace donc de hand_move + (variation de
    l'écart). Règles (validées le 2026-12-22) :
    - main immobile : l'écart ne change pas, le curseur ne bouge pas ;
    - seule la composante du mouvement de la main SUR L'AXE curseur-main résorbe l'écart, de
      `ratio` fois sa longueur (un mouvement perpendiculaire ne le change pas) ;
    - le curseur ne va jamais à l'opposé de la main : avec ratio <= 1, son déplacement garde
      un produit scalaire positif avec celui de la main (voir tests/test_scroll.py).
    """
    length = math.hypot(offset[0], offset[1])
    if length < 1e-12:
        return (0.0, 0.0)
    ux = offset[0] / length
    uy = offset[1] / length
    along = abs(hand_move[0] * ux + hand_move[1] * uy)
    reduction = min(length, ratio * along)
    new_length = length - reduction
    return (ux * new_length, uy * new_length)


def clamp_offset(hand: tuple[float, float], offset: tuple[float, float]
                 ) -> tuple[float, float]:
    """Garde la cible main + écart dans l'écran (0 à 1) : si elle sort, l'écart est réduit
    d'autant."""
    u = min(1.0, max(0.0, hand[0] + offset[0]))
    v = min(1.0, max(0.0, hand[1] + offset[1]))
    return (u - hand[0], v - hand[1])
