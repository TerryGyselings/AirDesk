"""Dessine le squelette des mains, la zone d'interaction et l'état du système."""

from __future__ import annotations

import cv2
import numpy as np

from airdesk.config import ZoneConfig
from airdesk.interpretation.features import HandFeatures
from airdesk.interpretation.state_machine import State
from airdesk.perception.hand_tracker import Hand

# Os de la main : paires de points à relier.
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # pouce
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # majeur
    (9, 13), (13, 14), (14, 15), (15, 16),   # annulaire
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # auriculaire + paume
]

# Couleurs BGR par état.
STATE_COLORS = {
    State.IDLE: (160, 160, 160),
    State.ACTIVE: (80, 200, 80),
    State.DECIDING: (0, 255, 255),
    State.HOLDING: (0, 200, 255),
    State.DRAGGING: (255, 120, 0),
    State.SCROLLING: (255, 0, 200),
}
AXIS_NAMES = {"v": "vertical", "h": "horizontal"}
RING_COLOR = (0, 200, 255)  # anneau d'appui long (double-clic)
RING_RADIUS = 28
LABEL_COLOR = (255, 255, 255)
SIDE_NAMES = {"right": "droite", "left": "gauche"}
IGNORED_COLOR = (110, 110, 110)  # main visible sans rôle
SUPPORT_COLOR = (170, 130, 90)  # main d'appoint (bleu-gris), sans effet pour l'instant
ZONE_COLOR = (255, 255, 0)


def draw_hand(image: np.ndarray, hand: Hand, color: tuple[int, int, int]) -> None:
    h, w = image.shape[:2]
    pts = []
    for lm in hand.landmarks:
        pts.append((int(lm[0] * w), int(lm[1] * h)))
    for a, b in BONES:
        cv2.line(image, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(image, p, 4, (255, 255, 255), -1)


def draw_hold_ring(image: np.ndarray, point: tuple[float, float], progress: float) -> None:
    """Anneau d'appui long : un cercle fin, et un arc qui se remplit de 0 à 360° (en partant
    du haut) à mesure que le pincement pouce-index est tenu."""
    h, w = image.shape[:2]
    center = (int(point[0] * w), int(point[1] * h))
    cv2.circle(image, center, RING_RADIUS, (90, 90, 90), 2)
    end_angle = -90 + 360 * min(1.0, progress)
    cv2.ellipse(image, center, (RING_RADIUS, RING_RADIUS), 0, -90, end_angle, RING_COLOR, 5)


def draw_gesture_label(image: np.ndarray, label: str) -> None:
    """Geste reconnu, en grand en bas de l'image (police OpenCV : sans accents)."""
    h, w = image.shape[:2]
    text = ascii_text(label).upper()
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
    org = ((w - tw) // 2, h - 30)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 7)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, LABEL_COLOR, 3)


def ascii_text(text: str) -> str:
    """La police d'OpenCV n'a pas d'accents : « décision » -> « decision »."""
    return text.replace("é", "e").replace("è", "e").replace("à", "a")


def draw_debug(
    image: np.ndarray,
    hands: list[Hand],
    selected: int | None,
    features: HandFeatures | None,
    state: State,
    fps: float,
    processing_ms: float,
    zone: ZoneConfig | None = None,
    support: int | None = None,
    gesture_label: str = "",
    hold_progress: float = 0.0,
    contact_point: tuple[float, float] | None = None,
    pilot_side: str | None = None,
    dominant_side: str = "right",
    scroll_axis: str = "",
    scroll_point: tuple[float, float] | None = None,
) -> np.ndarray:
    """`hands` : toutes les mains détectées ; `selected` : indice de la main pilote ;
    `support` : indice de la main d'appoint (sans effet pour l'instant).

    `zone` : zone d'interaction, dessinée pour savoir où placer la main.
    `gesture_label` : geste reconnu (« clic », « double-clic », « clic droit », « glisser »),
    affiché en grand. `hold_progress` (0 à 1) : anneau qui se remplit pendant le maintien du
    pincement pouce-index, autour de `contact_point` (fractions de l'image) ; plein = le
    double-clic est parti. `pilot_side` / `dominant_side` : quelle main pilote.
    `scroll_axis` : axe verrouillé du défilement ("v", "h", "" = pas encore choisi).
    `scroll_point` : point suivi du défilement, en fractions de l'image (dessiné pendant le
    défilement).
    """
    h, w = image.shape[:2]
    color = STATE_COLORS[state]

    if zone is not None:
        top_left = (int(zone.left * w), int(zone.top * h))
        bottom_right = (int(zone.right * w), int(zone.bottom * h))
        cv2.rectangle(image, top_left, bottom_right, ZONE_COLOR, 1)

    for i in range(len(hands)):
        if i == selected:
            draw_hand(image, hands[i], color)
        elif i == support:
            draw_hand(image, hands[i], SUPPORT_COLOR)
        else:
            draw_hand(image, hands[i], IGNORED_COLOR)

    lines = [
        f"Etat : {ascii_text(state.value)}",
        f"{fps:.0f} img/s   traitement {processing_ms:.0f} ms",
    ]
    if features is not None:
        lines.append(
            f"index {features.pinch_ratio:.2f}   majeur {features.pinch_middle:.2f}"
            f"   doigts replies {features.folded_fingers}"
        )
    else:
        lines.append("aucune main suivie")
    if len(hands) > 1:
        lines.append(f"{len(hands)} mains : seule la main pilote agit")
    if pilot_side is not None and dominant_side in SIDE_NAMES:
        if pilot_side == dominant_side:
            lines.append(f"main {SIDE_NAMES.get(pilot_side, pilot_side)} (dominante)")
        else:
            lines.append(f"main {SIDE_NAMES.get(pilot_side, pilot_side)} (dominante absente)")
    if state == State.IDLE:
        lines.append("Main ouverte dans le cadre pour activer")
    if state == State.SCROLLING:
        lines.append("defilement - " + AXIS_NAMES.get(scroll_axis, "(axe a choisir)"))
        if scroll_point is not None:
            center = (int(scroll_point[0] * w), int(scroll_point[1] * h))
            cv2.circle(image, center, 10, STATE_COLORS[State.SCROLLING], 3)

    if contact_point is not None and hold_progress > 0:
        draw_hold_ring(image, contact_point, hold_progress)
    if gesture_label:
        draw_gesture_label(image, gesture_label)

    y = 30
    for text in lines:
        cv2.putText(image, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(image, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y += 30
    return image
