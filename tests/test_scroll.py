"""Tests du défilement à deux doigts (interpretation/scroll.py) : posture, suivi du point
(bande morte, verrouillage d'axe, gain, sens), écart du curseur à la sortie."""

import math

import pytest

from airdesk.config import ScrollConfig
from airdesk.interpretation.features import HandFeatures
from airdesk.interpretation.scroll import (
    AXIS_HORIZONTAL,
    AXIS_VERTICAL,
    BLOCK_FINGERS_FOLDED,
    BLOCK_OTHERS_OPEN,
    BLOCK_THUMB_CLOSING,
    BLOCK_THUMB_NEAR,
    BLOCK_V_SIGN,
    ScrollTracker,
    absorb_offset,
    clamp_offset,
    dead_band,
    scroll_posture,
)

CFG = ScrollConfig()


def hand(extensions, pinch_ratio=0.9, pinch_middle=0.9, gap=0.3) -> HandFeatures:
    folded = 0
    for value in extensions:
        if value < 0.8:
            folded += 1
    return HandFeatures(
        hand_size=0.2, pinch_ratio=pinch_ratio, extended_fingers=4 - folded,
        open_palm=folded == 0, finger_extensions=extensions, index_extension=extensions[0],
        folded_fingers=folded, finger_extensions_3d=extensions,
        index_extension_3d=extensions[0], folded_fingers_3d=folded, pinch_seg=pinch_ratio,
        pinch_seg_68=pinch_ratio, palm_width=0.8, palm_facing=1.0, pinch_ratio_3d=pinch_ratio,
        pinch_middle=pinch_middle, pinch_middle_3d=pinch_middle, index_middle_gap=gap,
    )


TWO_FINGERS = hand((1.1, 1.1, 0.3, 0.3))


# --- Posture -----------------------------------------------------------------------------


def test_two_fingers_is_the_scroll_posture():
    assert scroll_posture(TWO_FINGERS, closing_speed=0.0, cfg=CFG) is None
    assert scroll_posture(TWO_FINGERS, closing_speed=None, cfg=CFG) is None  # inconnue


@pytest.mark.parametrize("features, reason", [
    (hand((1.1, 1.1, 1.1, 1.1)), BLOCK_OTHERS_OPEN),  # main ouverte
    (hand((0.3, 0.3, 0.3, 0.3), pinch_ratio=0.3, pinch_middle=0.4), BLOCK_FINGERS_FOLDED),
    (hand((1.0, 1.0, 0.3, 0.3), pinch_ratio=0.1, pinch_middle=0.1), BLOCK_THUMB_NEAR),  # 3 d.
    (hand((1.1, 1.1, 0.3, 0.3), pinch_ratio=0.1), BLOCK_THUMB_NEAR),  # pincement index
    (hand((1.1, 1.1, 0.3, 0.3), pinch_middle=0.1), BLOCK_THUMB_NEAR),  # pincement majeur
    (hand((1.1, 1.1, 0.3, 0.3), gap=0.9), BLOCK_V_SIGN),  # V franc
])
def test_other_postures_are_refused(features, reason):
    assert scroll_posture(features, closing_speed=0.0, cfg=CFG) == reason


def test_thumb_closing_in_is_a_pinch_starting_not_a_scroll():
    assert scroll_posture(TWO_FINGERS, closing_speed=1.5, cfg=CFG) == BLOCK_THUMB_CLOSING


# --- Suivi du point -------------------------------------------------------------------------

SIZE = 0.2


def track(points, cfg=CFG):
    tracker = ScrollTracker(cfg)
    tracker.start(points[0])
    out = []
    for p in points[1:]:
        out.append(tracker.update(p, SIZE))
    return tracker, out


def total(out):
    sx = 0.0
    sy = 0.0
    for dx, dy in out:
        sx += dx
        sy += dy
    return sx, sy


def test_nothing_is_emitted_before_the_axis_lock():
    """Déplacement de 0,10 taille de main (< axis_lock_distance 0,15) : aucun cran."""
    points = [(0.5, 0.5 - 0.002 * i) for i in range(11)]  # 0,02 x 0,2 / 0,2... = 0,10
    tracker, out = track(points)
    assert total(out) == (0.0, 0.0)
    assert tracker.axis is None


def test_vertical_lock_and_natural_direction():
    """Main qui monte de 0,5 taille de main : axe vertical, contenu qui monte (dy < 0).
    Après la bande morte et le verrouillage, environ (0,5 - 0,15 - 0,02) x gain crans."""
    points = [(0.5, 0.5 - 0.005 * i) for i in range(21)]  # 0,1 = 0,5 taille de main
    tracker, out = track(points)
    assert tracker.axis == AXIS_VERTICAL
    sx, sy = total(out)
    assert sx == 0.0
    assert sy < 0
    assert abs(sy) == pytest.approx((0.5 - 0.15 - 0.02) * CFG.gain, abs=0.2)


def test_natural_false_inverts_the_direction():
    points = [(0.5, 0.5 - 0.005 * i) for i in range(21)]
    _, out = track(points, ScrollConfig(natural=False))
    assert total(out)[1] > 0


def test_horizontal_lock_keeps_its_axis_even_if_the_hand_drifts():
    """Main vers la droite (axe horizontal verrouillé), puis elle dérive vers le haut : le
    défilement reste horizontal jusqu'à la sortie. Sens naturel : dx < 0."""
    points = [(0.5 + 0.005 * i, 0.5) for i in range(15)]
    points += [(points[-1][0], 0.5 - 0.005 * i) for i in range(1, 15)]
    tracker, out = track(points)
    assert tracker.axis == AXIS_HORIZONTAL
    sx, sy = total(out)
    assert sy == 0.0
    assert sx < 0


def test_dead_zone_removes_tremor():
    """Tremblement de ±0,01 taille de main autour du point d'ancrage : rien ne bouge."""
    points = []
    for i in range(60):
        offset = 0.002 * math.sin(i)  # 0,002 / 0,2 = 0,01 taille de main
        points.append((0.5 + offset, 0.5 + offset))
    tracker, out = track(points)
    assert total(out) == (0.0, 0.0)
    assert tracker.axis is None


def test_dead_zone_keeps_slow_movements():
    """Main qui monte très lentement (0,002 taille de main par image, sous la bande morte à
    chaque image) : le défilement a quand même lieu, pas perdu."""
    points = [(0.5, 0.5 - 0.0004 * i) for i in range(300)]  # 0,6 taille de main en 10 s
    tracker, out = track(points)
    assert tracker.axis == AXIS_VERTICAL
    assert total(out)[1] < -1.0


def test_new_anchor_after_a_clutch_has_no_jump():
    """Débrayage : on repart d'un nouvel ancrage loin du précédent ; la première image ne
    produit aucun cran, ni pendant le nouveau verrouillage."""
    tracker = ScrollTracker(CFG)
    tracker.start((0.5, 0.8))
    for i in range(1, 30):
        tracker.update((0.5, 0.8 - 0.005 * i), SIZE)
    tracker.start((0.5, 0.8), keep_axis=False)  # retour en bas, nouvelle prise
    assert tracker.update((0.5, 0.8), SIZE) == (0.0, 0.0)
    assert tracker.axis is None


def test_dead_band_follows_at_distance():
    assert dead_band((0.0, 0.0), (0.01, 0.0), 0.02) == (0.0, 0.0)
    moved = dead_band((0.0, 0.0), (0.05, 0.0), 0.02)
    assert moved[0] == pytest.approx(0.03)


# --- Écart du curseur à la sortie ---------------------------------------------------------


def cursor_move(offset, hand_move, ratio=0.5):
    new = absorb_offset(offset, hand_move, ratio)
    return (hand_move[0] + new[0] - offset[0], hand_move[1] + new[1] - offset[1]), new


def test_still_hand_keeps_the_cursor_still():
    move, new = cursor_move((0.2, 0.0), (0.0, 0.0))
    assert move == (0.0, 0.0)
    assert new == (0.2, 0.0)


@pytest.mark.parametrize("hand_move", [(0.05, 0.0), (-0.05, 0.0), (0.03, 0.04),
                                       (-0.02, -0.06), (0.0, 0.05)])
def test_cursor_never_moves_against_the_hand(hand_move):
    move, _ = cursor_move((0.2, 0.1), hand_move)
    assert move[0] * hand_move[0] + move[1] * hand_move[1] >= 0


def test_only_the_component_along_the_gap_absorbs_it():
    """Écart horizontal de 0,2 : un mouvement vertical de la main ne le change pas ; un
    mouvement horizontal de 0,1 le réduit de 0,5 x 0,1."""
    _, new = cursor_move((0.2, 0.0), (0.0, 0.1))
    assert new == pytest.approx((0.2, 0.0))
    _, new = cursor_move((0.2, 0.0), (0.1, 0.0))
    assert new == pytest.approx((0.15, 0.0))
    _, new = cursor_move((0.2, 0.0), (-0.1, 0.0))  # dans l'autre sens aussi
    assert new == pytest.approx((0.15, 0.0))


def test_gap_never_overshoots():
    _, new = cursor_move((0.02, 0.0), (0.5, 0.0))
    assert new == (0.0, 0.0)


def test_cursor_target_stays_on_screen():
    """Main à 0,9, écart +0,3 : la cible sortirait (1,2), l'écart est ramené à 0,1."""
    assert clamp_offset((0.9, 0.5), (0.3, 0.0)) == pytest.approx((0.1, 0.0))
    assert clamp_offset((0.1, 0.5), (-0.3, 0.2)) == pytest.approx((-0.1, 0.2))
