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
    joystick_rate,
    scroll_posture,
)

CFG = ScrollConfig(mode="touchpad")  # tests du pavé tactile (le joystick : plus bas)
JOY = ScrollConfig(mode="joystick")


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
    """Déplacement de 0,08 taille de main (< axis_lock_distance 0,10) : aucun cran."""
    points = [(0.5, 0.5 - 0.002 * i) for i in range(9)]  # 0,016 / 0,2 = 0,08
    tracker, out = track(points)
    assert total(out) == (0.0, 0.0)
    assert tracker.axis is None


def test_vertical_lock_and_natural_direction():
    """Main qui monte de 0,5 taille de main : axe vertical, contenu qui monte (dy < 0).
    Après la bande morte et le verrouillage, environ (0,5 - 0,10 - 0,02) x gain crans."""
    points = [(0.5, 0.5 - 0.005 * i) for i in range(21)]  # 0,1 = 0,5 taille de main
    tracker, out = track(points)
    assert tracker.axis == AXIS_VERTICAL
    sx, sy = total(out)
    assert sx == 0.0
    assert sy < 0
    assert abs(sy) == pytest.approx((0.5 - CFG.axis_lock_distance - 0.02) * CFG.gain,
                                    abs=0.2)


def test_natural_false_inverts_the_direction():
    points = [(0.5, 0.5 - 0.005 * i) for i in range(21)]
    _, out = track(points, ScrollConfig(mode="touchpad", natural=False))
    assert total(out)[1] > 0


def test_without_relock_the_axis_is_kept_until_the_exit():
    """relock_ratio 0 : main vers la droite (axe horizontal), puis franchement vers le haut :
    le défilement reste horizontal jusqu'à la sortie (comportement d'avant le 2026-12-22)."""
    points = [(0.5 + 0.005 * i, 0.5) for i in range(15)]
    points += [(points[-1][0], 0.5 - 0.005 * i) for i in range(1, 15)]
    tracker, out = track(points, ScrollConfig(mode="touchpad", relock_ratio=0))
    assert tracker.axis == AXIS_HORIZONTAL
    sx, sy = total(out)
    assert sy == 0.0
    assert sx < 0


def test_clear_change_of_direction_switches_the_axis():
    """Axe vertical (la main se place en montant), puis la main part franchement vers la
    droite : bascule en horizontal, sans cran à l'image du basculement, puis défilement
    horizontal (sens naturel : dx < 0)."""
    tracker = ScrollTracker(CFG)
    tracker.start((0.5, 0.5))
    point = (0.5, 0.5)
    for _ in range(10):  # 0,25 taille de main vers le haut
        point = (point[0], point[1] - 0.005)
        tracker.update(point, SIZE)
    assert tracker.axis == AXIS_VERTICAL
    switch_output = None
    horizontal = []
    for _ in range(20):  # 0,5 taille de main vers la droite
        point = (point[0] + 0.005, point[1])
        before = tracker.axis
        out = tracker.update(point, SIZE)
        if before == AXIS_VERTICAL and tracker.axis == AXIS_HORIZONTAL:
            switch_output = out
        elif tracker.axis == AXIS_HORIZONTAL:
            horizontal.append(out)
    assert tracker.axis == AXIS_HORIZONTAL
    assert switch_output == (0.0, 0.0)  # pas de cran pour le basculement
    assert total(horizontal)[0] < 0
    assert total(horizontal)[1] == 0.0


def test_an_arc_does_not_switch_the_axis():
    """Mouvement en arc (quart de cercle large, vers le haut en dérivant vers la droite) :
    la composante horizontale ne dépasse jamais 3 fois la verticale sur la fenêtre."""
    tracker = ScrollTracker(CFG)
    center = (0.3, 0.5)
    radius = 0.2
    tracker.start((center[0] + radius, center[1]))
    for i in range(1, 25):
        angle = math.radians(60 * i / 24)  # 60° d'arc, départ vers le haut
        point = (center[0] + radius * math.cos(angle), center[1] - radius * math.sin(angle))
        tracker.update(point, SIZE)
    assert tracker.axis == AXIS_VERTICAL


def test_noise_does_not_switch_the_axis():
    """Défilement vertical avec un tremblement horizontal : l'axe reste vertical."""
    tracker = ScrollTracker(CFG)
    tracker.start((0.5, 0.5))
    for i in range(1, 60):
        jitter = 0.004 * math.sin(2.1 * i)
        tracker.update((0.5 + jitter, 0.5 - 0.003 * i), SIZE)
    assert tracker.axis == AXIS_VERTICAL


def test_back_and_forth_on_the_same_axis_does_not_switch():
    tracker = ScrollTracker(CFG)
    tracker.start((0.5, 0.5))
    y = 0.5
    for i in range(120):  # 4 allers-retours verticaux
        y += -0.005 if (i // 15) % 2 == 0 else 0.005
        tracker.update((0.5, y), SIZE)
    assert tracker.axis == AXIS_VERTICAL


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


# --- Mode joystick -------------------------------------------------------------------------


def hold_offset(cfg, offset, fps=30, seconds=1.0, axis="v", start_t=0.0):
    """Ancre en (0,5 ; 0,5), puis la main tenue décalée de `offset` tailles de main (négatif
    = vers le haut / la gauche) pendant `seconds`, à `fps` images/s. Renvoie (crans, suivi)."""
    tracker = ScrollTracker(cfg)
    tracker.start((0.5, 0.5), t_ms=start_t)
    if axis == "v":
        point = (0.5, 0.5 + offset * SIZE)
    else:
        point = (0.5 + offset * SIZE, 0.5)
    frames = int(seconds * fps)
    out = []
    for i in range(1, frames + 1):
        out.append(tracker.update(point, SIZE, start_t + i * 1000.0 / fps))
    return total(out), tracker


def test_joystick_rate_curve():
    assert joystick_rate(0.05, JOY) == 0.0  # zone morte (0,06)
    assert joystick_rate(0.06, JOY) == 0.0
    slow = joystick_rate(0.2, JOY)
    fast = joystick_rate(0.5, JOY)
    assert 0 < slow < fast  # croissante avec le décalage
    assert slow == pytest.approx(40 * 0.14 ** 1.5)
    assert joystick_rate(3.0, JOY) == JOY.joystick_max_rate  # plafond (30 crans/s)


def test_joystick_offset_inside_the_dead_zone_does_not_scroll():
    (sx, sy), tracker = hold_offset(JOY, -0.05)
    assert (sx, sy) == (0.0, 0.0)


def test_joystick_held_offset_scrolls_at_a_steady_rate():
    """Main tenue 0,3 taille de main au-dessus du point d'entrée pendant 1 s : sens naturel,
    le contenu monte (dy < 0), à joystick_rate(0,3) crans/s."""
    (sx, sy), tracker = hold_offset(JOY, -0.3, seconds=1.0)
    assert tracker.axis == AXIS_VERTICAL
    assert sx == 0.0
    expected = joystick_rate(0.3, JOY) * 1.0  # dt compté depuis l'instant d'entrée
    assert sy == pytest.approx(-expected, rel=1e-6)


def test_joystick_larger_offset_scrolls_faster_up_to_the_cap():
    (_, slow), _ = hold_offset(JOY, 0.2)
    (_, fast), _ = hold_offset(JOY, 0.5)
    (_, capped), _ = hold_offset(JOY, 2.0)
    assert 0 < slow < fast < capped
    assert capped == pytest.approx(JOY.joystick_max_rate * 1.0, rel=1e-6)


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_joystick_does_not_depend_on_the_frame_rate(fps):
    """Mêmes crans par seconde à 24, 30 ou 60 images/s (temps réel entre deux images)."""
    (_, sy), _ = hold_offset(JOY, -0.4, fps=fps, seconds=2.0)
    expected = -joystick_rate(0.4, JOY) * 2.0
    assert sy == pytest.approx(expected, rel=1e-6)


def test_joystick_horizontal_axis_and_natural_direction():
    """Main décalée vers la droite : axe horizontal, sens naturel dx < 0 (comme le pavé
    tactile) ; natural false : dx > 0."""
    (sx, sy), tracker = hold_offset(JOY, 0.4, axis="h")
    assert tracker.axis == AXIS_HORIZONTAL
    assert sy == 0.0 and sx < 0
    (sx, _), _ = hold_offset(ScrollConfig(mode="joystick", natural=False), 0.4, axis="h")
    assert sx > 0


def test_joystick_back_in_the_dead_zone_stops():
    tracker = ScrollTracker(JOY)
    tracker.start((0.5, 0.5), t_ms=0)
    for i in range(1, 15):
        tracker.update((0.5, 0.5 - 0.4 * SIZE), SIZE, i * 33.0)
    assert tracker.update((0.5, 0.5 - 0.02 * SIZE), SIZE, 15 * 33.0) == (0.0, 0.0)


def test_joystick_relock_on_the_offset():
    """Décalage vertical, puis la main part franchement sur le côté : bascule horizontale."""
    tracker = ScrollTracker(JOY)
    tracker.start((0.5, 0.5), t_ms=0)
    for i in range(1, 10):
        tracker.update((0.5, 0.5 - 0.3 * SIZE), SIZE, i * 33.0)
    assert tracker.axis == AXIS_VERTICAL
    switched = tracker.update((0.5 + 0.6 * SIZE, 0.5 - 0.05 * SIZE), SIZE, 10 * 33.0)
    assert tracker.axis == AXIS_HORIZONTAL
    assert switched == (0.0, 0.0)  # pas de cran à l'image du basculement


def test_joystick_resume_keeps_the_anchor():
    """Court trou de posture : le joystick garde son ancre (le décalage tenu garde sa
    vitesse), seul le temps repart (pas de bond de crans pour le trou)."""
    tracker = ScrollTracker(JOY)
    tracker.start((0.5, 0.5), t_ms=0)
    point = (0.5, 0.5 - 0.4 * SIZE)
    for i in range(1, 10):
        tracker.update(point, SIZE, i * 33.0)
    tracker.resume(point, 1000.0)  # reprise après 700 ms sans image comptée
    dx, dy = tracker.update(point, SIZE, 1033.0)
    assert dy == pytest.approx(-joystick_rate(0.4, JOY) * 0.033, rel=0.05)
