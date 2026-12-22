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

# Tests de la molette sur les deux axes (l'horizontal est aux flèches par défaut : voir la
# fin du fichier).
CFG = ScrollConfig(horizontal_output="wheel")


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
    _, out = track(points, ScrollConfig(horizontal_output="wheel", natural=False))
    assert total(out)[1] > 0


def test_without_relock_the_axis_is_kept_until_the_exit():
    """relock_ratio 0 : main vers la droite (axe horizontal), puis franchement vers le haut :
    le défilement reste horizontal jusqu'à la sortie (comportement d'avant le 2026-12-22)."""
    points = [(0.5 + 0.005 * i, 0.5) for i in range(15)]
    points += [(points[-1][0], 0.5 - 0.005 * i) for i in range(1, 15)]
    tracker, out = track(points, ScrollConfig(horizontal_output="wheel", relock_ratio=0))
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


def test_horizontal_uses_its_own_gain():
    """Trait égal (0,5 taille de main) : l'horizontal donne gain_horizontal / gain fois plus
    de crans que le vertical (9 / 6 = 1,5 par défaut : tableur, un cran horizontal déplace
    moins de colonnes qu'un cran vertical de lignes)."""
    vertical = [(0.5, 0.5 - 0.005 * i) for i in range(21)]
    horizontal = [(0.5 + 0.005 * i, 0.5) for i in range(21)]
    _, out_v = track(vertical)
    _, out_h = track(horizontal)
    notches_v = abs(total(out_v)[1])
    notches_h = abs(total(out_h)[0])
    assert notches_h == pytest.approx(notches_v * CFG.gain_horizontal / CFG.gain, rel=1e-6)
    assert notches_h == pytest.approx((0.5 - CFG.axis_lock_distance - CFG.dead_zone)
                                      * CFG.gain_horizontal, abs=0.3)


# --- Flèches du clavier (horizontal par défaut) ---------------------------------------------

ARROWS = ScrollConfig()  # vertical molette, horizontal flèches, une flèche par trait
STEPS = ScrollConfig(arrows_per_stroke=False)  # une flèche par arrow_step (ancien mode)


def track_keys(points, cfg=STEPS):
    """Comme track, mais renvoie (suivi, crans de molette, flèches)."""
    tracker = ScrollTracker(cfg)
    tracker.start(points[0])
    wheel = []
    keys = []
    for p in points[1:]:
        wheel.append(tracker.update(p, SIZE))
        keys += tracker.keys
    return tracker, wheel, keys


def horizontal_stroke(distance, start=0.5, steps=40):
    """Trait horizontal de `distance` tailles de main (négatif = vers la gauche)."""
    points = []
    for i in range(steps + 1):
        points.append((start + distance * SIZE * i / steps, 0.5))
    return points


def test_defaults_vertical_wheel_horizontal_arrows():
    assert ARROWS.vertical_output == "wheel"
    assert ARROWS.horizontal_output == "arrows"
    assert ARROWS.arrow_step == 0.25
    assert ARROWS.arrows_per_stroke is True
    assert ARROWS.arrow_trigger == 0.2


def test_one_arrow_per_arrow_step():
    """arrows_per_stroke false : main vers la gauche de 1,0 taille de main ; verrouillage à
    0,10 (puis bande morte), donc environ 0,88 de parcours compté -> 3 flèches droite
    (diapositive suivante), et aucun cran de molette."""
    tracker, wheel, keys = track_keys(horizontal_stroke(-1.0))
    assert tracker.axis == AXIS_HORIZONTAL
    assert keys == ["right", "right", "right"]
    assert total(wheel) == (0.0, 0.0)


def test_nothing_below_the_arrow_step():
    _, _, keys = track_keys(horizontal_stroke(-0.3))  # ≈ 0,18 compté après le verrouillage
    assert keys == []


def test_hand_to_the_right_gives_left_arrows_and_natural_false_inverts():
    _, _, keys = track_keys(horizontal_stroke(0.7))
    assert keys == ["left", "left"]
    inverted = ScrollConfig(arrows_per_stroke=False, natural=False)
    _, _, keys = track_keys(horizontal_stroke(-0.7), inverted)
    assert keys == ["left", "left"]


def test_arrow_accumulator_keeps_the_rest_across_small_moves():
    """Petits déplacements de 0,05 taille de main : une flèche toutes les 5 images."""
    tracker = ScrollTracker(STEPS)
    tracker.start((0.5, 0.5))
    x = 0.5
    keys = []
    for _ in range(3):  # verrouillage de l'axe horizontal (0,15 > 0,10)
        x -= 0.05 * SIZE
        tracker.update((x, 0.5), SIZE)
    for _ in range(10):  # 0,5 taille de main de plus, par pas de 0,05
        x -= 0.05 * SIZE
        tracker.update((x, 0.5), SIZE)
        keys += tracker.keys
    assert keys == ["right", "right"]


def test_arrow_rest_is_reset_at_each_entry_and_axis_change():
    tracker = ScrollTracker(STEPS)
    tracker.start((0.5, 0.5))
    x = 0.5
    for _ in range(8):  # verrouillage puis 0,2 taille de main : reste < arrow_step
        x -= 0.05 * SIZE
        tracker.update((x, 0.5), SIZE)
    assert tracker._arrow_rest != 0.0
    tracker.start((x, 0.5))  # nouvelle entrée en défilement
    assert tracker._arrow_rest == 0.0
    for _ in range(8):
        x -= 0.05 * SIZE
        tracker.update((x, 0.5), SIZE)
    y = 0.5
    switched = False
    for _ in range(20):  # la main part franchement vers le haut : changement d'axe
        y -= 0.02 * SIZE
        tracker.update((x, y), SIZE)
        if tracker.axis == AXIS_VERTICAL and not switched:
            switched = True
            assert tracker._arrow_rest == 0.0
    assert switched


def test_resume_keeps_the_arrow_rest():
    """Court trou de posture (pas une nouvelle entrée) : le reste est gardé."""
    tracker = ScrollTracker(STEPS)
    tracker.start((0.5, 0.5))
    x = 0.5
    for _ in range(6):
        x -= 0.05 * SIZE
        tracker.update((x, 0.5), SIZE)
    rest = tracker._arrow_rest
    tracker.resume((x, 0.5))
    assert tracker._arrow_rest == rest


def test_vertical_stays_on_the_wheel_by_default():
    points = [(0.5, 0.5 - 0.005 * i) for i in range(41)]  # 1,0 taille de main vers le haut
    tracker, wheel, keys = track_keys(points)
    assert tracker.axis == AXIS_VERTICAL
    assert keys == []
    assert total(wheel)[1] < 0


def test_vertical_arrows_when_configured():
    """vertical_output arrows : main vers le haut -> flèche bas (le contenu monte), vers le
    bas -> flèche haut."""
    cfg = ScrollConfig(vertical_output="arrows", arrows_per_stroke=False)
    up = [(0.5, 0.5 - 0.005 * i) for i in range(41)]
    _, wheel, keys = track_keys(up, cfg)
    assert keys == ["down", "down", "down"]
    assert total(wheel) == (0.0, 0.0)
    down = [(0.5, 0.5 + 0.005 * i) for i in range(41)]
    _, _, keys = track_keys(down, cfg)
    assert keys == ["up", "up", "up"]


def test_horizontal_wheel_when_configured():
    _, wheel, keys = track_keys(horizontal_stroke(-1.0), ScrollConfig(horizontal_output="wheel"))
    assert keys == []
    assert total(wheel)[0] > 0  # main vers la gauche, sens naturel : dx > 0


# --- Une flèche par trait (défaut) -------------------------------------------------------------


def stroke_keys(points, cfg=ARROWS):
    return track_keys(points, cfg)[2]


def test_short_stroke_above_the_trigger_sends_one_arrow():
    """0,4 taille de main vers la gauche : ≈ 0,28 compté après le verrouillage (> 0,2)."""
    assert stroke_keys(horizontal_stroke(-0.4)) == ["right"]


def test_stroke_below_the_trigger_sends_nothing():
    assert stroke_keys(horizontal_stroke(-0.25)) == []  # ≈ 0,13 compté (< 0,2)


def test_long_stroke_sends_only_one_arrow():
    assert stroke_keys(horizontal_stroke(-2.0, steps=80)) == ["right"]
    assert stroke_keys(horizontal_stroke(1.5, steps=60)) == ["left"]


def test_back_and_forth_without_leaving_sends_one_arrow():
    """Aller vers la gauche puis retour vers la droite, posture gardée : 1 seule flèche
    (celle du trait aller), rien au retour."""
    points = horizontal_stroke(-0.8)
    points += horizontal_stroke(0.8, start=points[-1][0])[1:]
    assert stroke_keys(points) == ["right"]


def test_two_strokes_separated_by_a_new_entry_send_two_arrows():
    """Deux traits séparés par une ouverture de la main (sortie puis nouvelle entrée) :
    2 flèches."""
    tracker = ScrollTracker(ARROWS)
    keys = []
    for _ in range(2):
        points = horizontal_stroke(-0.6)
        tracker.start(points[0])  # nouvelle entrée en défilement
        for p in points[1:]:
            tracker.update(p, SIZE)
            keys += tracker.keys
    assert keys == ["right", "right"]


def test_short_posture_glitch_is_not_a_new_stroke():
    tracker = ScrollTracker(ARROWS)
    points = horizontal_stroke(-0.6)
    tracker.start(points[0])
    keys = []
    for p in points[1:]:
        tracker.update(p, SIZE)
        keys += tracker.keys
    tracker.resume(points[-1])  # reprise après un trou de posture : même entrée
    for p in horizontal_stroke(-0.6, start=points[-1][0])[1:]:
        tracker.update(p, SIZE)
        keys += tracker.keys
    assert keys == ["right"]


def test_natural_false_inverts_the_stroke_arrow():
    assert stroke_keys(horizontal_stroke(-0.6), ScrollConfig(natural=False)) == ["left"]


def test_drift_after_the_arrow_sends_no_wheel_notch():
    """Flèche envoyée sur l'horizontal, puis la main dérive franchement vers le haut : l'axe
    reste figé (pas de bascule vers le vertical), aucun cran de molette, aucune flèche."""
    tracker = ScrollTracker(ARROWS)
    points = horizontal_stroke(-0.6)
    tracker.start(points[0])
    keys = []
    for p in points[1:]:
        tracker.update(p, SIZE)
        keys += tracker.keys
    wheel = []
    x, y = points[-1]
    for _ in range(40):
        y -= 0.005
        wheel.append(tracker.update((x, y), SIZE))
        keys += tracker.keys
    assert keys == ["right"]
    assert tracker.axis == AXIS_HORIZONTAL  # axe figé après la flèche
    assert total(wheel) == (0.0, 0.0)


def test_stroke_starting_vertical_then_horizontal_before_the_trigger():
    """Trait qui commence de travers (vertical) puis part franchement à l'horizontale avant
    le seuil : bascule vers l'horizontal, 1 flèche, puis plus aucun cran ni flèche."""
    tracker = ScrollTracker(ARROWS)
    tracker.start((0.5, 0.5))
    x, y = 0.5, 0.5
    keys = []
    for _ in range(6):  # 0,15 taille de main vers le haut : axe vertical
        y -= 0.005
        tracker.update((x, y), SIZE)
    assert tracker.axis == AXIS_VERTICAL
    after_arrow = []
    for _ in range(40):  # 1,0 taille de main vers la gauche
        x -= 0.005
        out = tracker.update((x, y), SIZE)
        if keys:
            after_arrow.append(out)
        keys += tracker.keys
    for _ in range(20):  # dérive verticale après la flèche
        y -= 0.005
        after_arrow.append(tracker.update((x, y), SIZE))
        keys += tracker.keys
    assert keys == ["right"]
    assert total(after_arrow) == (0.0, 0.0)


def test_vertical_alone_is_unchanged_in_stroke_mode():
    """arrows_per_stroke n'a aucun effet sur un trait vertical à la molette."""
    points = [(0.5, 0.5 - 0.005 * i) for i in range(41)]
    _, wheel_stroke, keys = track_keys(points, ARROWS)
    _, wheel_steps, _ = track_keys(points, STEPS)
    assert keys == []
    assert total(wheel_stroke) == total(wheel_steps)
    assert total(wheel_stroke)[1] < 0