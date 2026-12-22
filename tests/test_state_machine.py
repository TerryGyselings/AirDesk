"""Tests de la machine à états : engagement, trois pincements, curseur jamais gelé."""

from dataclasses import replace

import pytest
from real_sequences import (
    FAST_CROSSING_64827,
    LEFT_CLICK_102531,
    MERGED_TAPS_13250,
    MERGED_TAPS_58375,
    REAL_DOUBLE_CLICKS,
    REAL_FAST_MOVES,
    REAL_RELEASE,
    REAL_TAPS,
)
from real_sequences_scroll import (
    LOWERED_SCROLL_EXITS,
    LOWERED_SCROLLS,
    PARASITIC_DRAG_EXITS,
    PARASITIC_DRAGS,
)

from airdesk.config import (
    EngagementConfig,
    FingersConfig,
    PinchConfig,
    PointerConfig,
    ScrollConfig,
    ZoneConfig,
    load_config,
)
from airdesk.interpretation.features import HandFeatures
from airdesk.interpretation.pinch_rules import MEASURES, RULES
from airdesk.interpretation.pointing import zone_to_screen
from airdesk.interpretation.state_machine import (
    LABEL_CLICK,
    LABEL_DOUBLE,
    LABEL_DRAG,
    LABEL_RIGHT,
    Click,
    ClickAt,
    GestureStateMachine,
    KeyPress,
    Move,
    MoveTo,
    Press,
    PressAt,
    Release,
    Scroll,
    State,
)


def features(
    pinch_ratio: float,
    extended_fingers: int = 3,
    extension: float = 1.4,
    pinch_middle: float = 1.0,
    extensions: tuple | None = None,
    palm_width: float = 0.8,
) -> HandFeatures:
    """Descripteurs simplifiés : même extension pour les quatre doigts (sauf `extensions`).
    `pinch_middle` : distance pouce-majeur (1,0 = majeur loin)."""
    if extensions is None:
        extensions = (extension, extension, extension, extension)
    folded = 0
    for value in extensions:
        if value < 0.8:
            folded += 1
    return HandFeatures(
        hand_size=0.2,
        pinch_ratio=pinch_ratio,
        extended_fingers=extended_fingers,
        open_palm=extended_fingers == 4,
        finger_extensions=extensions,
        index_extension=extensions[0],
        folded_fingers=folded,
        finger_extensions_3d=extensions,
        index_extension_3d=extensions[0],
        folded_fingers_3d=folded,
        pinch_seg=pinch_ratio,
        pinch_seg_68=pinch_ratio,
        palm_width=palm_width,
        palm_facing=palm_width / 0.8,
        pinch_ratio_3d=pinch_ratio,
        pinch_middle=pinch_middle,
        pinch_middle_3d=pinch_middle,
    )


OPEN = features(pinch_ratio=0.8, extended_fingers=4, extension=1.5)
PINCH = features(pinch_ratio=0.10)  # pouce-index
MIDDLE = features(pinch_ratio=0.80, pinch_middle=0.05)  # pouce-majeur
THREE = features(pinch_ratio=0.10, pinch_middle=0.05)  # pouce + index + majeur
# Entre les deux seuils (0.25 < 0.33 < 0.40) : sert à tester l'hystérésis.
HALF = features(pinch_ratio=0.33)

P = (0.5, 0.5)
ENGAGEMENT = EngagementConfig(hold_ms=300, lost_timeout_ms=1000)
ABSOLUTE = PointerConfig(mode="absolute")
RELATIVE = PointerConfig(mode="relative")


def new_machine(pointer=ABSOLUTE, fingers=None, engagement=ENGAGEMENT, **pinch_args):
    return GestureStateMachine(engagement, PinchConfig(**pinch_args), fingers, pointer)


def activate(m, position=P):
    """Main ouverte de t=0 à t=330 ms -> état ACTIF."""
    t = 0
    while t <= 330:
        m.update(t, OPEN, position)
        t += 33
    assert m.state == State.ACTIVE
    return t


def run(m, t, frames, position=P):
    """Plusieurs images identiques (`frames` descripteurs), toutes les 33 ms. Renvoie
    (instant suivant, événements)."""
    events = []
    for f in frames:
        events += m.update(t, f, position)
        t += 33
    return t, events


def only(events, kind):
    selected = []
    for event in events:
        if isinstance(event, kind):
            selected.append(event)
    return selected


def pin(position):
    return zone_to_screen(position[0], position[1], ABSOLUTE.zone)


# --- Engagement -------------------------------------------------------------------------------


def test_starts_idle_and_ignores_moves():
    m = new_machine(pointer=RELATIVE)
    assert m.update(0, OPEN, (0.1, 0.1)) == []
    assert m.update(33, OPEN, (0.2, 0.2)) == []
    assert m.state == State.IDLE


def test_open_palm_must_be_held_to_activate():
    m = new_machine()
    m.update(0, OPEN, P)
    m.update(200, OPEN, P)
    assert m.state == State.IDLE
    m.update(301, OPEN, P)
    assert m.state == State.ACTIVE


def test_moves_are_relative_once_active():
    m = new_machine(pointer=RELATIVE)
    t = activate(m)
    assert m.update(t, OPEN, (0.6, 0.5)) == [Move(dx=pytest.approx(0.1), dy=0.0)]


def test_lost_hand_returns_to_idle_and_releases_a_drag():
    m = new_machine()
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    assert m.state == State.DRAGGING
    assert m.update(t + 500, None, None) == []  # perte courte : on attend
    assert m.update(t + 1100, None, None) == [Release()]
    assert m.state == State.IDLE


def test_lost_hand_after_a_click_releases_nothing():
    """Le clic est complet dès le contact : aucun bouton n'est tenu, rien à relâcher."""
    m = new_machine()
    t = activate(m)
    t, _ = run(m, t, [PINCH, PINCH])
    assert m.state == State.HOLDING
    assert m.update(t + 1100, None, None) == []
    assert m.state == State.IDLE


ZONE_ENGAGEMENT = EngagementConfig(hold_ms=300, lost_timeout_ms=1000, rest_ms=500,
                                   activate_in_zone=True)
ZONE_POINTER = PointerConfig(mode="absolute", zone=ZoneConfig(0.15, 0.85, 0.20, 0.80))


def test_open_hand_outside_the_zone_does_not_activate():
    m = new_machine(pointer=ZONE_POINTER, engagement=ZONE_ENGAGEMENT)
    for t in range(0, 600, 33):
        m.update(t, OPEN, (0.5, 0.9))
    assert m.state == State.IDLE


def test_pinch_cannot_start_outside_the_zone():
    m = new_machine(pointer=ZONE_POINTER, engagement=ZONE_ENGAGEMENT, only_in_zone=True)
    t = activate(m)
    _, events = run(m, t, [PINCH, PINCH, PINCH], position=(0.05, 0.5))
    assert only(events, ClickAt) == []
    assert m.entry_block == "hors_zone"


def test_hand_lowered_for_rest_ms_returns_to_idle_and_releases_the_drag():
    m = new_machine(pointer=ZONE_POINTER, engagement=ZONE_ENGAGEMENT)
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    assert m.state == State.DRAGGING
    events = []
    for dt in range(0, 600, 33):
        events += m.update(t + dt, THREE, (0.5, 0.95))
    assert Release() in events
    assert m.state == State.IDLE


# --- Clic gauche : complet, au contact, sans gel --------------------------------------------------


def test_left_click_is_emitted_at_the_contact_point_without_freezing_the_cursor():
    """Contact à (0,50 ; 0,50), main déjà à (0,52 ; 0,50) à l'image de la décision : le clic
    tombe au point du contact, puis un MoveTo ramène aussitôt le curseur sur la main."""
    m = new_machine()
    t = activate(m)
    assert only(m.update(t, PINCH, (0.50, 0.50)), ClickAt) == []  # contact : décision
    assert m.state == State.DECIDING
    events = m.update(t + 33, PINCH, (0.52, 0.50))
    u, v = pin((0.50, 0.50))
    assert events == [ClickAt(u, v, "left", 1), MoveTo(*pin((0.52, 0.50)))]
    assert m.state == State.HOLDING
    assert m.gesture_event == LABEL_CLICK
    assert m.decision_ms == 33
    assert m.event_contact_ms == t
    assert not m.ambiguous


def test_cursor_follows_the_hand_while_the_fingers_stay_pinched():
    m = new_machine()
    t = activate(m)
    t, _ = run(m, t, [PINCH, PINCH])
    for i in range(1, 6):
        position = (0.50 + 0.02 * i, 0.50)
        assert m.update(t, PINCH, position) == [MoveTo(*pin(position))]  # jamais gelé
        t += 33
    assert m.state == State.HOLDING


def test_one_frame_glitch_produces_nothing():
    m = new_machine()
    t = activate(m)
    _, events = run(m, t, [PINCH, OPEN, OPEN])
    assert only(events, ClickAt) == []
    assert m.state == State.ACTIVE


def test_release_ends_the_click_without_any_button_event():
    m = new_machine()
    t = activate(m)
    t, events = run(m, t, [PINCH, PINCH, PINCH, OPEN])
    assert len(only(events, ClickAt)) == 1
    assert only(events, Release) == []
    assert m.state == State.ACTIVE


def test_hysteresis_keeps_the_pinch_when_fingers_open_slightly():
    m = new_machine()
    t = activate(m)
    t, events = run(m, t, [PINCH, PINCH, HALF, HALF, PINCH])
    assert len(only(events, ClickAt)) == 1  # pas de 2e clic : le pincement a continué
    assert m.state == State.HOLDING


def test_half_pinch_does_not_start_a_pinch():
    m = new_machine()
    t = activate(m)
    _, events = run(m, t, [HALF, HALF, HALF])
    assert only(events, ClickAt) == []
    assert m.state == State.ACTIVE


# --- Double-clic : pincement pouce-index tenu ----------------------------------------------------


def test_double_click_once_the_pinch_is_held_for_long_press_ms():
    m = new_machine(long_press_ms=700)
    t0 = activate(m)
    m.update(t0, PINCH, (0.50, 0.50))  # contact
    events = []
    t = t0 + 33
    while t < t0 + 700:
        events += m.update(t, PINCH, (0.53, 0.50))
        t += 33
    assert only(events, ClickAt) == [ClickAt(*pin((0.50, 0.50)), "left", 1)]
    assert 0.9 < m.hold_progress < 1.0  # l'anneau est presque plein
    events = m.update(t0 + 700, PINCH, (0.53, 0.50))
    assert only(events, ClickAt) == [ClickAt(*pin((0.50, 0.50)), "left", 2)]
    assert m.gesture_event == LABEL_DOUBLE
    assert m.hold_progress == 1.0
    assert m.pin_kind == "double"
    later = []
    for dt in range(733, 2000, 33):
        later += m.update(t0 + dt, PINCH, (0.53, 0.50))
    assert only(later, ClickAt) == []  # une seule fois par pincement


def held_click_events(long_press_ms, system_double_click_ms, until_ms=1500):
    """Pincement pouce-index tenu ; renvoie les ClickAt (instant, nombre de clics)."""
    m = GestureStateMachine(ENGAGEMENT, PinchConfig(long_press_ms=long_press_ms), None,
                            ABSOLUTE, system_double_click_ms=system_double_click_ms)
    t0 = activate(m)
    clicks_seen = []
    for dt in range(0, until_ms, 33):
        for event in m.update(t0 + dt, PINCH, P):
            if isinstance(event, ClickAt):
                clicks_seen.append((dt, event.count))
    return clicks_seen


def test_long_press_under_the_system_delay_completes_the_double_click_with_one_click():
    """450 ms tenus : le clic du contact part à 33 ms, l'appui long à 462 ms, soit 429 ms
    après, sous les 500 ms de Windows. Un seul clic complète le double-clic (deux clics
    feraient un triple-clic : une ligne sélectionnée dans un éditeur)."""
    assert held_click_events(450, 500) == [(33, 1), (462, 1)]


def test_long_press_beyond_the_system_delay_sends_two_clicks():
    """Délai système de 300 ms (réglé court dans Windows) : le clic du contact est déjà
    « oublié », le double-clic a besoin de deux clics."""
    assert held_click_events(450, 300) == [(33, 1), (462, 2)]


def test_long_press_after_a_snapped_double_tap_sends_nothing_more():
    """Le clic du contact était déjà le 2e d'un double-clic par deux tapes : tenir ensuite
    ne doit pas ajouter un 3e clic."""
    m = GestureStateMachine(ENGAGEMENT, PinchConfig(long_press_ms=450, double_click_snap=0.08,
                                                    double_click_ms=500), None, ABSOLUTE)
    t = activate(m)
    t, first = run(m, t, [PINCH, PINCH, OPEN])
    _, held = run(m, t, [PINCH] * 30)
    assert len(only(first, ClickAt)) == 1
    assert [e.count for e in only(held, ClickAt)] == [1]  # le 2e clic aimanté, rien après
    assert m.hold_progress == 1.0


def test_699_ms_is_not_yet_a_double_click():
    m = new_machine(long_press_ms=700)
    t0 = activate(m)
    m.update(t0, PINCH, P)
    events = []
    for dt in range(33, 700, 33):  # dernière image à 693 ms
        events += m.update(t0 + dt, PINCH, P)
    events += m.update(t0 + 699, PINCH, P)
    assert len(only(events, ClickAt)) == 1


def test_no_triple_click_by_snap_after_a_long_press_double_click():
    """Après le double-clic par appui long, la tape suivante n'est pas aimantée (sinon
    Windows verrait un triple-clic)."""
    m = new_machine(long_press_ms=700, double_click_snap=0.08, double_click_ms=500)
    t0 = activate(m)
    for dt in range(0, 760, 33):
        m.update(t0 + dt, PINCH, (0.50, 0.50))
    t = t0 + 760
    t, _ = run(m, t, [OPEN, OPEN], position=(0.51, 0.50))
    _, events = run(m, t, [PINCH, PINCH], position=(0.51, 0.50))
    assert only(events, ClickAt) == [ClickAt(*pin((0.51, 0.50)), "left", 1)]
    assert m.pin_kind == "click"


# --- Double-clic aimanté (deux tapes rapides) ----------------------------------------------------


def test_fast_double_tap_lands_on_the_first_click_pixel():
    m = new_machine(double_click_snap=0.08, double_click_ms=500)
    t = activate(m)
    t, first = run(m, t, [PINCH, PINCH, OPEN], position=(0.500, 0.50))
    _, second = run(m, t, [PINCH, PINCH], position=(0.505, 0.50))  # 0,025 taille de main
    point = ClickAt(*pin((0.500, 0.50)), "left", 1)
    assert only(first, ClickAt) == [point]
    assert only(second, ClickAt) == [point]
    assert m.pin_kind == "click_snap"


def test_second_tap_too_far_is_not_snapped():
    m = new_machine(double_click_snap=0.08, double_click_ms=500)
    t = activate(m)
    t, _ = run(m, t, [PINCH, PINCH, OPEN], position=(0.50, 0.50))
    _, second = run(m, t, [PINCH, PINCH], position=(0.55, 0.50))  # 0,25 taille de main
    assert only(second, ClickAt) == [ClickAt(*pin((0.55, 0.50)), "left", 1)]


def test_second_tap_too_late_is_not_snapped():
    m = new_machine(double_click_snap=0.08, double_click_ms=500)
    t = activate(m)
    t, _ = run(m, t, [PINCH, PINCH, OPEN], position=(0.500, 0.50))
    _, second = run(m, t + 600, [PINCH, PINCH], position=(0.505, 0.50))
    assert only(second, ClickAt) == [ClickAt(*pin((0.505, 0.50)), "left", 1)]


# --- Clic droit : pincement pouce-majeur ----------------------------------------------------------


def test_middle_in_contact_with_the_index_at_022_is_never_a_right_click():
    """Majeur en contact, index à 0,22 (sous enter 0,25 : en contact lui aussi) : c'est un
    glisser à trois doigts, pas un clic droit (erreur corrigée : index_far 0,20 -> 0,45)."""
    m = new_machine(index_far=0.45)
    t = activate(m)
    _, events = run(m, t, [features(pinch_ratio=0.22, pinch_middle=0.05)] * 4)
    assert [e for e in only(events, ClickAt) if e.button == "right"] == []
    assert len(only(events, PressAt)) == 1


def test_middle_first_then_index_arriving_is_a_drag_not_a_right_click():
    """Début d'un pincement à trois doigts où le majeur touche le premier : l'index (0,35,
    puis 0,30) n'est pas nettement écarté, la décision attend ; il arrive : glisser."""
    m = new_machine(index_far=0.45)
    t = activate(m)
    frames = [
        features(pinch_ratio=0.35, pinch_middle=0.05),
        features(pinch_ratio=0.30, pinch_middle=0.05),
        features(pinch_ratio=0.12, pinch_middle=0.05),
    ]
    _, events = run(m, t, frames)
    assert only(events, ClickAt) == []
    assert len(only(events, PressAt)) == 1


def test_middle_pinch_is_a_right_click_at_the_contact_point():
    m = new_machine()
    t = activate(m)
    m.update(t, MIDDLE, (0.50, 0.50))
    events = m.update(t + 33, MIDDLE, (0.51, 0.50))
    assert events == [ClickAt(*pin((0.50, 0.50)), "right", 1), MoveTo(*pin((0.51, 0.50)))]
    assert m.gesture_event == LABEL_RIGHT
    assert m.state == State.HOLDING
    _, later = run(m, t + 66, [MIDDLE] * 30)
    assert only(later, ClickAt) == []  # pas de double-clic droit par appui long
    m.update(t + 2000, OPEN, P)
    assert m.state == State.ACTIVE


def test_right_click_breaks_the_double_click_series():
    m = new_machine(double_click_snap=0.08, double_click_ms=500)
    t = activate(m)
    t, _ = run(m, t, [PINCH, PINCH, OPEN])
    t, _ = run(m, t, [MIDDLE, MIDDLE, OPEN])
    _, events = run(m, t, [PINCH, PINCH], position=(0.505, 0.50))
    assert m.pin_kind == "click"  # pas aimanté sur le clic gauche d'avant
    assert only(events, ClickAt) == [ClickAt(*pin((0.505, 0.50)), "left", 1)]


# --- Glisser : pouce + index + majeur --------------------------------------------------


def test_three_finger_pinch_drags_from_the_contact_point():
    m = new_machine()
    t = activate(m)
    m.update(t, THREE, (0.50, 0.50))
    events = m.update(t + 33, THREE, (0.52, 0.50))
    assert events == [PressAt(*pin((0.50, 0.50))), MoveTo(*pin((0.52, 0.50)))]
    assert m.state == State.DRAGGING
    assert m.gesture_event == LABEL_DRAG
    t += 66
    for i in range(5):  # le curseur suit la main, bouton enfoncé
        position = (0.54 + 0.02 * i, 0.50)
        assert m.update(t, THREE, position) == [MoveTo(*pin(position))]
        t += 33
    # Ouverture : le bouton n'est relâché qu'après drag_release_grace_ms (150 ms) d'ouverture
    # continue ; le curseur continue de suivre la main pendant la confirmation.
    assert m.update(t, OPEN, (0.64, 0.50)) == [MoveTo(*pin((0.64, 0.50)))]
    assert m.state == State.DRAGGING
    assert m.update(t + 150, OPEN, (0.66, 0.50)) == [Release(), MoveTo(*pin((0.66, 0.50)))]
    assert m.state == State.ACTIVE


@pytest.mark.parametrize("spike_frames", [1, 2])
def test_a_one_or_two_frame_spike_does_not_release_the_drag(spike_frames):
    """Bug du protocole v5 (trois_doigts_maintenu_main_gauche) : pendant un déplacement
    rapide, une image bruitée au-dessus de exit + release_fast_margin lâchait le glisser,
    puis le pincement restant donnait un clic et un double-clic. Pendant un glisser : ni
    relâchement rapide, ni relâchement relatif, et 150 ms d'ouverture continue."""
    m = new_machine(release_fast_margin=0.05, release_rise=0.15, release_grace_ms=66,
                    drag_release_grace_ms=150, long_press_ms=700)
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    spike = features(pinch_ratio=0.80, pinch_middle=0.05)  # bien au-dessus de exit + marge
    frames = [THREE] * 3 + [spike] * spike_frames + [PINCH] * 30  # puis 1 s de pincement
    _, events = run(m, t, frames)
    assert only(events, Release) == []
    assert only(events, ClickAt) == []  # ni clic, ni double-clic fantôme
    assert m.state == State.DRAGGING


def test_a_real_opening_releases_the_drag_after_the_grace():
    m = new_machine(release_fast_margin=0.05, drag_release_grace_ms=150)
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    t0 = t
    released_at = None
    for i in range(10):
        if only(m.update(t0 + 33 * i, OPEN, P), Release):
            released_at = 33 * i
            break
    assert released_at is not None
    assert 150 <= released_at < 200  # pas avant 150 ms d'ouverture continue
    assert m.state == State.ACTIVE


def test_an_opening_interrupted_by_a_re_pinch_starts_over():
    m = new_machine(drag_release_grace_ms=150)
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    t, events = run(m, t, [OPEN] * 3 + [PINCH] + [OPEN] * 3)  # 99 ms, re-pince, 99 ms
    assert only(events, Release) == []
    assert m.state == State.DRAGGING


def test_negative_drag_release_grace_is_rejected_in_french():
    with pytest.raises(ValueError, match="drag_release_grace_ms"):
        new_machine(drag_release_grace_ms=-1)


def test_middle_finger_leaving_alone_does_not_end_the_drag():
    """Le majeur ne sert qu'au démarrage : s'il s'écarte en route, le glisser continue."""
    m = new_machine()
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    t, events = run(m, t, [PINCH, PINCH, PINCH])  # majeur parti, pouce-index toujours fermés
    assert only(events, Release) == []
    assert m.state == State.DRAGGING


def test_three_finger_start_never_sends_a_left_click():
    """Début d'un pincement à trois doigts : l'index touche d'abord, le majeur arrive deux
    images plus tard. La décision attend : aucun clic gauche, seulement le glisser."""
    m = new_machine()
    t = activate(m)
    frames = [
        features(pinch_ratio=0.10, pinch_middle=0.18),  # contact index, majeur entre 0,10 et 0,20
        features(pinch_ratio=0.10, pinch_middle=0.14),
        features(pinch_ratio=0.10, pinch_middle=0.06),  # le majeur touche
        THREE,
    ]
    _, events = run(m, t, frames)
    assert only(events, ClickAt) == []
    assert only(events, PressAt) == [PressAt(*pin(P))]
    assert m.state == State.DRAGGING


def test_ambiguous_contact_becomes_a_left_click_after_decide_frames():
    """Le majeur reste entre son seuil d'entrée et sa marge : au bout de decide_frames
    images, en cas de doute, c'est un clic gauche (jamais trois doigts)."""
    m = new_machine(decide_frames=3)
    t = activate(m)
    doubt = features(pinch_ratio=0.10, pinch_middle=0.15)
    m.update(t, doubt, P)
    assert only(m.update(t + 33, doubt, P), ClickAt) == []  # on attend
    events = m.update(t + 66, doubt, P)
    assert only(events, ClickAt) == [ClickAt(*pin(P), "left", 1)]
    assert m.ambiguous
    assert m.decision_ms == 66


def test_profile_hand_with_a_still_middle_finger_clicks_left_not_drag():
    """Main de profil : le majeur paraît collé au pouce (0,08) mais ne bouge pas. Avec la
    condition de fermeture du majeur, le contact de l'index reste un clic gauche."""
    m = new_machine(min_middle_closing_speed=0.4)
    # Main déjà de profil à l'activation (majeur à 0,08 depuis longtemps). NB : le passage
    # de la main ouverte au profil, lui, peut « fermer » le majeur à l'image : c'est mesuré
    # par la séquence main_repos_profil_gauche du protocole v5.
    profile_open = features(pinch_ratio=0.8, extended_fingers=4, extension=1.5,
                            pinch_middle=0.08)
    t = 0
    while t <= 330:
        m.update(t, profile_open, P)
        t += 33
    still = features(pinch_ratio=0.8, pinch_middle=0.08)
    t, events = run(m, t, [still] * 10)  # majeur immobile près du pouce : pas un contact
    assert only(events, ClickAt) == []
    assert m.state == State.ACTIVE
    _, events = run(m, t, [features(pinch_ratio=0.10, pinch_middle=0.08)] * 4)
    assert only(events, PressAt) == []
    assert only(events, ClickAt) == [ClickAt(*pin(P), "left", 1)]


def test_without_the_closing_condition_the_profile_hand_would_drag():
    """Même situation sans la condition : le majeur « touche » et c'est un glisser (l'erreur
    la plus grave). D'où min_middle_closing_speed en attendant les données v5."""
    m = new_machine(min_middle_closing_speed=0.0)
    t = activate(m)
    _, events = run(m, t, [features(pinch_ratio=0.10, pinch_middle=0.08)] * 4)
    assert len(only(events, PressAt)) == 1


def test_middle_closing_toward_the_thumb_is_accepted():
    m = new_machine(min_middle_closing_speed=0.4)
    t = activate(m)
    frames = []
    for value in (0.60, 0.50, 0.40, 0.30, 0.20, 0.12, 0.05, 0.05):  # le majeur se ferme
        frames.append(features(pinch_ratio=0.8, pinch_middle=value))
    _, events = run(m, t, frames)
    assert only(events, ClickAt) == [ClickAt(*pin(P), "right", 1)]


# --- Anti-poing pour les trois pincements -----------------------------------------------

FIST_EXTENSIONS = (0.4, 0.4, 0.4, 0.4)


@pytest.mark.parametrize("pinch_ratio, pinch_middle", [(0.10, 1.0), (0.80, 0.05), (0.10, 0.05)])
def test_fist_is_refused_for_every_gesture(pinch_ratio, pinch_middle):
    """Poing (tous les doigts repliés), pouce posé sur l'index, le majeur ou les deux."""
    m = new_machine(rule="D", fingers=FingersConfig(folded_below=0.65))
    t = activate(m)
    fist = features(pinch_ratio=pinch_ratio, pinch_middle=pinch_middle,
                    extensions=FIST_EXTENSIONS)
    _, events = run(m, t, [fist] * 6)
    assert only(events, (ClickAt, PressAt)) == []
    assert m.state == State.ACTIVE


@pytest.mark.parametrize("guard, drags", [("free", 0), ("pinching", 1)])
def test_three_finger_guard_with_ring_and_pinky_folded(guard, drags):
    """Trois doigts, annulaire et auriculaire repliés : refusé par la garde « doigt libre »,
    accepté par « index et majeur non repliés » (à départager par v5)."""
    m = new_machine(rule="D", fingers=FingersConfig(folded_below=0.65), three_finger_guard=guard)
    t = activate(m)
    folded = features(pinch_ratio=0.10, pinch_middle=0.05, extensions=(0.9, 0.9, 0.4, 0.4))
    _, events = run(m, t, [folded] * 4)
    assert len(only(events, PressAt)) == drags


def test_unknown_three_finger_guard_is_rejected_in_french():
    with pytest.raises(ValueError, match="three_finger_guard inconnu"):
        new_machine(three_finger_guard="both")


# --- Pointage relatif ---------------------------------------------------------------------------


def test_relative_pointing_uses_plain_clicks_and_press():
    m = new_machine(pointer=RELATIVE, long_press_ms=200)
    t = activate(m)
    t, events = run(m, t, [PINCH] * 8 + [OPEN])
    # Appui long à 200 ms, moins de 500 ms après le clic du contact : 1 clic de complément.
    assert only(events, Click) == [Click("left", 1), Click("left", 1)]
    t, events = run(m, t, [MIDDLE, MIDDLE, OPEN])
    assert only(events, Click) == [Click("right", 1)]
    _, events = run(m, t, [THREE, THREE] + [OPEN] * 6)  # ouverture tenue > 150 ms
    assert only(events, (Press, Release)) == [Press(), Release()]


# --- Reprise par la main dominante ----------------------------------------------------------------


def test_take_over_releases_a_drag_and_stays_active():
    m = new_machine()
    t = activate(m)
    run(m, t, [THREE, THREE])
    assert m.take_over(t + 100) == [Release()]
    assert m.state == State.ACTIVE
    assert new_machine().take_over(0) == []


# --- Raisons d'un refus d'entrée ------------------------------------------------------------------


def test_entry_block_explains_each_situation():
    m = new_machine(rule="D", fingers=FingersConfig(folded_below=0.65))
    m.update(0, OPEN, P)
    assert m.entry_block == "veille"
    t = activate(m)
    m.update(t, HALF, P)
    assert m.entry_block == "ratio"
    m.update(t + 33, features(pinch_ratio=0.10, extensions=FIST_EXTENSIONS), P)
    assert m.entry_block == "autres_doigts"
    m.update(t + 66, PINCH, P)
    m.update(t + 99, PINCH, P)
    assert m.entry_block == "pincement_en_cours"


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("measure", MEASURES)
def test_every_rule_and_measure_builds_a_machine(rule, measure):
    m = new_machine(rule=rule, measure=measure)
    activate(m)


# --- Configuration du projet ------------------------------------------------------------------


def test_project_configuration_builds_a_machine():
    cfg = load_config(local_path=None)
    m = GestureStateMachine(cfg.engagement, cfg.pinch, cfg.fingers, cfg.pointer)
    assert m.state == State.IDLE


def test_project_configuration_keeps_the_safeguards():
    """Garde-fous en service : exemption de la 2e tape (règle F), vitesse au contact,
    relâchement relatif, appui long entre les clics brefs et les pincements tenus."""
    pinch = load_config(local_path=None).pinch
    assert pinch.rule == "F"
    assert pinch.closing_grace_ms > 0
    assert pinch.closing_grace_max_speed > 0
    assert pinch.double_click_snap > 0
    assert pinch.max_contact_speed > 0
    assert pinch.release_rise > 0
    assert 250 < pinch.long_press_ms < 1000


def test_project_configuration_is_consistent_after_the_v5_data():
    """Seuils réglés sur le protocole v5 (2026-12-22) : cohérence entre eux."""
    pinch = load_config(local_path=None).pinch
    assert pinch.index_far > pinch.enter  # sinon un index en contact compterait comme loin
    assert pinch.middle_enter < pinch.middle_far  # une zone de doute entre les deux
    assert pinch.middle_enter < pinch.middle_exit  # hystérésis du clic droit
    assert pinch.three_finger_guard == "pinching"
    assert pinch.drag_release_grace_ms >= pinch.release_grace_ms


# --- Séquences réelles (logs du 2026-11-24 et 25, majeur supposé loin) -------------------------


def replay(sequence, rule="D", fingers=None, hand_size=0.2, **pinch_args):
    """Rejoue une séquence réelle, règle D par défaut. `hand_size` : le log ne la garde pas.
    Appui long désactivé par défaut : ces séquences (novembre, avant le double-clic par appui
    long) testent la séparation des tapes et les conditions d'entrée ; des tapes fusionnées
    tenues plus de long_press_ms y ajouteraient un clic de complément."""
    pinch_args.setdefault("long_press_ms", 0)
    pinch = PinchConfig(rule=rule, release_grace_ms=66, release_cancel_margin=0.05,
                        **pinch_args)
    m = GestureStateMachine(ENGAGEMENT, pinch, fingers, pointer=ABSOLUTE)
    t0, _, _, position, _ = sequence[0]
    t = t0 - 400
    while t < t0:
        m.update(t, OPEN, position)  # activation au point de départ
        t += 33
    events = []
    for t, ratio, extensions, position, speed in sequence:
        f = replace(features(pinch_ratio=ratio, extensions=extensions), hand_size=hand_size)
        for event in m.update(t, f, position, speed):
            events.append((t, event))
    return events


def clicks(events, count=1):
    """Instants des clics gauches (`count` 1 = clic, 2 = double-clic par appui long)."""
    times = []
    for t, event in events:
        if isinstance(event, ClickAt) and event.button == "left" and event.count == count:
            times.append(t)
    return times


def test_real_fast_taps_merged_without_the_fast_release():
    """Bug du 2026-11-24 : 14 tapes rapides, peu de clics séparés sans relâchement rapide."""
    assert len(clicks(replay(REAL_TAPS))) == 5


def test_real_fast_taps_are_separated_with_the_fast_release():
    events = replay(REAL_TAPS, release_fast_margin=0.05, long_press_ms=450)
    assert len(clicks(events)) == 11
    assert clicks(events, count=2) == []  # tapes brèves : aucun double-clic par appui long


def test_real_taps_land_on_the_first_click_pixel_with_the_snap():
    events = replay(REAL_TAPS, release_fast_margin=0.05, double_click_snap=0.08)
    points = set()
    for _, event in events:
        if isinstance(event, ClickAt):
            points.add((event.u, event.v))
    assert len(points) == 1
    plain = replay(REAL_TAPS, release_fast_margin=0.05)
    plain_points = set()
    for _, event in plain:
        if isinstance(event, ClickAt):
            plain_points.add((event.u, event.v))
    assert len(plain_points) > 1


def test_real_fast_moves_are_refused_by_the_contact_speed():
    """72 140 et 72 421 ms : pincements pendant un geste rapide (3,06 et 1,87 au contact)."""
    assert len(clicks(replay(REAL_FAST_MOVES, release_fast_margin=0.05))) == 2
    assert clicks(replay(REAL_FAST_MOVES, release_fast_margin=0.05,
                         max_contact_speed=1.8)) == []


def test_real_slow_release_is_a_single_click():
    """79 296 ms : relâchement lent qui oscille autour d'exit (344 ms) : un seul clic, et pas
    de double-clic (344 ms < long_press_ms)."""
    pinch = PinchConfig(rule="D", release_grace_ms=66, release_cancel_margin=0.05,
                        release_fast_margin=0.05)
    m = GestureStateMachine(ENGAGEMENT, pinch, FingersConfig(folded_below=0.8), ABSOLUTE)
    activate(m)
    events = []
    for t, ratio in REAL_RELEASE:
        events += m.update(t, features(pinch_ratio=ratio, extension=1.05), P)
    assert only(events, ClickAt) == [ClickAt(*pin(P), "left", 1)]
    assert only(events, PressAt) == []


@pytest.mark.parametrize("sequence", [MERGED_TAPS_13250, MERGED_TAPS_58375])
def test_merged_real_taps_are_one_click_without_release_rise(sequence):
    assert len(clicks(replay(sequence, release_fast_margin=0.05))) == 1


@pytest.mark.parametrize("sequence", [MERGED_TAPS_13250, MERGED_TAPS_58375])
def test_release_rise_separates_the_merged_real_taps(sequence):
    assert len(clicks(replay(sequence, release_fast_margin=0.05, release_rise=0.15))) == 2


def test_release_rise_is_not_used_during_a_drag():
    m = new_machine(release_rise=0.15)
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    events = m.update(t, features(pinch_ratio=0.33, pinch_middle=0.05), P)  # remontée de 0,23
    assert only(events, Release) == []
    assert m.state == State.DRAGGING


def replay_rule_f(sequence, closing_grace_ms, **overrides):
    """Réglages de l'essai du 2026-11-25 : règle F, min_closing_speed 0,4."""
    settings = {"min_closing_speed": 0.4, "closing_grace_ms": closing_grace_ms,
                "closing_grace_max_speed": 1.0, "release_fast_margin": 0.05,
                "release_rise": 0.15, "double_click_snap": 0.08}
    for name in overrides:
        settings[name] = overrides[name]
    return replay(sequence, rule="F", **settings)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_rule_f_keeps_real_double_clicks_with_the_grace(index):
    assert len(clicks(replay_rule_f(REAL_DOUBLE_CLICKS[index], closing_grace_ms=300))) == 2


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_rule_f_without_grace_refuses_or_delays_the_second_tap(index):
    with_grace = clicks(replay_rule_f(REAL_DOUBLE_CLICKS[index], closing_grace_ms=300))
    without = clicks(replay_rule_f(REAL_DOUBLE_CLICKS[index], closing_grace_ms=0))
    assert without[0] == with_grace[0]
    if len(without) == 2:
        assert without[1] - with_grace[1] >= 90
    else:
        assert len(without) == 1


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_contact_speed_keeps_the_real_double_clicks(index):
    events = replay_rule_f(REAL_DOUBLE_CLICKS[index], closing_grace_ms=300,
                           max_contact_speed=1.8)
    assert len(clicks(events)) == 2


def replay_with_folded_below(sequence, folded_below):
    fingers = FingersConfig(folded_below=folded_below, folded_below_3d=0.91)
    return replay(sequence, rule="F", fingers=fingers, min_closing_speed=0.4,
                  closing_grace_ms=300, closing_grace_max_speed=1.0, double_click_snap=0.08,
                  release_fast_margin=0.05, release_rise=0.15)


def test_left_click_refused_with_087_is_accepted_with_065():
    assert clicks(replay_with_folded_below(LEFT_CLICK_102531, 0.87)) == []
    assert len(clicks(replay_with_folded_below(LEFT_CLICK_102531, 0.65))) == 1


def test_fast_closing_fist_is_still_refused_with_065():
    fist = (1.0, 0.45, 0.45, 0.45)
    sequence = []
    ratios = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.5, 0.1, 0.08, 0.08, 0.08]
    for i in range(len(ratios)):
        sequence.append((1000 + 33 * i, ratios[i], fist, (0.5, 0.5), 0.2))
    assert clicks(replay_with_folded_below(sequence, 0.65)) == []


def replay_crossing(**overrides):
    """Traversée rapide du log 17-54-53, réglages en service (règle F, folded_below 0,65)."""
    settings = {"min_closing_speed": 0.4, "closing_grace_ms": 300,
                "closing_grace_max_speed": 1.0, "double_click_snap": 0.08,
                "release_fast_margin": 0.05, "release_rise": 0.15}
    for name in overrides:
        settings[name] = overrides[name]
    fingers = FingersConfig(folded_below=0.65, folded_below_3d=0.91)
    return replay(FAST_CROSSING_64827, rule="F", fingers=fingers, hand_size=0.33, **settings)


def test_fast_contact_after_a_click_is_not_exempted():
    """64 827 ms n'est plus exempté ; LIMITE : le pic de fermeture de 65 014 ms (poignet
    5,54) entre quand même sans max_contact_speed."""
    assert clicks(replay_crossing()) == [64343, 65046]


def test_fast_contact_was_exempted_without_the_candidate_conditions():
    assert clicks(replay_crossing(double_click_snap=1.0, closing_grace_max_speed=100)) == \
        [64343, 64875]


def test_contact_speed_refuses_the_whole_fast_crossing():
    assert clicks(replay_crossing(max_contact_speed=1.8)) == [64343]


# --- Exemption de la 2e tape ------------------------------------------------------------------


def machine_rule_f():
    return new_machine(rule="F", min_closing_speed=0.4, closing_grace_ms=300,
                       closing_grace_max_speed=1.0, double_click_snap=0.08)


def re_pinch_after(m, t, position):
    """Relâche, puis repince aussitôt au même endroit, poignet lent."""
    m.update(t, OPEN, position, 0.2)
    m.update(t + 33, PINCH, position, 0.2)
    return m.second_tap_candidate


def test_second_tap_candidate_after_a_left_click():
    m = machine_rule_f()
    t = activate(m)
    m.update(t, OPEN, P, 0.2)
    for dt in range(300, 600, 33):
        m.update(t + dt, PINCH, P, 0.2)
    assert m.state == State.HOLDING
    assert re_pinch_after(m, t + 600, P)
    assert m.closing_speed <= 0  # pas de fermeture mesurée...
    assert m.state == State.DECIDING  # ... mais exempté : la 2e tape est acceptée


def test_no_second_tap_candidate_after_a_drag():
    m = machine_rule_f()
    t = activate(m)
    m.update(t, OPEN, P, 0.2)
    closing_three = []
    for value in (0.6, 0.4, 0.2, 0.1, 0.1):  # index et majeur se ferment ensemble
        closing_three.append(features(pinch_ratio=value, pinch_middle=value / 2))
    for i in range(len(closing_three)):
        m.update(t + 300 + 33 * i, closing_three[i], P, 0.2)
    assert m.state == State.DRAGGING
    for dt in range(500, 700, 33):  # ouverture tenue 200 ms : fin du glisser
        m.update(t + dt, OPEN, P, 0.2)
    assert m.state == State.ACTIVE
    # Après un glisser, un nouveau contact n'est jamais candidat 2e tape (pas d'exemption de
    # fermeture). Depuis drag_release_grace_ms, la fin du glisser demande 150 ms d'ouverture :
    # le contact suivant montre alors une vraie fermeture, et il est accepté normalement.
    assert not re_pinch_after(m, t + 700, P)


# --- Défilement à deux doigts ---------------------------------------------------------------

TWO = features(pinch_ratio=0.9, pinch_middle=0.9, extensions=(1.1, 1.1, 0.3, 0.3))


def scroll_machine(pointer=ABSOLUTE, **scroll_args):
    return GestureStateMachine(ENGAGEMENT, PinchConfig(), None, pointer,
                               scroll=ScrollConfig(**scroll_args))


def enter_scroll(m, t, position=P):
    """Posture deux doigts tenue jusqu'à l'entrée en défilement ; renvoie l'instant suivant."""
    for _ in range(ScrollConfig().enter_frames):
        m.update(t, TWO, position)
        t += 33
    assert m.state == State.SCROLLING
    return t


def test_scroll_starts_after_enter_frames_of_stable_posture():
    m = scroll_machine()
    t = activate(m)
    for _ in range(4):
        m.update(t, TWO, P)
        t += 33
        assert m.state == State.ACTIVE
    assert m.update(t, TWO, P) == []  # 5e image : entrée, le curseur se fige
    assert m.state == State.SCROLLING
    assert m.scroll_posture == "oui"


def test_frozen_cursor_option_while_the_content_follows_the_hand():
    """Option freeze_cursor true : curseur figé pendant le défilement."""
    m = scroll_machine(freeze_cursor=True)
    t = enter_scroll(m, activate(m))
    scrolls = []
    for i in range(1, 15):  # la main monte de 0,01 par image (0,05 taille de main)
        events = m.update(t, TWO, (0.5, 0.5 - 0.01 * i))
        t += 33
        assert only(events, MoveTo) == []  # curseur figé
        scrolls += only(events, Scroll)
    assert m.scroll_axis == "v"
    total_dy = 0.0
    for s in scrolls:
        assert s.dx == 0.0
        total_dy += s.dy
    assert total_dy < 0  # sens naturel : main qui monte, contenu qui monte


def test_no_scroll_during_a_pinch_and_only_from_active():
    """Pincement pouce-index tenu, puis posture deux doigts : il faut revenir en ACTIF puis
    tenir la posture enter_frames images, jamais de défilement pendant le pincement."""
    m = scroll_machine()
    t = activate(m)
    t, events = run(m, t, [PINCH] * 6)
    assert m.state == State.HOLDING
    assert only(events, Scroll) == []
    t, _ = run(m, t, [TWO])  # le pouce s'ouvre : fin du pincement (image non comptée)
    assert m.state == State.ACTIVE
    t, _ = run(m, t, [TWO] * 4)
    assert m.state == State.ACTIVE  # 4 images de posture en ACTIF seulement
    run(m, t, [TWO])
    assert m.state == State.SCROLLING


def test_no_scroll_during_a_drag():
    m = scroll_machine()
    t = activate(m)
    t, _ = run(m, t, [THREE, THREE])
    assert m.state == State.DRAGGING
    _, events = run(m, t, [features(pinch_ratio=0.1, pinch_middle=0.05,
                                    extensions=(1.1, 1.1, 0.3, 0.3))] * 10)
    assert only(events, Scroll) == []
    assert m.state == State.DRAGGING


def test_leaving_the_posture_exits_after_the_grace():
    m = scroll_machine(exit_grace_ms=150)
    t = enter_scroll(m, activate(m))
    t, _ = run(m, t, [OPEN] * 4)  # 99 ms hors posture
    assert m.state == State.SCROLLING
    run(m, t + 30, [OPEN])  # 150 ms
    assert m.state == State.ACTIVE


def test_a_short_posture_glitch_does_not_exit_nor_jump():
    """Deux images hors posture au milieu d'un défilement : on reste, et la reprise repart
    d'un nouvel ancrage (aucun cran pour le mouvement fait pendant le trou)."""
    m = scroll_machine()
    t = enter_scroll(m, activate(m))
    m.update(t, OPEN, (0.5, 0.3))
    m.update(t + 33, OPEN, (0.5, 0.2))  # la main a bougé de 0,3 pendant le trou
    events = m.update(t + 66, TWO, (0.5, 0.2))
    assert m.state == State.SCROLLING
    assert only(events, Scroll) == []


def test_thumb_contact_exits_the_scroll_at_once():
    """Le pouce touche l'index : sortie immédiate du défilement. Sans délai de blocage
    (post_exit_block_ms 0), le contact donne aussitôt un clic normal ; avec le délai par
    défaut, voir test_contact_during_the_block_is_refused_and_logged."""
    m = scroll_machine(post_exit_block_ms=0)
    t = enter_scroll(m, activate(m))
    m.update(t, PINCH, P)  # le pouce touche l'index : sortie immédiate
    assert m.state == State.ACTIVE
    _, events = run(m, t + 33, [PINCH, PINCH])
    assert len(only(events, ClickAt)) == 1


def test_cursor_gap_is_absorbed_by_the_hand_movement_after_the_scroll():
    """Défilement en montant (main de 0,5 à 0,3, curseur figé à 0,5), sortie : pas de saut ;
    main immobile, curseur immobile ; main qui redescend vers le curseur : le curseur la suit
    moins vite, dans le même sens, jusqu'à la rejoindre. Écart de 1/3 d'écran, résorbé de
    0,5 x le mouvement de la main : il faut 2/3 d'écran de mouvement (0,40 d'image)."""
    m = scroll_machine(freeze_cursor=True, exit_grace_ms=0)
    t = enter_scroll(m, activate(m))
    frozen = pin(P)
    for i in range(1, 11):
        m.update(t, TWO, (0.5, 0.5 - 0.02 * i))
        t += 33
    hand = (0.5, 0.3)
    assert only(m.update(t, OPEN, hand), MoveTo) == []  # sortie : aucun saut
    assert m.state == State.ACTIVE
    t += 33
    assert m.update(t, OPEN, hand) == []  # main immobile : curseur immobile
    previous = frozen
    for i in range(1, 46):
        t += 33
        events = m.update(t, OPEN, (0.5, 0.3 + 0.01 * i))  # la main redescend jusqu'à 0,75
        moves = only(events, MoveTo)
        if moves:
            assert moves[-1].v >= previous[1]  # jamais à l'opposé de la main
            previous = (moves[-1].u, moves[-1].v)
    assert previous[1] == pytest.approx(pin((0.5, 0.75))[1], abs=1e-6)  # rejointe


def test_jump_mode_puts_the_cursor_on_the_hand_at_once():
    m = scroll_machine(freeze_cursor=True, exit_grace_ms=0, exit_cursor="jump")
    t = enter_scroll(m, activate(m))
    for i in range(1, 11):
        m.update(t, TWO, (0.5, 0.5 - 0.02 * i))
        t += 33
    assert only(m.update(t, OPEN, (0.5, 0.3)), MoveTo) == [MoveTo(*pin((0.5, 0.3)))]


def test_pinned_click_after_a_scroll_lands_on_the_displayed_cursor():
    """Écart non résorbé : le clic part de la position AFFICHÉE du curseur (main + écart),
    pas de la main seule."""
    m = scroll_machine(freeze_cursor=True, exit_grace_ms=0, post_exit_block_ms=0)
    t = enter_scroll(m, activate(m))
    for i in range(1, 11):
        m.update(t, TWO, (0.5, 0.5 - 0.02 * i))
        t += 33
    hand = (0.5, 0.3)
    t, _ = run(m, t, [OPEN, OPEN], position=hand)
    _, events = run(m, t, [PINCH, PINCH], position=hand)
    displayed = pin(P)  # le curseur est resté au point figé
    assert only(events, ClickAt) == [ClickAt(displayed[0], displayed[1], "left", 1)]


def test_gap_is_reset_when_going_idle():
    m = scroll_machine(freeze_cursor=True, exit_grace_ms=0)
    t = enter_scroll(m, activate(m))
    for i in range(1, 11):
        m.update(t, TWO, (0.5, 0.5 - 0.02 * i))
        t += 33
    m.update(t, OPEN, (0.5, 0.3))
    m.update(t + 1100, None, None)  # main perdue : veille
    assert m.state == State.IDLE
    t += 1200
    for i in range(12):
        m.update(t + 33 * i, OPEN, (0.5, 0.3))
    events = m.update(t + 33 * 12, OPEN, (0.5, 0.31))
    assert only(events, MoveTo) == [MoveTo(*pin((0.5, 0.31)))]  # plus d'écart


def test_relative_pointing_scrolls_without_moving_nor_jumping():
    m = scroll_machine(freeze_cursor=True, pointer=RELATIVE, exit_grace_ms=0)
    t = enter_scroll(m, activate(m))
    events = []
    for i in range(1, 11):
        events += m.update(t, TWO, (0.5, 0.5 - 0.02 * i))
        t += 33
    assert only(events, Move) == []
    assert only(events, Scroll) != []
    assert only(m.update(t, OPEN, (0.5, 0.3)), Move) == []  # sortie : pas de saut relatif


def test_scroll_can_be_disabled():
    m = scroll_machine(enabled=False)
    t = activate(m)
    run(m, t, [TWO] * 10)
    assert m.state == State.ACTIVE


def run_speed(m, t, frames, speed, position=P):
    for f in frames:
        m.update(t, f, position, speed)
        t += 33
    return t


def test_fast_wrist_prevents_entering_the_scroll():
    """Pointage rapide main ouverte (v6) : annulaire et auriculaire à moitié repliés, la
    posture passe, mais le poignet va à 3,8 tailles de main / s : pas de défilement."""
    m = scroll_machine(max_entry_speed=1.2)
    t = activate(m)
    run_speed(m, t, [TWO] * 20, speed=3.8)
    assert m.state == State.ACTIVE
    assert m.scroll_posture == "mouvement"


def test_slow_wrist_enters_the_scroll():
    m = scroll_machine(max_entry_speed=1.2)
    t = activate(m)
    run_speed(m, t, [TWO] * 5, speed=0.6)
    assert m.state == State.SCROLLING


def test_one_fast_frame_restarts_the_posture_count():
    """La vitesse doit rester sous le seuil pendant TOUTES les images comptées."""
    m = scroll_machine(max_entry_speed=1.2)
    t = activate(m)
    t = run_speed(m, t, [TWO] * 4, speed=0.6)
    t = run_speed(m, t, [TWO], speed=2.0)
    t = run_speed(m, t, [TWO] * 4, speed=0.6)
    assert m.state == State.ACTIVE
    run_speed(m, t, [TWO], speed=0.6)
    assert m.state == State.SCROLLING


def test_clutch_window_allows_a_fast_return():
    """Débrayage : sortie du défilement, retour rapide (poignet à 2,5), reprise : pas de
    condition de vitesse pendant clutch_window_ms ; après, elle s'applique de nouveau."""
    m = scroll_machine(max_entry_speed=1.2, clutch_window_ms=1500, exit_grace_ms=0)
    t = activate(m)
    t = run_speed(m, t, [TWO] * 5, speed=0.6)
    assert m.state == State.SCROLLING
    t = run_speed(m, t, [OPEN] * 3, speed=2.5)  # on lâche et on revient vite
    assert m.state == State.ACTIVE
    t = run_speed(m, t, [TWO] * 5, speed=2.5)  # reprise rapide, dans la fenêtre
    assert m.state == State.SCROLLING
    t = run_speed(m, t, [OPEN], speed=0.6)  # nouvelle sortie
    t = run_speed(m, t + 2000, [TWO] * 10, speed=2.5)  # fenêtre passée : trop rapide
    assert m.state == State.ACTIVE


def test_cursor_follows_the_hand_during_the_scroll_by_default():
    """Défaut (freeze_cursor false) : le curseur suit la main pendant tout le défilement, et
    aucun écart n'est créé à la sortie (test réel : figé puis absorbé, il restait à
    500-1000 px de la main)."""
    m = scroll_machine(exit_grace_ms=0)
    t = enter_scroll(m, activate(m))
    position = P
    for i in range(1, 11):
        position = (0.5, 0.5 - 0.02 * i)
        events = m.update(t, TWO, position)
        t += 33
        assert only(events, MoveTo) == [MoveTo(*pin(position))]  # sur la main, à chaque image
    events = m.update(t, OPEN, (0.5, 0.29))  # sortie
    assert m.state == State.ACTIVE
    assert only(events, MoveTo) == [MoveTo(*pin((0.5, 0.29)))]  # toujours sur la main
    assert m._offset == (0.0, 0.0)


# --- Après un défilement : pas de pincement parasite, pas de veille anticipée ---------------
# Séquences réelles du log 2026-12-22_17-46-38 (test dans un tableur).

PROJECT = load_config(local_path=None)
ASPECT = 640 / 480


def real_features(values) -> HandFeatures:
    thumb_index, thumb_middle, extensions, gap, _, _ = values
    return replace(features(pinch_ratio=thumb_index, pinch_middle=thumb_middle,
                            extensions=extensions),
                   index_middle_gap=gap if gap is not None else 0.3)


def replay_after_scroll(frames, pointer_from_wrist=False, **scroll_overrides):
    """Réglages du projet ; activation et entrée en défilement simulées juste avant la
    séquence réelle, puis les images du log. Renvoie (machine, événements (t, e), instants de
    sortie du défilement, instant de la 1re veille)."""
    scroll = replace(PROJECT.scroll, **scroll_overrides)
    m = GestureStateMachine(PROJECT.engagement, PROJECT.pinch, PROJECT.fingers, ABSOLUTE,
                            scroll=scroll)
    t0 = frames[0][0]
    t = t0 - 1200
    while t < t0 - 600:
        m.update(t, OPEN, P, 0.1)
        t += 33
    while t < t0:
        m.update(t, TWO, P, 0.1, (0.6 * ASPECT, 0.5), 0.2)
        t += 33
    assert m.state == State.SCROLLING
    events = []
    exits = []
    idle_at = None
    previous = m.state
    for t, values in frames:
        if values is None:
            step = m.update(t, None, None)
        else:
            wrist = values[4]
            pointer = wrist if pointer_from_wrist else P
            step = m.update(t, real_features(values), pointer, values[5],
                            (wrist[0] * ASPECT, wrist[1]), 0.2)
        for e in step:
            events.append((t, e))
        if previous == State.SCROLLING and m.state != State.SCROLLING:
            exits.append(t)
        if m.state == State.IDLE and idle_at is None:
            idle_at = t
        previous = m.state
    return m, events, exits, idle_at


def pinch_events(events):
    found = []
    for t, e in events:
        if isinstance(e, (ClickAt, PressAt, Click, Press)):
            found.append((t, e))
    return found


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_real_parasitic_drags_after_a_scroll_are_blocked(index):
    """Les 4 glisser parasites du log (77 à 266 ms après la sortie du défilement, doigts qui
    se replient vers le pouce en relâchant la posture) : plus rien avec
    post_exit_block_ms 400 ; sans ce délai, la machine reproduit le glisser du log."""
    frames = PARASITIC_DRAGS[index]
    m, events, exits, _ = replay_after_scroll(frames)
    assert exits and abs(exits[0] - PARASITIC_DRAG_EXITS[index]) <= 70  # même sortie
    assert pinch_events(events) == []
    _, old_events, _, _ = replay_after_scroll(frames, post_exit_block_ms=0)
    assert any(isinstance(e, PressAt) for _, e in pinch_events(old_events))  # le bug


def scroll_then(m, t, after):
    """Défilement simulé, sortie main ouverte, puis les images `after` (liste de features,
    une toutes les 33 ms à partir de la sortie). Renvoie (instant de sortie, événements)."""
    t = enter_scroll(m, t)
    m.update(t, OPEN, P, 0.1)
    while m.state == State.SCROLLING:
        t += 33
        m.update(t, OPEN, P, 0.1)
    exit_ms = t
    events = []
    for f in after:
        t += 33
        events += m.update(t, f, P, 0.1)
    return exit_ms, events


def test_contact_500_ms_after_the_scroll_is_a_normal_click():
    m = scroll_machine(post_exit_block_ms=400)
    _, events = scroll_then(m, activate(m), [OPEN] * 14 + [PINCH] * 3)  # contact à 495 ms
    assert len(only(events, ClickAt)) == 1


def test_contact_during_the_block_is_refused_and_logged():
    m = scroll_machine(post_exit_block_ms=400)
    _, events = scroll_then(m, activate(m), [OPEN] * 3 + [PINCH] * 3)  # contact à 132 ms
    assert only(events, (ClickAt, PressAt)) == []
    assert m.entry_block == "apres_defilement"


def test_pinch_held_past_the_block_triggers_nothing_until_released():
    """Contact pendant le délai, tenu au-delà : pas de glisser ni de clic différé ; après
    l'avoir relâché, un nouveau pincement passe normalement."""
    m = scroll_machine(post_exit_block_ms=400)
    held = [features(pinch_ratio=0.10, pinch_middle=0.05,
                     extensions=(1.1, 1.1, 0.3, 0.3))] * 25  # trois doigts tenus 825 ms
    _, events = scroll_then(m, activate(m), [OPEN] * 2 + held)
    assert only(events, (ClickAt, PressAt)) == []
    _, events = run(m, 2000 + 33 * 40, [OPEN] * 3 + [PINCH] * 3)
    assert len(only(events, ClickAt)) == 1


@pytest.mark.parametrize("index", [0, 1])
def test_rest_timer_does_not_run_during_the_scroll(index):
    """Trait vers le bas fini en bas de l'image (log : veille 60 ms après la sortie) : le
    compteur « main baissée » ne tourne pas pendant le défilement et repart de zéro à la
    sortie ; la veille n'arrive qu'après rest_ms entiers hors défilement."""
    frames = LOWERED_SCROLLS[index]
    _, _, exits, idle_at = replay_after_scroll(frames, pointer_from_wrist=True)
    assert exits and abs(exits[0] - LOWERED_SCROLL_EXITS[index]) <= 70
    if idle_at is not None:
        assert idle_at - exits[0] >= PROJECT.engagement.rest_ms


def test_lowered_hand_during_scroll_then_rest_ms_outside_goes_idle():
    """Main en bas pendant tout le défilement, puis toujours en bas après : veille rest_ms
    après la SORTIE, pas avant."""
    engagement = EngagementConfig(hold_ms=300, lost_timeout_ms=1000, rest_ms=500)
    m = GestureStateMachine(engagement, PinchConfig(), None, ABSOLUTE,
                            scroll=ScrollConfig(exit_grace_ms=0))
    t = activate(m)
    t = enter_scroll(m, t)
    low = (0.5, 0.95)
    for _ in range(30):  # 1 s de défilement main baissée
        m.update(t, TWO, low)
        t += 33
    assert m.state == State.SCROLLING
    m.update(t, OPEN, low)
    exit_ms = t
    assert m.state == State.ACTIVE
    while m.state == State.ACTIVE:
        t += 33
        m.update(t, OPEN, low)
    assert m.state == State.IDLE
    assert t - exit_ms >= 500


# --- Défilement horizontal par flèches (défaut) ------------------------------------------------


def test_horizontal_stroke_sends_arrows_and_vertical_stays_on_the_wheel():
    """Défaut : trait horizontal vers la gauche -> flèches droite ; trait vertical -> crans
    de molette, aucune flèche."""
    m = scroll_machine(exit_grace_ms=0)
    t = enter_scroll(m, activate(m))
    events = []
    for i in range(1, 26):  # 0,25 d'image vers la gauche = 1,25 taille de main
        events += m.update(t, TWO, (0.5 - 0.01 * i, 0.5))
        t += 33
    keys = only(events, KeyPress)
    assert keys and all(k.key == "right" for k in keys)
    assert only(events, Scroll) == []
    assert m.scroll_key in ("", "right", "right+right")

    m2 = scroll_machine(exit_grace_ms=0)
    t = enter_scroll(m2, activate(m2))
    events = []
    for i in range(1, 26):
        events += m2.update(t, TWO, (0.5, 0.5 - 0.01 * i))
        t += 33
    assert only(events, KeyPress) == []
    assert only(events, Scroll) != []


def test_no_arrow_during_the_block_after_the_scroll():
    """Après la sortie (main ouverte), la main qui part sur le côté ne fait ni flèche ni
    pincement pendant post_exit_block_ms."""
    m = scroll_machine(exit_grace_ms=0, post_exit_block_ms=400)
    t = enter_scroll(m, activate(m))
    m.update(t, OPEN, P)
    assert m.state == State.ACTIVE
    events = []
    for i in range(1, 12):
        events += m.update(t + 33 * i, OPEN, (0.5 - 0.02 * i, 0.5))
    assert only(events, (KeyPress, Scroll, ClickAt, PressAt)) == []
