"""Tests des rôles des mains : main pilote (côté préféré) et main d'appoint."""

import pytest

from airdesk.config import EngagementConfig, PinchConfig, PointerConfig
from airdesk.interpretation.features import HandFeatures
from airdesk.interpretation.hand_selection import (
    HandCandidate,
    HandSelector,
    Selection,
    TrackerModePolicy,
)
from airdesk.interpretation.state_machine import GestureStateMachine, Release, State
from airdesk.perception.hand_tracker import Hand, user_side

SIZE = 0.15  # taille de main (unités homogènes)


def hand(x, y, side="right", open_palm=False, size=SIZE, in_zone=True):
    return HandCandidate((x, y), size, side, open_palm, in_zone)


# --- En veille : seule la main du côté préféré peut devenir pilote ----------------------------


def test_idle_pilot_is_the_preferred_side():
    selector = HandSelector(preferred="right")
    candidates = [hand(0.3, 0.5, "left", open_palm=True), hand(0.7, 0.5, "right", open_palm=True)]
    assert selector.select(candidates, idle=True) == Selection(pilot=1, support=None)


def test_dominant_hand_visible_is_always_the_one_observed_when_idle():
    """La main gauche s'ouvre, la droite (dominante) est là sans s'ouvrir : c'est quand même
    la droite qui est observée ; la gauche ne peut pas activer."""
    selector = HandSelector(preferred="right")
    candidates = [hand(0.3, 0.5, "left", open_palm=True), hand(0.7, 0.5, "right")]
    assert selector.select(candidates, idle=True).pilot == 1


def test_other_hand_is_observed_when_the_dominant_is_absent():
    selector = HandSelector(preferred="right")
    assert selector.select([hand(0.3, 0.5, "left", open_palm=True)], idle=True).pilot == 0
    assert selector.backup_piloting()


def test_hand_option_left_swaps_the_roles():
    """--hand left : la main gauche est dominante, la droite devient la main de secours."""
    selector = HandSelector(preferred="left")
    candidates = [hand(0.3, 0.5, "left"), hand(0.7, 0.5, "right", open_palm=True)]
    assert selector.select(candidates, idle=True).pilot == 0
    assert not selector.backup_piloting()
    assert selector.select([hand(0.7, 0.5, "right", open_palm=True)], idle=True).pilot == 0
    assert selector.backup_piloting()


def test_idle_prefers_an_open_hand_then_the_largest():
    selector = HandSelector(preferred="right")
    candidates = [hand(0.3, 0.5, "right", size=0.20), hand(0.7, 0.5, "right", open_palm=True)]
    assert selector.select(candidates, idle=True).pilot == 1
    candidates = [hand(0.3, 0.5, "right", size=0.10), hand(0.7, 0.5, "right", size=0.20)]
    assert selector.select(candidates, idle=True).pilot == 1


def test_any_keeps_the_former_behaviour():
    """preferred: any : n'importe quelle main peut piloter (ancien comportement)."""
    selector = HandSelector(preferred="any")
    candidates = [hand(0.3, 0.5, "left", open_palm=True), hand(0.7, 0.5, "right")]
    assert selector.select(candidates, idle=True).pilot == 0


def test_no_hand_gives_no_pilot():
    assert HandSelector().select([], idle=True) == Selection(None, None)
    assert HandSelector().select([], idle=False) == Selection(None, None)


def test_unknown_preference_is_rejected_in_french():
    with pytest.raises(ValueError, match="hand.preferred inconnu"):
        HandSelector(preferred="both")


# --- Une fois actif : verrou par continuité, main d'appoint -----------------------------------


def test_pilot_is_followed_when_two_hands_cross():
    """Main droite (pilote) de gauche à droite, main gauche en sens inverse, 20 % plus bas.
    L'ordre de la liste s'inverse à chaque image ; la main gauche est l'appoint."""
    selector = HandSelector(preferred="right", max_jump=1.5)
    pilot_x = 0.20
    other_x = 0.80
    first = [hand(pilot_x, 0.40, "right", open_palm=True), hand(other_x, 0.60, "left")]
    assert selector.select(first, idle=True).pilot == 0
    for frame in range(1, 31):
        pilot_x += 0.02  # 0,13 taille de main par image
        other_x -= 0.02
        pilot = hand(pilot_x, 0.40, "right")
        other = hand(other_x, 0.60, "left", open_palm=True)
        candidates = [pilot, other] if frame % 2 == 0 else [other, pilot]
        roles = selector.select(candidates, idle=False)
        assert candidates[roles.pilot] is pilot, f"image {frame} : mauvaise main pilote"
        assert candidates[roles.support] is other, f"image {frame} : mauvaise main d'appoint"


def test_support_exists_only_while_the_pilot_is_active():
    selector = HandSelector(preferred="right")
    candidates = [hand(0.7, 0.5, "right", open_palm=True), hand(0.3, 0.5, "left")]
    assert selector.select(candidates, idle=True).support is None  # en veille : pas d'appoint
    assert selector.select(candidates, idle=False).support == 1  # actif : appoint
    assert selector.select([hand(0.3, 0.5, "left")], idle=False) == Selection(None, None)


def test_pilot_too_far_is_lost_and_never_replaced():
    selector = HandSelector(preferred="right", max_jump=1.5)
    selector.select([hand(0.30, 0.50, "right", open_palm=True)], idle=True)
    selector.select([hand(0.31, 0.50, "right")], idle=False)
    assert selector.select([hand(0.80, 0.50, "right")], idle=False).pilot is None  # saut
    # La main gauche, même tout près de la dernière position, ne remplace pas une pilote
    # active : il faudra d'abord le retour en veille, puis son propre geste d'activation.
    assert selector.select([hand(0.32, 0.50, "left", open_palm=True)], idle=False).pilot is None
    # La main pilote revient près de sa dernière position : elle est retrouvée.
    assert selector.select([hand(0.33, 0.50, "right")], idle=False).pilot == 0


# --- Le scénario constaté en usage réel (log 2026-11-24_17-33-21) -----------------------------

ENGAGEMENT = EngagementConfig(hold_ms=300, lost_timeout_ms=1000)
POINTER = PointerConfig(mode="absolute")  # zone par défaut 15-85 % x 20-80 %


def features_for(open_palm: bool) -> HandFeatures:
    """Descripteurs simplifiés : main ouverte (4 doigts tendus) ou demi-fermée, sans pincement."""
    extension = 1.5 if open_palm else 0.6
    extensions = (extension, extension, extension, extension)
    return HandFeatures(
        hand_size=0.2, pinch_ratio=0.8, extended_fingers=4 if open_palm else 2,
        open_palm=open_palm, finger_extensions=extensions, index_extension=extension,
        folded_fingers=0, finger_extensions_3d=extensions, index_extension_3d=extension,
        folded_fingers_3d=0, pinch_seg=0.8, pinch_seg_68=0.8, palm_width=0.8, palm_facing=1.0,
        pinch_ratio_3d=0.8,
    )


def run_frame(selector, machine, t, candidates):
    """Une image, comme dans app.py : rôles des mains, reprise éventuelle, puis la main pilote
    seule à la machine."""
    roles = selector.select(candidates, idle=machine.state == State.IDLE, t_ms=t)
    events = []
    if roles.takeover:
        events += machine.take_over(t)
    if roles.pilot is None:
        return events + machine.update(t, None, None)
    c = candidates[roles.pilot]
    return events + machine.update(t, features_for(c.open_palm), (c.wrist[0], c.wrist[1]))


def activate_right(selector, machine, left):
    t = 0
    while t <= 400:
        run_frame(selector, machine, t, [hand(0.60, 0.50, "right", open_palm=True), left])
        t += 33
    assert machine.state == State.ACTIVE
    assert selector.pilot_side == "right"
    return t


def test_other_hand_without_the_activation_gesture_never_takes_control():
    """La main pilote sort du champ ; la gauche reste visible, NON ouverte : retour en veille
    et aucun mouvement venu d'elle."""
    selector = HandSelector(preferred="right", max_jump=1.5, takeover_hold_ms=300)
    machine = GestureStateMachine(ENGAGEMENT, PinchConfig(), pointer=POINTER)
    left = hand(0.30, 0.50, "left", open_palm=False)
    t = activate_right(selector, machine, left)
    events = []
    while t <= 4000:
        events += run_frame(selector, machine, t, [left])
        t += 33
    assert machine.state == State.IDLE
    assert events == []


def test_other_hand_pilots_after_its_own_activation_when_the_dominant_is_absent():
    selector = HandSelector(preferred="right", max_jump=1.5, takeover_hold_ms=300)
    machine = GestureStateMachine(ENGAGEMENT, PinchConfig(), pointer=POINTER)
    left = hand(0.30, 0.50, "left", open_palm=True)
    t = activate_right(selector, machine, left)
    while t <= 1200:  # la droite sort ; tant que la machine est active, la gauche n'agit pas
        assert run_frame(selector, machine, t, [left]) == []
        t += 33
    while t <= 2000:  # veille, puis la gauche ouverte fait le geste d'activation (300 ms)
        run_frame(selector, machine, t, [left])
        t += 33
    assert machine.state == State.ACTIVE
    assert selector.pilot_side == "left"


def test_dominant_takes_over_only_after_its_activation_gesture():
    """La gauche pilote ; la droite revient. Posée au repos (pas ouverte), elle ne coupe pas
    la gauche ; ouverte dans la zone pendant 300 ms, elle reprend la main."""
    selector = HandSelector(preferred="right", max_jump=1.5, takeover_hold_ms=300)
    machine = GestureStateMachine(ENGAGEMENT, PinchConfig(), pointer=POINTER)
    left = hand(0.30, 0.50, "left", open_palm=True)
    t = 0
    while t <= 400:  # droite absente : la gauche s'active
        run_frame(selector, machine, t, [left])
        t += 33
    assert machine.state == State.ACTIVE and selector.pilot_side == "left"
    resting_right = hand(0.70, 0.90, "right", open_palm=False, in_zone=False)
    for _ in range(30):  # 1 s : la droite au repos ne change rien
        run_frame(selector, machine, t, [left, resting_right])
        t += 33
    assert selector.pilot_side == "left"
    calling_right = hand(0.70, 0.50, "right", open_palm=True)
    takeover_at = None
    while t <= 3000 and takeover_at is None:
        roles = selector.select([left, calling_right], idle=False, t_ms=t)
        if roles.takeover:
            takeover_at = t
        t += 33
    assert takeover_at is not None
    assert selector.pilot_side == "right"
    assert not selector.backup_piloting()


def test_takeover_releases_a_drag_of_the_other_hand():
    machine = GestureStateMachine(ENGAGEMENT, PinchConfig(), pointer=POINTER)
    machine.state = State.DRAGGING
    assert machine.take_over(0) == [Release()]
    assert machine.state == State.ACTIVE


# --- Latéralité : étiquette MediaPipe corrigée -------------------------------------------------


def test_mediapipe_label_is_inverted_for_the_user():
    """Mesuré sur 2 sessions main droite : MediaPipe répond « Left » (voir journal)."""
    assert user_side("Left") == "right"
    assert user_side("Right") == "left"
    assert user_side("?") == "unknown"
    assert Hand([(0.0, 0.0, 0.0)] * 21, "Left", 0.9).side == "right"


# --- Nombre de mains demandées à MediaPipe ----------------------------------------------------


def test_idle_with_an_empty_field_searches_one_hand():
    """Log 18-43-22 : 435 images en mode 2 mains, en veille, sans aucune main visible."""
    policy = TrackerModePolicy("right")
    for t in range(0, 1000, 33):
        assert policy.hands_to_search(t, idle=True, pilot_found=False,
                                      other_hand_seen=False) == 1


def test_idle_with_the_other_hand_searches_two_hands_for_a_while():
    policy = TrackerModePolicy("right", two_hands_hold_ms=1000)
    assert policy.hands_to_search(0, True, pilot_found=False, other_hand_seen=True) == 2
    assert policy.hands_to_search(500, True, pilot_found=True, other_hand_seen=False) == 2
    assert policy.hands_to_search(1000, True, pilot_found=True, other_hand_seen=False) == 1


def test_track_support_always_searches_two_hands():
    policy = TrackerModePolicy("right", track_support=True)
    assert policy.hands_to_search(0, True, False, False) == 2
    assert policy.hands_to_search(33, False, True, False) == 2


def test_any_hand_can_pilot_so_one_hand_is_enough_when_idle():
    policy = TrackerModePolicy("any")
    assert policy.hands_to_search(0, True, pilot_found=False, other_hand_seen=True) == 1


def test_backup_pilot_searches_two_hands_to_see_the_dominant_return():
    """L'autre main pilote : 2 mains à chaque image (~10 ms de plus), sinon le modèle 1 main
    resterait accroché à elle et ne verrait jamais revenir la main dominante."""
    policy = TrackerModePolicy("right")
    assert policy.hands_to_search(0, False, pilot_found=True, other_hand_seen=False,
                                  backup_pilot=True) == 2
    assert policy.hands_to_search(33, True, pilot_found=True, other_hand_seen=False,
                                  backup_pilot=True) == 2


def test_active_searches_two_hands_after_three_lost_frames_then_keeps_them_a_while():
    """3 images sans main pilote : 2 mains. Retour en 1 main seulement après
    two_hands_hold_ms (une bascule au plus par two_hands_hold_ms)."""
    policy = TrackerModePolicy("right", two_hands_hold_ms=1000, search_after_lost_frames=3)
    assert policy.hands_to_search(0, False, pilot_found=True, other_hand_seen=False) == 1
    assert policy.hands_to_search(33, False, pilot_found=False, other_hand_seen=False) == 1
    assert policy.hands_to_search(66, False, pilot_found=False, other_hand_seen=False) == 1
    assert policy.hands_to_search(99, False, pilot_found=False, other_hand_seen=False) == 2
    assert policy.hands_to_search(132, False, pilot_found=True, other_hand_seen=False) == 2
    assert policy.hands_to_search(1050, False, pilot_found=True, other_hand_seen=False) == 2
    assert policy.hands_to_search(1100, False, pilot_found=True, other_hand_seen=False) == 1


def test_two_hands_in_the_field_keep_the_two_hand_mode():
    """Dernière image en mode 2 mains avec deux mains : on y reste ; retour en 1 main après
    two_hands_hold_ms SANS deuxième main."""
    policy = TrackerModePolicy("right", two_hands_hold_ms=1000)
    assert policy.hands_to_search(0, False, pilot_found=False, other_hand_seen=True) == 2
    for t in range(33, 3000, 33):  # les deux mains restent visibles 3 s
        assert policy.hands_to_search(t, False, pilot_found=True, other_hand_seen=True) == 2
    assert policy.hands_to_search(3500, False, pilot_found=True, other_hand_seen=False) == 2
    assert policy.hands_to_search(4000, False, pilot_found=True, other_hand_seen=False) == 1


def test_wrong_hand_in_one_hand_mode_switches_to_two_hands_at_once():
    """En mode 1 main, MediaPipe renvoie la main qui ne pilote pas : 2 mains dès l'image
    suivante, sans attendre search_after_lost_frames."""
    policy = TrackerModePolicy("right", search_after_lost_frames=3)
    assert policy.hands_to_search(0, False, pilot_found=True, other_hand_seen=False) == 1
    assert policy.hands_to_search(33, False, pilot_found=False, other_hand_seen=True) == 2


def test_no_one_two_oscillation_faster_than_the_hold():
    """Main pilote seule, perdue par moments : au plus un retour en 1 main par seconde."""
    policy = TrackerModePolicy("right", two_hands_hold_ms=1000, search_after_lost_frames=3)
    modes = []
    for i in range(120):  # 4 s : 3 images sans main pilote sur 4
        found = i % 4 == 0
        modes.append(policy.hands_to_search(i * 33, False, pilot_found=found,
                                            other_hand_seen=False))
    switches_to_one = 0
    for i in range(1, len(modes)):
        if modes[i - 1] == 2 and modes[i] == 1:
            switches_to_one += 1
    assert switches_to_one <= 4


# --- Rejeu du log 2026-12-22_16-07-43 : reprise par la main droite, deux mains visibles --------


class FakeMediaPipe:
    """Comme MediaPipe : en mode 2 mains, toutes les mains du champ ; en mode 1 main, une
    seule, celle qu'il suivait (la première vue), même si ce n'est pas la main pilote."""

    def __init__(self):
        self.tracked = None

    def detect(self, scene, max_hands):
        if max_hands == 2 or len(scene) <= 1:
            if scene and self.tracked not in [c.side for c in scene]:
                self.tracked = scene[0].side
            return list(scene)
        for c in scene:
            if c.side == self.tracked:
                return [c]
        self.tracked = scene[0].side
        return [scene[0]]


def test_dominant_takeover_with_both_hands_visible_has_no_hole():
    """La gauche pilote (droite absente), la droite entre ouverte et reprend la main, puis
    les deux restent visibles 10 s : la droite doit piloter à CHAQUE image."""
    selector = HandSelector(preferred="right", max_jump=1.5, takeover_hold_ms=300)
    machine = GestureStateMachine(ENGAGEMENT, PinchConfig(), pointer=POINTER)
    policy = TrackerModePolicy("right", two_hands_hold_ms=1000, search_after_lost_frames=3)
    mediapipe = FakeMediaPipe()
    left = hand(0.30, 0.50, "left", open_palm=True)
    right_open = hand(0.65, 0.50, "right", open_palm=True)
    right_still = hand(0.65, 0.50, "right", open_palm=False)
    pilot_found = False
    other_seen = False
    takeover_at = None
    holes = []
    for i in range(400):
        t = i * 33
        if t < 1500:
            scene = [left]  # la gauche seule : elle s'active
        elif t < 2500:
            scene = [left, right_open]  # la droite entre, ouverte : reprise
        else:
            scene = [left, right_still]  # les deux restent dans le champ
        mode = policy.hands_to_search(t, machine.state == State.IDLE, pilot_found,
                                      other_seen, selector.backup_piloting())
        candidates = mediapipe.detect(scene, mode)
        roles = selector.select(candidates, idle=machine.state == State.IDLE, t_ms=t)
        if roles.takeover:
            machine.take_over(t)
            takeover_at = t
        pilot_found = roles.pilot is not None
        other_seen = len(candidates) > (1 if pilot_found else 0)
        if roles.pilot is None:
            machine.update(t, None, None)
        else:
            c = candidates[roles.pilot]
            machine.update(t, features_for(c.open_palm), c.wrist)
        if takeover_at is not None and t > takeover_at:
            if roles.pilot is None or candidates[roles.pilot].side != "right":
                holes.append(t)
    assert takeover_at is not None
    assert holes == []
    assert machine.state == State.ACTIVE
