"""Tests de l'analyse du protocole v6 (scroll_analysis.py), sur des prises synthétiques."""

from dataclasses import replace

from airdesk.config import load_config
from airdesk.gesture_analysis import Sample, add_closing_speeds
from airdesk.interpretation.state_machine import Scroll
from airdesk.scroll_analysis import (
    CUE_REACTION_MS,
    DOWN,
    LEFT,
    UP,
    ScrollSample,
    TakeReplay,
    base_label,
    expected_notch_sign,
    follows_hand,
    key_follows_hand,
    posture_separations,
    replay_take,
    score_notch,
    scroll_cue,
)

CFG = load_config(local_path=None)
TOUCHPAD = CFG.scroll  # défilement façon pavé tactile (le seul mode)
TWO_EXT = (1.1, 1.1, 0.3, 0.3)
OPEN_EXT = (1.2, 1.2, 1.2, 1.2)
FIST_EXT = (0.3, 0.3, 0.3, 0.3)
SIZE = 0.2


def take(label, frames):
    """`frames` : liste de (extensions, pouce-index, pouce-majeur, y du point suivi)."""
    samples = []
    for i in range(len(frames)):
        ext, thumb_index, thumb_middle, y = frames[i]
        samples.append(Sample(label, i * 33, thumb_index, ext, ext, hand_size=SIZE,
                              pinch_middle=thumb_middle, pinch_middle_3d=thumb_middle,
                              wrist_speed=0.1))
    add_closing_speeds(samples)
    result = []
    for i in range(len(samples)):
        result.append(ScrollSample(samples[i], (0.6, frames[i][3]), SIZE, 0.3))
    return result


def follow_cue(cue, seconds, ext=TWO_EXT, thumb=0.9, speed=0.1):
    """La main suit le métronome (vertical) avec le temps de réaction d'un utilisateur
    (CUE_REACTION_MS) : y diminue quand on doit monter."""
    frames = []
    y = 0.5
    for i in range(int(seconds * 1000 / 33)):
        c = scroll_cue(cue, max(0, i * 33 - CUE_REACTION_MS))
        posture = ext if c.expect_scroll else OPEN_EXT
        direction = c.direction if c.direction is not None else DOWN
        y += (-speed if direction == UP else speed) * 0.033
        frames.append((posture, thumb, thumb, y))
    return frames


def test_cues():
    assert scroll_cue("haut_bas", 200).direction == UP
    assert scroll_cue("haut_bas", 1200).direction == DOWN
    assert scroll_cue("gauche_droite", 300).direction == LEFT
    assert scroll_cue("lent", 6000).axis == "h"
    assert not scroll_cue("debrayage", 800).expect_scroll
    assert scroll_cue("ouverte_deux", 500).expect_scroll
    assert base_label("defil_lent_main_gauche") == ("defil_lent", "gauche")


def test_expected_notch_sign_in_natural_mode():
    assert expected_notch_sign(UP, natural=True) == ("y", -1.0)
    assert expected_notch_sign(LEFT, natural=True) == ("x", 1.0)


def test_vertical_scroll_take_has_the_right_axis_and_direction():
    r = replay_take("defil_vertical_main_droite", take("defil_vertical_main_droite",
                                                       follow_cue("haut_bas", 4)),
                    CFG.pinch, CFG.fingers, TOUCHPAD)
    assert r.episodes == 1
    assert r.correct_axis > 0 and r.wrong_axis == 0
    assert r.hand_direction_ok > 0 and r.hand_direction_wrong == 0  # le contenu suit la main
    assert r.cue_direction_ok > 5 * r.cue_direction_wrong
    assert r.unexpected == 0
    assert r.first_entry_delay is not None  # délai posture -> premier cran (1re entrée)
    assert r.later_entry_delays == []
    assert r.gestures == []


def test_clutch_return_strokes_do_not_scroll_back():
    """Débrayages : en posture on monte, main ouverte on redescend : aucun cran pendant le
    retour."""
    r = replay_take("debrayages_main_droite", take("debrayages_main_droite",
                                                   follow_cue("debrayage", 5)),
                    CFG.pinch, CFG.fingers, TOUCHPAD)
    assert r.episodes >= 3
    assert r.unexpected == 0
    assert r.hand_direction_wrong == 0
    assert r.first_entry_delay is not None
    assert len(r.later_entry_delays) == r.episodes - 1  # entrées suivantes à part


def test_negatives_do_not_scroll():
    frames_open = follow_cue("haut_bas", 3, ext=OPEN_EXT, speed=0.4)
    frames_fist = follow_cue("haut_bas", 3, ext=FIST_EXT, thumb=0.3)
    for label, frames in (("main_ouverte_rapide", frames_open), ("poing", frames_fist)):
        r = replay_take(label, take(label, frames), CFG.pinch, CFG.fingers, TOUCHPAD)
        assert r.episodes == 0
        assert r.unexpected == 0


def test_three_finger_drag_is_a_drag_not_a_scroll():
    frames = [(TWO_EXT, 0.9, 0.9, 0.5)] * 3  # pouce encore loin (moins de enter_frames)
    for value in (0.6, 0.35, 0.15, 0.08):  # le pouce se ferme
        frames.append((TWO_EXT, value, value, 0.5))
    frames += [(TWO_EXT, 0.08, 0.08, 0.5 - 0.005 * i) for i in range(30)]
    r = replay_take("trois_doigts_glisser_main_droite",
                    take("trois_doigts_glisser_main_droite", frames),
                    CFG.pinch, CFG.fingers, TOUCHPAD)
    assert r.episodes == 0
    assert r.gestures == ["glisser"]


def test_posture_separations_find_the_thumb_against_the_three_finger_drag():
    samples = take("defil_vertical_main_droite", follow_cue("haut_bas", 2))
    samples += take("trois_doigts_glisser_main_droite", [(TWO_EXT, 0.1, 0.1, 0.5)] * 30)
    by_key = {}
    for sep in posture_separations(samples):
        by_key[(sep.descriptor, sep.negative)] = sep
    thumb = by_key[("pouce-index", "trois_doigts_glisser")]
    assert thumb.proposal.margin > 0
    assert 0.1 < thumb.threshold() < 0.9
    others = by_key[("max(ext annulaire, ext auriculaire)", "trois_doigts_glisser")]
    assert others.proposal.margin < 0.05  # même posture des autres doigts : ne sépare pas


def test_follows_hand_compares_the_notch_to_the_real_hand_movement():
    """Sens naturel : main qui monte (y diminue) -> dy < 0 ; main vers la droite -> dx < 0."""
    assert follows_hand(Scroll(0.0, -0.5), (0.0, -0.01), natural=True) is True
    assert follows_hand(Scroll(0.0, 0.5), (0.0, -0.01), natural=True) is False
    assert follows_hand(Scroll(-0.5, 0.0), (0.01, 0.0), natural=True) is True
    assert follows_hand(Scroll(0.0, -0.5), (0.01, 0.0), natural=True) is None  # pas bougé
    assert follows_hand(Scroll(0.0, 0.5), (0.0, -0.01), natural=False) is True


def test_cue_comparison_is_shifted_by_the_reaction_time():
    """À 1 100 ms, le métronome dit DESCENDS depuis 100 ms ; avec 300 ms de réaction, la main
    doit encore monter : un cran « main qui monte » (dy < 0) est compté dans le bon sens."""
    r = TakeReplay("defil_vertical", 0, 0.0, 0.0, [], 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, None, [])
    assert CUE_REACTION_MS == 300
    score_notch(r, Scroll(0.0, -1.0), "haut_bas", 1100, natural=True, hand_move=(0.0, -0.01))
    assert r.cue_direction_ok == 1.0 and r.cue_direction_wrong == 0.0
    assert r.hand_direction_ok == 1.0
    assert r.correct_axis == 1


def test_replay_with_the_one_euro_filter_like_the_live_app():
    filter_cfg = CFG.filter.for_mode(CFG.pointer.mode)
    r = replay_take("defil_vertical_main_droite", take("defil_vertical_main_droite",
                                                       follow_cue("haut_bas", 4)),
                    CFG.pinch, CFG.fingers, TOUCHPAD, filter_cfg)
    assert r.episodes == 1
    assert r.hand_direction_wrong == 0
    assert r.correct_axis > 0 and r.wrong_axis == 0


def test_horizontal_take_counts_arrows_with_the_default_outputs():
    """Défaut : horizontal aux flèches, une par trait. Main vers la gauche pendant 1,5 s :
    une seule flèche droite, aucun cran de molette horizontal ; en mode une flèche par
    arrow_step, plusieurs."""
    samples = take("defil_horizontal_main_droite", [(TWO_EXT, 0.9, 0.9, 0.5)] * 60)
    for i in range(len(samples)):
        x = 0.6 if i < 8 else 0.6 - 0.004 * (i - 8)  # immobile, puis vers la gauche
        samples[i] = ScrollSample(samples[i].sample, (x, 0.5), SIZE, 0.3)
    r = replay_take("defil_horizontal_main_droite", samples, CFG.pinch, CFG.fingers,
                    CFG.scroll)
    assert r.arrows == {"right": 1}  # une flèche par trait (défaut)
    assert r.arrow_direction_wrong == 0
    assert r.notches_x == 0.0
    steps = replay_take("defil_horizontal_main_droite", samples, CFG.pinch, CFG.fingers,
                        replace(CFG.scroll, arrows_per_stroke=False))
    assert steps.arrows.get("right", 0) >= 3  # une flèche par arrow_step
    assert "left" not in steps.arrows


def test_key_follows_hand():
    assert key_follows_hand("right", (-0.01, 0.0), natural=True) is True
    assert key_follows_hand("left", (-0.01, 0.0), natural=True) is False
    assert key_follows_hand("down", (0.0, -0.01), natural=True) is True
    assert key_follows_hand("left", (-0.01, 0.0), natural=False) is True
    assert key_follows_hand("right", (0.0, -0.01), natural=True) is None
