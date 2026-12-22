"""Tests de l'analyse du protocole v5 (trois pincements), sur des séquences synthétiques."""

from airdesk.config import FingersConfig, PinchConfig
from airdesk.gesture_analysis import Sample, add_closing_speeds
from airdesk.vocabulary_analysis import (
    EXPECT_INDEX,
    EXPECT_MIDDLE,
    EXPECT_NONE,
    EXPECT_THREE,
    apply_variant,
    confusion_matrix,
    contact_groups,
    guard_rates,
    parse_label,
    propose_contact_thresholds,
    replay_sequence,
    variants,
)

OPEN_EXT = (1.2, 1.2, 1.2, 1.2)
PINCH = PinchConfig(rule="D", min_middle_closing_speed=0.4)
FINGERS = FingersConfig(folded_below=0.65)


def take(label, values, extensions=OPEN_EXT, step=33):
    """Une prise : `values` = liste de (pinch_ratio, pinch_middle)."""
    samples = []
    for i in range(len(values)):
        index, middle = values[i]
        samples.append(Sample(label, i * step, index, extensions, extensions, hand_size=0.2,
                              pinch_middle=middle, pinch_middle_3d=middle, wrist_speed=0.1))
    return samples


def taps(closed, count=3):
    """`count` tapes : 8 images main ouverte (0,8 ; 0,9), puis 4 images `closed`
    (pinch_ratio, pinch_middle)."""
    values = []
    for _ in range(count):
        values += [(0.8, 0.9)] * 8
        values += [closed] * 4
    values += [(0.8, 0.9)] * 4
    return values


INDEX_TAPS = taps((0.08, 0.9))  # pouce-index, majeur loin
MIDDLE_TAPS = taps((0.8, 0.05))  # pouce-majeur, index loin
THREE_TAPS = taps((0.08, 0.05))  # les deux


def fixed(samples):
    add_closing_speeds(samples)
    return samples


def test_parse_label():
    info = parse_label("index_repetes_gauche_main_gauche")
    assert (info.base, info.hand, info.position, info.expected) == \
        ("index_repetes_gauche", "gauche", "gauche", EXPECT_INDEX)
    assert parse_label("trois_doigts_maintenu_main_droite").expected == EXPECT_THREE
    assert parse_label("pincements_repetes").hand == "droite"  # v4 : main droite
    mirror = parse_label("majeur_repetes_droite_main_gauche")
    assert (mirror.hand, mirror.position, mirror.expected) == ("gauche", "droite", EXPECT_MIDDLE)
    assert mirror.profile  # main gauche qui vise la droite : de profil
    assert parse_label("index_repetes_gauche_main_droite").profile
    assert not parse_label("index_repetes_gauche_main_gauche").profile
    assert not parse_label("index_repetes_main_gauche").profile
    assert parse_label("poing").expected == EXPECT_NONE
    assert parse_label("inconnu").expected is None


def test_replay_recognizes_the_three_gestures():
    index = replay_sequence(fixed(take("index_repetes", INDEX_TAPS)), PINCH, FINGERS)
    assert index == ["clic"] * 3
    assert replay_sequence(fixed(take("majeur_repetes", MIDDLE_TAPS)), PINCH, FINGERS) == \
        ["clic droit"] * 3
    assert replay_sequence(fixed(take("trois_doigts_repetes", THREE_TAPS)), PINCH,
                           FINGERS) == ["glisser"] * 3


def test_confusion_matrix_counts_by_hand_and_position():
    samples = fixed(take("index_repetes_main_droite", INDEX_TAPS)
                    + take("trois_doigts_repetes_gauche_main_gauche", THREE_TAPS)
                    + take("poing_main_droite", [(0.1, 0.3)] * 20, extensions=(0.4,) * 4))
    rows = confusion_matrix(samples, PINCH, FINGERS)
    keys = []
    for row in rows:
        keys.append((row.expected, row.hand, row.position))
    assert keys == [(EXPECT_INDEX, "droite", "centre"), (EXPECT_THREE, "gauche", "gauche"),
                    (EXPECT_NONE, "droite", "centre")]
    assert rows[0].counts["clic"] == 3
    assert rows[1].counts["glisser"] == 3
    assert sum(rows[2].counts.values()) == 0  # poing refusé
    assert rows[2].attempts == 0


def test_contact_thresholds_separate_index_from_three_fingers():
    samples = fixed(take("index_repetes", INDEX_TAPS) + take("majeur_repetes", MIDDLE_TAPS)
                    + take("trois_doigts_repetes", THREE_TAPS))
    groups = contact_groups(samples, 0.25, "ratio", 3)
    assert (len(groups.index), len(groups.middle), len(groups.three)) == (3, 3, 3)
    proposals = propose_contact_thresholds(groups, "ratio")
    assert proposals.middle_boundary.margin > 0  # majeur loin (0,9) / proche (0,05)
    assert 0.05 < proposals.middle_boundary.threshold < 0.9
    assert proposals.index_boundary.margin > 0


def test_guard_rates_for_three_fingers_and_fist():
    folded_ring = (0.9, 0.9, 0.4, 0.4)
    samples = fixed(take("trois_doigts_maintenu", [(0.08, 0.05)] * 10, extensions=folded_ring)
                    + take("poing", [(0.10, 0.30)] * 10, extensions=(0.4,) * 4))
    rates = guard_rates(samples, 0.25, 0.65, 0.55)
    assert rates.n_three == 10 and rates.n_fist == 10
    assert rates.three_free == 0.0  # annulaire et auriculaire repliés : refusé
    assert rates.three_pinching == 1.0  # index et majeur tendus : accepté
    assert rates.fist_free == 0.0 and rates.fist_pinching == 0.0


def test_eight_variants():
    names = []
    for variant in variants(0.4):
        names.append(variant.name)
        assert apply_variant(PINCH, variant).middle_measure == variant.middle_measure
    assert len(set(names)) == 8
