"""Analyse du protocole v5 (vocabulaire à trois pincements) : logique pure, testée.

Questions posées sur un enregistrement de scripts/record_gestures.py --protocol 5 :

1. Les trois pincements (pouce-index, pouce-majeur, pouce + index + majeur) sont-ils
   reconnus, avec la main droite et la main gauche, au centre et en visant la gauche ?
   -> matrice de confusion, par REJEU de la vraie machine à états (state_machine.py) sur
   les descripteurs enregistrés : mêmes règles, mêmes seuils qu'en direct.
2. Quels seuils séparent les gestes ? Au CONTACT de chaque pincement :
   - majeur : distance pouce-majeur (2D ou 3D) des pincements index (loin) contre trois
     doigts (proche) -> middle_enter / middle_far ;
   - index : distance pouce-index des pincements majeur (loin) contre trois doigts (proche)
     -> index_far ;
   - vitesse de fermeture du majeur (2D ou 3D) : un vrai pincement du majeur le RAPPROCHE du
     pouce ; main de profil, il est déjà à côté sans bouger -> min_middle_closing_speed.
   Méthode comme pour les règles précédentes : marge entre P5 et P95 des deux groupes, et
   seuil de Youden (Youden, 1950 ; voir gesture_analysis.youden).
3. Anti-poing des trois doigts : la règle « un doigt libre ouvert » (annulaire ou
   auriculaire) refuse-t-elle de vrais glisser ? Comparaison avec « index et majeur non
   repliés vers la paume » (three_finger_guard: pinching).

Les sessions v4 (index seul, main droite) se rejouent aussi : colonne index et poing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from airdesk.config import EngagementConfig, FingersConfig, PinchConfig, PointerConfig
from airdesk.gesture_analysis import Proposal, Sample, propose_threshold
from airdesk.interpretation.features import HandFeatures, count_folded
from airdesk.interpretation.pinch_rules import FREE_FINGERS, GESTURE_THREE, free_finger_open
from airdesk.interpretation.state_machine import (
    LABEL_CLICK,
    LABEL_DOUBLE,
    LABEL_DRAG,
    LABEL_RIGHT,
    GestureStateMachine,
)

# Geste attendu pour chaque séquence (protocole v5, et v4 pour comparaison).
EXPECT_INDEX = "index"
EXPECT_MIDDLE = "majeur"
EXPECT_THREE = "trois doigts"
EXPECT_NONE = "rien"
EXPECTED = {
    # v5
    "index_repetes": EXPECT_INDEX,
    "index_repetes_gauche": EXPECT_INDEX,
    "majeur_repetes": EXPECT_MIDDLE,
    "majeur_repetes_gauche": EXPECT_MIDDLE,
    "trois_doigts_repetes": EXPECT_THREE,
    "trois_doigts_repetes_gauche": EXPECT_THREE,
    "trois_doigts_maintenu": EXPECT_THREE,
    "poing": EXPECT_NONE,
    "main_repos_profil_gauche": EXPECT_NONE,
    # v5, main gauche visant la DROITE (miroir)
    "index_repetes_droite": EXPECT_INDEX,
    "majeur_repetes_droite": EXPECT_MIDDLE,
    "trois_doigts_repetes_droite": EXPECT_THREE,
    "main_repos_profil_droite": EXPECT_NONE,
    # v4 (main droite, index seul)
    "pincements_repetes": EXPECT_INDEX,
    "pincements_repetes_gauche": EXPECT_INDEX,
    "pincement_maintenu": EXPECT_INDEX,
    "poing_ouvre_ferme": EXPECT_NONE,
    "main_repos_profil": EXPECT_NONE,
    "va_et_vient_gauche": EXPECT_NONE,
    "main_relachee": EXPECT_NONE,
    "parasites": EXPECT_NONE,
}
EXPECT_ORDER = [EXPECT_INDEX, EXPECT_MIDDLE, EXPECT_THREE, EXPECT_NONE]
GESTURE_COLUMNS = [LABEL_CLICK, LABEL_RIGHT, LABEL_DRAG, LABEL_DOUBLE]
HAND_SUFFIXES = {"_main_droite": "droite", "_main_gauche": "gauche"}
# Pas de contact pour les distances « au contact » : on regarde le contact et les
# images de la décision (decide_frames), comme la machine.
LOOSE_MIDDLE = 0.25  # majeur « proche » pour repérer un contact du majeur (analyse seulement)


@dataclass(frozen=True)
class LabelInfo:
    base: str  # étiquette sans le suffixe de main (ex. "index_repetes_gauche")
    hand: str  # "droite" / "gauche"
    position: str  # "centre", "gauche" ou "droite" (côté de l'écran visé, main tournée)
    expected: str | None  # geste attendu, None si l'étiquette n'est pas connue

    @property
    def profile(self) -> bool:
        """Main de profil : la main droite qui vise la gauche, la main gauche qui vise la
        droite (l'avant-bras pivote vers l'intérieur)."""
        if self.hand == "droite":
            return self.position == "gauche"
        return self.position == "droite"


def parse_label(label: str) -> LabelInfo:
    """« index_repetes_gauche_main_gauche » -> base, main gauche, position gauche, index.
    Sans suffixe de main (protocole v4) : main droite."""
    base = label
    hand = "droite"
    for suffix, name in HAND_SUFFIXES.items():
        if label.endswith(suffix):
            base = label[: -len(suffix)]
            hand = name
    position = "centre"
    if "gauche" in base:
        position = "gauche"
    elif "droite" in base:
        position = "droite"
    return LabelInfo(base, hand, position, EXPECTED.get(base))


# --- 1. Rejeu de la machine à états ------------------------------------------------------------


def features_from_sample(s: Sample) -> HandFeatures:
    """Descripteurs pour la machine à partir d'une image enregistrée. Les valeurs absentes
    des anciens protocoles prennent une valeur neutre (paume de face, majeur loin)."""
    ext = s.extensions
    ext3d = s.extensions_3d if s.extensions_3d is not None else ext
    pinch_middle = s.pinch_middle if s.pinch_middle is not None else 1.0
    pinch_middle_3d = s.pinch_middle_3d if s.pinch_middle_3d is not None else pinch_middle
    return HandFeatures(
        hand_size=s.hand_size if s.hand_size else 0.2,
        pinch_ratio=s.pinch_ratio,
        extended_fingers=4 - count_folded(ext, 0.8),
        open_palm=False,  # l'activation est simulée à part (voir replay_sequence)
        finger_extensions=ext,
        index_extension=ext[0],
        folded_fingers=count_folded(ext, 0.8),
        finger_extensions_3d=ext3d,
        index_extension_3d=ext3d[0],
        folded_fingers_3d=count_folded(ext3d, 0.8),
        pinch_seg=s.pinch_seg if s.pinch_seg is not None else s.pinch_ratio,
        pinch_seg_68=s.pinch_seg_68 if s.pinch_seg_68 is not None else s.pinch_ratio,
        palm_width=s.palm_width if s.palm_width is not None else 0.8,
        palm_facing=s.palm_facing if s.palm_facing is not None else 1.0,
        pinch_ratio_3d=s.pinch_ratio_3d if s.pinch_ratio_3d is not None else s.pinch_ratio,
        pinch_middle=pinch_middle,
        pinch_middle_3d=pinch_middle_3d,
    )


OPEN_HAND = HandFeatures(
    hand_size=0.2, pinch_ratio=1.0, extended_fingers=4, open_palm=True,
    finger_extensions=(1.5, 1.5, 1.5, 1.5), index_extension=1.5, folded_fingers=0,
    finger_extensions_3d=(1.5, 1.5, 1.5, 1.5), index_extension_3d=1.5, folded_fingers_3d=0,
    pinch_seg=1.0, pinch_seg_68=1.0, palm_width=0.8, palm_facing=1.0, pinch_ratio_3d=1.0,
)
REPLAY_POINTER = (0.5, 0.5)  # point de pointage fixe, dans la zone (on ne rejoue pas le curseur)


def replay_sequence(sequence: list[Sample], pinch: PinchConfig, fingers: FingersConfig
                    ) -> list[str]:
    """Gestes que la machine à états émet sur une prise enregistrée (dans l'ordre).

    La machine est d'abord activée par une main ouverte simulée (le protocole n'enregistre
    pas le geste d'activation), puis elle reçoit chaque image. Pointage relatif et point
    fixe : seul le geste compte ici. Pas de retour en veille (main perdue un instant).
    """
    engagement = EngagementConfig(hold_ms=100, lost_timeout_ms=10**9, rest_ms=0,
                                  activate_in_zone=False)
    machine = GestureStateMachine(engagement, pinch, fingers, PointerConfig(mode="relative"))
    start = sequence[0].t_in_sequence_ms if sequence else 0
    t = start - 400
    while t < start:
        machine.update(t, OPEN_HAND, REPLAY_POINTER)
        t += 33
    gestures = []
    for s in sequence:
        if not s.hand_present:
            machine.update(s.t_in_sequence_ms, None, None)
            continue
        machine.update(s.t_in_sequence_ms, features_from_sample(s), REPLAY_POINTER,
                       s.wrist_speed)
        if machine.gesture_event:
            gestures.append(machine.gesture_event)
    return gestures


def split_takes(samples: list[Sample]) -> list[tuple[str, list[Sample]]]:
    """Les prises successives (étiquette, images), dans l'ordre du fichier. Une nouvelle
    prise commence quand l'étiquette change ou quand le temps repart en arrière."""
    takes: list[tuple[str, list[Sample]]] = []
    previous_label = None
    previous_t = None
    for s in samples:
        if s.label != previous_label or (previous_t is not None
                                         and s.t_in_sequence_ms < previous_t):
            takes.append((s.label, []))
        takes[-1][1].append(s)
        previous_label = s.label
        previous_t = s.t_in_sequence_ms
    return takes


@dataclass
class ConfusionRow:
    """Une ligne de la matrice : geste attendu, main, position, et ce qui a été émis."""

    expected: str
    hand: str
    position: str
    takes: int  # nombre de prises
    attempts: int  # gestes attendus (≈ un par seconde au métronome, 1 pour « maintenu »)
    counts: dict[str, int]  # geste émis -> nombre


def expected_attempts(info: LabelInfo, take: list[Sample]) -> int:
    """Combien de gestes l'utilisateur a voulu faire : 0 pour un négatif, 1 pour un geste
    maintenu, sinon un par seconde (métronome) sur la durée de la prise."""
    if info.expected == EXPECT_NONE:
        return 0
    if "maintenu" in info.base:
        return 1
    if not take:
        return 0
    return max(1, round((take[-1].t_in_sequence_ms - take[0].t_in_sequence_ms) / 1000))


def confusion_matrix(samples: list[Sample], pinch: PinchConfig, fingers: FingersConfig
                     ) -> list[ConfusionRow]:
    """Matrice de confusion par (geste attendu, main, position), par rejeu de la machine."""
    rows: dict[tuple[str, str, str], ConfusionRow] = {}
    for label, take in split_takes(samples):
        info = parse_label(label)
        if info.expected is None:
            continue
        key = (info.expected, info.hand, info.position)
        if key not in rows:
            counts = {}
            for column in GESTURE_COLUMNS:
                counts[column] = 0
            rows[key] = ConfusionRow(info.expected, info.hand, info.position, 0, 0, counts)
        row = rows[key]
        row.takes += 1
        row.attempts += expected_attempts(info, take)
        for gesture in replay_sequence(take, pinch, fingers):
            row.counts[gesture] = row.counts.get(gesture, 0) + 1
    ordered = []
    for expected in EXPECT_ORDER:
        for hand in ("droite", "gauche"):
            for position in ("centre", "gauche", "droite"):
                if (expected, hand, position) in rows:
                    ordered.append(rows[(expected, hand, position)])
    return ordered


@dataclass(frozen=True)
class Variant:
    """Une configuration candidate comparée par rejeu (ajustements du 2026-12-22)."""

    name: str
    middle_measure: str  # "ratio" (2D) ou "ratio3d"
    min_middle_closing_speed: float  # 0 = seuils statiques seuls
    three_finger_guard: str  # "free" ou "pinching"


def variants(closing: float) -> list[Variant]:
    """Les 8 combinaisons : mesure 2D / 3D, avec / sans fermeture du majeur, garde free /
    pinching. `closing` : seuil de fermeture testé (celui de la configuration)."""
    result = []
    for measure, measure_name in (("ratio", "2D"), ("ratio3d", "3D")):
        for speed in (0.0, closing):
            for guard in ("free", "pinching"):
                speed_name = "statique" if speed == 0 else f"+fermeture {speed:g}"
                result.append(Variant(f"{measure_name} {speed_name} garde {guard}", measure,
                                      speed, guard))
    return result


def apply_variant(pinch: PinchConfig, variant: Variant) -> PinchConfig:
    return replace(pinch, middle_measure=variant.middle_measure,
                   min_middle_closing_speed=variant.min_middle_closing_speed,
                   three_finger_guard=variant.three_finger_guard)


# --- 2. Seuils au contact ----------------------------------------------------------------------


@dataclass
class ContactMoment:
    """Un contact : valeurs vues par la décision (contact + decide_frames images)."""

    label: str
    index_min: float  # plus petite distance pouce-index pendant la fenêtre
    middle_min: float  # plus petite distance pouce-majeur (mesure choisie)
    middle_closing_max: float | None  # plus grande vitesse de fermeture du majeur
    extensions: tuple[float, float, float, float]  # au contact


def middle_value(s: Sample, measure: str) -> float | None:
    if measure == "ratio3d":
        return s.pinch_middle_3d
    return s.pinch_middle


def middle_closing(s: Sample, measure: str) -> float | None:
    if measure == "ratio3d":
        return s.closing_speed_middle_3d
    return s.closing_speed_middle


def contact_moments(take: list[Sample], finger: str, enter: float, measure: str,
                    window: int) -> list[ContactMoment]:
    """Contacts d'une prise : début de chaque passage sous le seuil du doigt `finger`
    ("index" : pinch_ratio < enter ; "middle" : pouce-majeur < LOOSE_MIDDLE), puis
    min / max sur `window` images à partir du contact (ce que voit la décision)."""
    moments = []
    inside = False
    for i in range(len(take)):
        s = take[i]
        if not s.hand_present:
            inside = False
            continue
        middle = middle_value(s, measure)
        if middle is None:
            return []  # pas de mesure du majeur dans ce fichier
        if finger == "index":
            now = s.pinch_ratio < enter
        else:
            now = middle < LOOSE_MIDDLE
        if now and not inside:
            index_min = s.pinch_ratio
            middle_min = middle
            closing_max = middle_closing(s, measure)
            for j in range(i + 1, min(len(take), i + window)):
                other = take[j]
                if not other.hand_present:
                    continue
                index_min = min(index_min, other.pinch_ratio)
                middle_min = min(middle_min, middle_value(other, measure))
                speed = middle_closing(other, measure)
                if speed is not None and (closing_max is None or speed > closing_max):
                    closing_max = speed
            moments.append(ContactMoment(s.label, index_min, middle_min, closing_max,
                                         s.extensions))
        inside = now
    return moments


@dataclass
class ContactGroups:
    """Contacts regroupés par geste attendu."""

    index: list[ContactMoment]  # contacts pouce-index des séquences « index »
    index_profile: list[ContactMoment]  # idem, main de profil (voir LabelInfo.profile)
    middle: list[ContactMoment]  # contacts pouce-majeur des séquences « majeur »
    three: list[ContactMoment]  # contacts pouce-index des séquences « trois doigts »


def contact_groups(samples: list[Sample], enter: float, measure: str, window: int
                   ) -> ContactGroups:
    groups = ContactGroups([], [], [], [])
    for label, take in split_takes(samples):
        info = parse_label(label)
        if info.expected == EXPECT_INDEX:
            found = contact_moments(take, "index", enter, measure, window)
            groups.index += found
            if info.profile:
                groups.index_profile += found
        elif info.expected == EXPECT_MIDDLE:
            groups.middle += contact_moments(take, "middle", enter, measure, window)
        elif info.expected == EXPECT_THREE:
            groups.three += contact_moments(take, "index", enter, measure, window)
    return groups


@dataclass
class ThresholdProposals:
    measure: str
    middle_boundary: Proposal | None  # majeur loin (index) / proche (trois doigts)
    index_boundary: Proposal | None  # index loin (majeur) / proche (trois doigts)
    middle_closing: Proposal | None  # fermeture du majeur : trois doigts + majeur / index
    middle_closing_profile: Proposal | None  # idem contre les index de la main de profil


def closing_values(moments: list[ContactMoment]) -> list[float]:
    values = []
    for m in moments:
        if m.middle_closing_max is not None:
            values.append(m.middle_closing_max)
    return values


def propose_contact_thresholds(groups: ContactGroups, measure: str) -> ThresholdProposals:
    """Propositions de seuils (marge P5 / P95 et Youden) pour une mesure du majeur.

    Convention de propose_threshold : « valeur > seuil => positif ». Pour les distances, le
    positif est le doigt LOIN (index seul pour le majeur, majeur seul pour l'index) ; pour la
    fermeture, le positif est un majeur qui se ferme (trois doigts, clic droit)."""
    far_middle = []
    for m in groups.index:
        far_middle.append(m.middle_min)
    near_middle = []
    for m in groups.three:
        near_middle.append(m.middle_min)
    far_index = []
    for m in groups.middle:
        far_index.append(m.index_min)
    near_index = []
    for m in groups.three:
        near_index.append(m.index_min)
    closing_pos = closing_values(groups.three) + closing_values(groups.middle)
    return ThresholdProposals(
        measure=measure,
        middle_boundary=propose_threshold(far_middle, near_middle),
        index_boundary=propose_threshold(far_index, near_index),
        middle_closing=propose_threshold(closing_pos, closing_values(groups.index)),
        middle_closing_profile=propose_threshold(closing_pos,
                                                 closing_values(groups.index_profile)),
    )


# --- 3. Anti-poing des trois doigts ------------------------------------------------------------


@dataclass
class GuardRates:
    """Part des images acceptées par chaque garde anti-poing (pincement à trois doigts)."""

    n_three: int  # images « trois doigts » en contact
    three_free: float  # acceptées par « un doigt libre ouvert » (annulaire / auriculaire)
    three_pinching: float  # acceptées par « index et majeur non repliés »
    n_fist: int  # images de poing avec pouce-index sous enter
    fist_free: float
    fist_pinching: float
    pinching_extension: Proposal | None  # min(ext index, ext majeur) : trois doigts / poing


def passes_free(extensions, folded_below: float) -> bool:
    return free_finger_open(extensions, FREE_FINGERS[GESTURE_THREE], folded_below)


def passes_pinching(extensions, min_extension: float) -> bool:
    return extensions[0] >= min_extension and extensions[1] >= min_extension


def guard_rates(samples: list[Sample], enter: float, folded_below: float,
                min_extension: float) -> GuardRates:
    """Images des séquences « trois doigts » avec pouce-index < enter et pouce-majeur
    < LOOSE_MIDDLE, et images de poing avec pouce-index < enter : part acceptée par chaque
    garde. Plus une proposition de pinching_min_extension (Youden)."""
    three_free = 0
    three_pinching = 0
    three_values = []
    n_three = 0
    fist_free = 0
    fist_pinching = 0
    fist_values = []
    n_fist = 0
    for s in samples:
        if not s.hand_present or s.pinch_ratio >= enter:
            continue
        info = parse_label(s.label)
        weakest = min(s.extensions[0], s.extensions[1])
        if info.expected == EXPECT_THREE:
            if s.pinch_middle is None or s.pinch_middle >= LOOSE_MIDDLE:
                continue
            n_three += 1
            three_values.append(weakest)
            if passes_free(s.extensions, folded_below):
                three_free += 1
            if passes_pinching(s.extensions, min_extension):
                three_pinching += 1
        elif info.base in ("poing", "poing_ouvre_ferme"):
            n_fist += 1
            fist_values.append(weakest)
            if passes_free(s.extensions, folded_below):
                fist_free += 1
            if passes_pinching(s.extensions, min_extension):
                fist_pinching += 1
    return GuardRates(
        n_three=n_three,
        three_free=three_free / n_three if n_three else 0.0,
        three_pinching=three_pinching / n_three if n_three else 0.0,
        n_fist=n_fist,
        fist_free=fist_free / n_fist if n_fist else 0.0,
        fist_pinching=fist_pinching / n_fist if n_fist else 0.0,
        pinching_extension=propose_threshold(three_values, fist_values),
    )
