"""Protocole v6 (défilement à deux doigts) : métronome des séquences et analyse, logique pure.

- `scroll_cue` : ce que le métronome demande à chaque instant d'une séquence (texte affiché
  par scripts/record_gestures.py ET sens attendu pour l'analyse : une seule définition).
- Analyse d'un enregistrement v6 (scripts/analyse_defilement.py) :
  1. séparation de la posture, descripteur par descripteur (marge P5 / P95 et Youden,
     comme pour les règles précédentes ; gesture_analysis.propose_threshold) ;
  2. rejeu de la VRAIE machine à états, avec le même filtre 1€ que app.py sur le point
     suivi : épisodes de défilement, faux défilements et glisser sur les négatifs, axe
     correct, sens (par rapport à la main, et à part par rapport au métronome décalé du
     temps de réaction), délai entre l'entrée en posture et le premier cran (1re entrée de
     la séquence et entrées suivantes séparées), crans pendant les débrayages (saut).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from airdesk.config import (
    EngagementConfig,
    FilterConfig,
    FingersConfig,
    PinchConfig,
    PointerConfig,
    ScrollConfig,
)
from airdesk.gesture_analysis import Proposal, Sample, propose_threshold, read_dataset
from airdesk.interpretation.state_machine import GestureStateMachine, KeyPress, Scroll, State
from airdesk.perception.one_euro import PointFilter
from airdesk.vocabulary_analysis import OPEN_HAND, features_from_sample, split_takes

# --- Métronome des séquences ---------------------------------------------------------------

UP = "haut"
DOWN = "bas"
LEFT = "gauche"
RIGHT = "droite"


@dataclass(frozen=True)
class ScrollCue:
    text: str  # consigne affichée (sans accents : police OpenCV)
    expect_scroll: bool  # un défilement est attendu à cet instant
    axis: str | None  # "v", "h", ou None (pas de défilement, ou axe libre)
    direction: str | None  # sens du mouvement de la MAIN (haut, bas, gauche, droite)


def scroll_cue(cue: str, t_ms: float) -> ScrollCue:
    """Consigne du métronome à l'instant `t_ms` de la séquence.

    - haut_bas : MONTE 1 s, DESCENDS 1 s ; gauche_droite : idem horizontalement ;
    - lent : 5 s verticales (2,5 s par sens) puis 5 s horizontales, lentement ;
    - debrayage : MONTE 0,6 s en posture, puis LACHE et redescends 0,4 s (débrayage) ;
    - ouverte_deux : 2 s deux doigts (bouger haut / bas), 2 s main ouverte (bouger).
    """
    if cue == "haut_bas":
        if t_ms % 2000 < 1000:
            return ScrollCue("MONTE", True, "v", UP)
        return ScrollCue("DESCENDS", True, "v", DOWN)
    if cue == "gauche_droite":
        if t_ms % 2000 < 1000:
            return ScrollCue("<- VERS LA GAUCHE", True, "h", LEFT)
        return ScrollCue("VERS LA DROITE ->", True, "h", RIGHT)
    if cue == "lent":
        phase = t_ms % 5000
        if t_ms % 10000 < 5000:
            if phase < 2500:
                return ScrollCue("MONTE lentement", True, "v", UP)
            return ScrollCue("DESCENDS lentement", True, "v", DOWN)
        if phase < 2500:
            return ScrollCue("<- GAUCHE lentement", True, "h", LEFT)
        return ScrollCue("DROITE lentement ->", True, "h", RIGHT)
    if cue == "debrayage":
        if t_ms % 1000 < 600:
            return ScrollCue("MONTE (deux doigts)", True, "v", UP)
        return ScrollCue("LACHE, redescends", False, None, None)
    if cue == "ouverte_deux":
        if t_ms % 4000 < 2000:
            return ScrollCue("DEUX DOIGTS (haut/bas)", True, None, None)
        return ScrollCue("MAIN OUVERTE (bouge)", False, None, None)
    raise ValueError(f"Métronome inconnu : '{cue}'")


SCROLL_CUES = ("haut_bas", "gauche_droite", "lent", "debrayage", "ouverte_deux")

# Séquences du protocole v6 (sans le suffixe de main) et leur métronome.
POSITIVE_SEQUENCES = {
    "defil_vertical": "haut_bas",
    "defil_horizontal": "gauche_droite",
    "defil_vertical_profil": "haut_bas",
    "defil_horizontal_profil": "gauche_droite",
    "defil_lent": "lent",
}
MIXED_SEQUENCES = {"debrayages": "debrayage", "ouverte_deux_doigts": "ouverte_deux"}
NEGATIVE_SEQUENCES = ["main_ouverte_rapide", "trois_doigts_glisser", "poing",
                      "main_repos_profil"]
HAND_SUFFIXES = ("_main_droite", "_main_gauche")


def base_label(label: str) -> tuple[str, str]:
    """« defil_vertical_main_gauche » -> (« defil_vertical », « gauche »)."""
    for suffix in HAND_SUFFIXES:
        if label.endswith(suffix):
            return label[: -len(suffix)], suffix.replace("_main_", "")
    return label, "droite"


# --- Lecture : point suivi du défilement ---------------------------------------------------


@dataclass
class ScrollSample:
    """Une image : la Sample habituelle + le point suivi (milieu des bouts 8 et 12) en
    unités homogènes de l'image, et l'écart index-majeur."""

    sample: Sample
    point: tuple[float, float] | None
    size: float | None
    index_middle_gap: float | None


def read_scroll_dataset(path: Path) -> list[ScrollSample]:
    """Lit un CSV de record_gestures.py. Le point suivi est reconstitué : poignet (wrist_x,
    wrist_y, en fractions de l'image) + milieu des points 8 et 12 normalisés (relatifs au
    poignet, divisés par la taille de main 2D homogène) x taille de main. La taille de main
    enregistrée est en unités de l'image (comme en direct) : approximation documentée."""
    aspect = 4 / 3
    json_path = path.with_suffix(".json")
    if json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            aspect = json.load(f).get("dataset", {}).get("aspect", aspect)
    samples = read_dataset(path)
    result = []
    with open(path, encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    for i in range(len(samples)):
        record = records[i]
        point = None
        size = None
        gap = None
        if samples[i].hand_present and record.get("x8") and record.get("wrist_x"):
            size = float(record["hand_size"])
            mid_x = (float(record["x8"]) + float(record["x12"])) / 2
            mid_y = (float(record["y8"]) + float(record["y12"])) / 2
            point = (float(record["wrist_x"]) * aspect + mid_x * size,
                     float(record["wrist_y"]) + mid_y * size)
            dx = float(record["x8"]) - float(record["x12"])
            dy = float(record["y8"]) - float(record["y12"])
            gap = (dx * dx + dy * dy) ** 0.5  # déjà divisé par la taille de main
        if record.get("index_middle_gap"):
            gap = float(record["index_middle_gap"])
        result.append(ScrollSample(samples[i], point, size, gap))
    return result


# --- 1. Séparation de la posture -----------------------------------------------------------

def fingers_extension(s: ScrollSample) -> float:
    return min(s.sample.extensions[0], s.sample.extensions[1])


def others_extension(s: ScrollSample) -> float:
    return max(s.sample.extensions[2], s.sample.extensions[3])


def thumb_index(s: ScrollSample) -> float:
    return s.sample.pinch_ratio


def thumb_middle(s: ScrollSample) -> float | None:
    return s.sample.pinch_middle


def index_middle(s: ScrollSample) -> float | None:
    return s.index_middle_gap


# nom : (fonction, posture = valeur haute ?)
DESCRIPTORS = {
    "min(ext index, ext majeur)": (fingers_extension, True),
    "max(ext annulaire, ext auriculaire)": (others_extension, False),
    "pouce-index": (thumb_index, True),
    "pouce-majeur": (thumb_middle, True),
    "écart index-majeur": (index_middle, False),
}


@dataclass
class Separation:
    descriptor: str
    negative: str
    proposal: Proposal | None
    positive_is_high: bool

    def threshold(self) -> float | None:
        """Seuil proposé (milieu de la marge) dans le sens d'origine du descripteur."""
        if self.proposal is None:
            return None
        return self.proposal.threshold if self.positive_is_high else -self.proposal.threshold


def descriptor_values(samples: list[ScrollSample], name: str) -> list[float]:
    function, _ = DESCRIPTORS[name]
    values = []
    for s in samples:
        if not s.sample.hand_present:
            continue
        value = function(s)
        if value is not None:
            values.append(value)
    return values


def group(samples: list[ScrollSample], bases) -> list[ScrollSample]:
    selected = []
    for s in samples:
        if base_label(s.sample.label)[0] in bases:
            selected.append(s)
    return selected


def posture_separations(samples: list[ScrollSample]) -> list[Separation]:
    """Pour chaque descripteur et chaque séquence négative : la posture (séquences de
    défilement continu) contre ce négatif. Un descripteur « bas = posture » est inversé pour
    propose_threshold (convention : valeur > seuil => positif)."""
    positives = group(samples, POSITIVE_SEQUENCES)
    result = []
    for name, (_, high) in DESCRIPTORS.items():
        pos = descriptor_values(positives, name)
        for negative in NEGATIVE_SEQUENCES:
            neg = descriptor_values(group(samples, [negative]), name)
            if not high:
                pos_signed = [-v for v in pos]
                neg_signed = [-v for v in neg]
            else:
                pos_signed = pos
                neg_signed = neg
            result.append(Separation(name, negative, propose_threshold(pos_signed, neg_signed),
                                     high))
    return result


# --- 2. Rejeu de la machine à états --------------------------------------------------------

REPLAY_POINTER = (0.5, 0.5)


@dataclass
class TakeReplay:
    label: str
    episodes: int  # entrées en défilement
    notches_x: float  # crans cumulés (signés)
    notches_y: float
    gestures: list[str]  # clics / glisser émis (faux gestes pendant un défilement)
    correct_axis: int  # images avec cran sur l'axe attendu (métronome décalé)
    wrong_axis: int
    # Sens comparé au déplacement RÉEL de la main sur la même image (le contenu suit-il la
    # main ?) : crans dans le bon sens / dans le mauvais.
    hand_direction_ok: float
    hand_direction_wrong: float
    # Sens comparé au métronome, décalé du temps de réaction (CUE_REACTION_MS) : mesure si
    # l'utilisateur a suivi la consigne autant que le défilement lui-même.
    cue_direction_ok: float
    cue_direction_wrong: float
    unexpected: float  # crans émis quand aucun défilement n'est attendu (débrayage, négatif)
    first_entry_delay: float | None  # 1re entrée de la séquence : posture -> premier cran
    later_entry_delays: list[float]  # entrées suivantes (débrayages, reprises)
    # Flèches (axe réglé sur "arrows") : nombre par touche, flèches dans le sens de la main
    # ou à l'envers, flèches quand aucun défilement n'est attendu.
    arrows: dict[str, int] = field(default_factory=dict)
    arrow_direction_ok: int = 0
    arrow_direction_wrong: int = 0
    arrows_unexpected: int = 0


# Temps de réaction à la consigne du métronome : environ 300 ms (ordre de grandeur du temps
# de réaction visuel simple chez l'adulte).
CUE_REACTION_MS = 300


def expected_notch_sign(direction: str, natural: bool) -> tuple[str, float]:
    """Axe du cran et signe attendus pour un mouvement de la main (voir scroll.py)."""
    sign = 1.0 if natural else -1.0
    if direction == UP:
        return "y", -sign
    if direction == DOWN:
        return "y", sign
    if direction == LEFT:
        return "x", sign
    return "x", -sign


def follows_hand(event, hand_move: tuple[float, float], natural: bool) -> bool | None:
    """Le cran va-t-il dans le sens du mouvement de la main sur cette image ? (None si la
    main n'a pas bougé sur l'axe du cran.) Sens naturel : main qui monte (y diminue) ->
    dy < 0 ; main vers la droite (x augmente) -> dx < 0."""
    sign = 1.0 if natural else -1.0
    if event.dy != 0:
        if hand_move[1] == 0:
            return None
        return event.dy * hand_move[1] * sign > 0
    if event.dx != 0:
        if hand_move[0] == 0:
            return None
        return event.dx * hand_move[0] * sign < 0
    return None


def key_follows_hand(key: str, hand_move: tuple[float, float], natural: bool) -> bool | None:
    """La flèche va-t-elle dans le sens de la main sur cette image ? Sens naturel : main vers
    la gauche (x diminue) -> right ; main vers le haut (y diminue) -> down. None si la main
    n'a pas bougé sur l'axe de la flèche."""
    if key in ("left", "right"):
        move = hand_move[0]
        expected = "right" if move < 0 else "left"
    else:
        move = hand_move[1]
        expected = "down" if move < 0 else "up"
    if move == 0:
        return None
    if not natural:
        expected = {"left": "right", "right": "left", "up": "down", "down": "up"}[expected]
    return key == expected


def score_key(replay: TakeReplay, key: str, cue: str | None, t_ms: float, natural: bool,
              hand_move: tuple[float, float]) -> None:
    """Classe une flèche : attendue ou non (métronome décalé), axe, sens par rapport à la
    main (une flèche compte pour 1)."""
    replay.arrows[key] = replay.arrows.get(key, 0) + 1
    follows = key_follows_hand(key, hand_move, natural)
    if follows is True:
        replay.arrow_direction_ok += 1
    elif follows is False:
        replay.arrow_direction_wrong += 1
    if cue is None:
        replay.arrows_unexpected += 1
        return
    expected = scroll_cue(cue, max(0.0, t_ms - CUE_REACTION_MS))
    if not expected.expect_scroll:
        replay.arrows_unexpected += 1
        return
    if expected.axis is not None:
        key_axis = "h" if key in ("left", "right") else "v"
        if key_axis == expected.axis:
            replay.correct_axis += 1
        else:
            replay.wrong_axis += 1


def replay_take(label: str, take: list[ScrollSample], pinch: PinchConfig,
                fingers: FingersConfig, scroll: ScrollConfig,
                filter_cfg: FilterConfig | None = None) -> TakeReplay:
    """Rejoue une prise : la machine (pointage relatif, point de pointage fixe) reçoit les
    descripteurs, la vitesse du poignet et le point suivi reconstitué, filtré par le même
    filtre 1€ que app.py (`filter_cfg` ; None = sans filtre). Activation simulée au début."""
    engagement = EngagementConfig(hold_ms=100, lost_timeout_ms=10**9, rest_ms=0,
                                  activate_in_zone=False)
    machine = GestureStateMachine(engagement, pinch, fingers, PointerConfig(mode="relative"),
                                  scroll=scroll)
    point_filter = None
    if filter_cfg is not None:
        point_filter = PointFilter(filter_cfg.min_cutoff, filter_cfg.beta, filter_cfg.d_cutoff)
    base, _ = base_label(label)
    cue = POSITIVE_SEQUENCES.get(base) or MIXED_SEQUENCES.get(base)
    start = take[0].sample.t_in_sequence_ms if take else 0
    t = start - 400
    while t < start:
        machine.update(t, OPEN_HAND, REPLAY_POINTER)
        t += 33
    replay = TakeReplay(label, 0, 0.0, 0.0, [], 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, None, [])
    posture_start = None
    episode_start = None
    first_notch_seen = False
    was_scrolling = False
    previous_point = None
    for s in take:
        t = s.sample.t_in_sequence_ms
        if not s.sample.hand_present or s.point is None:
            machine.update(t, None, None)
            posture_start = None
            previous_point = None
            if point_filter is not None:
                point_filter.reset()
            continue
        point = s.point
        if point_filter is not None:
            point = point_filter(point[0], point[1], t / 1000.0)
        hand_move = (0.0, 0.0)
        if previous_point is not None:
            hand_move = (point[0] - previous_point[0], point[1] - previous_point[1])
        previous_point = point
        features = features_from_sample(s.sample)
        if s.index_middle_gap is not None:
            features = replace(features, index_middle_gap=s.index_middle_gap)
        events = machine.update(t, features, REPLAY_POINTER, s.sample.wrist_speed, point,
                                s.size)
        if machine.scroll_posture == "oui":
            if posture_start is None:
                posture_start = t
        elif machine.state != State.SCROLLING:
            posture_start = None
        scrolling = machine.state == State.SCROLLING
        if scrolling and not was_scrolling:
            replay.episodes += 1
            episode_start = posture_start if posture_start is not None else t
            first_notch_seen = False
        was_scrolling = scrolling
        if machine.gesture_event:
            replay.gestures.append(machine.gesture_event)
        for event in events:
            if isinstance(event, KeyPress):
                score_key(replay, event.key, cue, t, scroll.natural, hand_move)
                continue
            if not isinstance(event, Scroll):
                continue
            replay.notches_x += event.dx
            replay.notches_y += event.dy
            if not first_notch_seen and episode_start is not None:
                delay = t - episode_start
                if replay.episodes == 1:
                    replay.first_entry_delay = delay
                else:
                    replay.later_entry_delays.append(delay)
                first_notch_seen = True
            score_notch(replay, event, cue, t, scroll.natural, hand_move)
    return replay


def score_notch(replay: TakeReplay, event, cue: str | None, t_ms: float, natural: bool,
                hand_move: tuple[float, float] = (0.0, 0.0)) -> None:
    """Classe un cran émis : attendu ou non (métronome décalé du temps de réaction), bon axe,
    sens par rapport à la main (même image) et par rapport au métronome."""
    amount = abs(event.dx) + abs(event.dy)
    follows = follows_hand(event, hand_move, natural)
    if follows is True:
        replay.hand_direction_ok += amount
    elif follows is False:
        replay.hand_direction_wrong += amount
    if cue is None:
        replay.unexpected += amount
        return
    expected = scroll_cue(cue, max(0.0, t_ms - CUE_REACTION_MS))
    if not expected.expect_scroll:
        replay.unexpected += amount
        return
    axis_of_event = "y" if abs(event.dy) >= abs(event.dx) else "x"
    if expected.axis is not None:
        wanted_axis = "y" if expected.axis == "v" else "x"
        if axis_of_event == wanted_axis:
            replay.correct_axis += 1
        else:
            replay.wrong_axis += 1
    if expected.direction is not None:
        axis, sign = expected_notch_sign(expected.direction, natural)
        value = event.dy if axis == "y" else event.dx
        if value * sign > 0:
            replay.cue_direction_ok += abs(value)
        elif value != 0:
            replay.cue_direction_wrong += abs(value)


def replay_all(samples: list[ScrollSample], pinch: PinchConfig, fingers: FingersConfig,
               scroll: ScrollConfig, filter_cfg: FilterConfig | None = None
               ) -> list[TakeReplay]:
    """Rejoue toutes les prises de séquences connues du protocole v6 (filtre 1€ du point
    suivi : `filter_cfg`, comme app.py)."""
    known = set(POSITIVE_SEQUENCES) | set(MIXED_SEQUENCES) | set(NEGATIVE_SEQUENCES)
    result = []
    plain = []
    for s in samples:
        plain.append(s.sample)
    index = 0
    for label, take in split_takes(plain):
        scroll_take = samples[index:index + len(take)]
        index += len(take)
        if base_label(label)[0] in known:
            result.append(replay_take(label, scroll_take, pinch, fingers, scroll, filter_cfg))
    return result
