"""Enregistrement guidé et étiqueté de gestes, pour régler la détection du pincement.

Usage (venv activé, depuis la racine du projet) :

    python scripts/record_gestures.py --participant P01
    python scripts/record_gestures.py --seconds 5        # séquences plus courtes (essai)
    python scripts/record_gestures.py --participant P01 --protocol 5   # trois pincements

Une fenêtre guide l'utilisateur à travers des séquences de 10 s, chacune précédée d'un compte
à rebours de 3 s. Protocole 5 (vocabulaire à trois pincements) : 9 séquences avec la main
droite, une pause pour changer de main, puis les 9 mêmes avec la main gauche, plus 4 en miroir
où elle vise la DROITE de l'écran (son côté « profil ») ; --hands pour une seule main.
Chaque image est enregistrée dans data/datasets/AAAA-MM-JJ_HH-MM-SS.csv
avec son étiquette (la séquence en cours), tous les descripteurs et les 21 points de la main
normalisés (relatifs au poignet, divisés par la taille de la main). Un .json à côté garde les
réglages et le déroulé. AUCUNE IMAGE n'est enregistrée (RGPD).

`q` ou Échap : arrêter (ce qui est déjà enregistré est conservé).

Remarque d'architecture : c'est un outil de recherche, hors de l'application ; comme
check_camera.py, il relie lui-même capture, perception et interprétation.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2

from airdesk.capture import Camera
from airdesk.config import PROJECT_ROOT, apply_cli_overrides, load_config
from airdesk.interpretation.features import (
    WRIST,
    compute_features,
    normalize_landmarks,
    wrist_speed,
)
from airdesk.interpretation.pinch_rules import ClosingSpeed
from airdesk.perception import HandTracker
from airdesk.scroll_analysis import SCROLL_CUES, scroll_cue
from airdesk.session_log import HAND_COLUMNS, build_metadata, hand_columns
from airdesk.ui.debug_view import BONES

DATASET_DIR = PROJECT_ROOT / "data" / "datasets"
WINDOW_NAME = "AirDesk - enregistrement (q ou Echap pour arreter)"
METRONOME_FLASH_MS = 300  # durée d'affichage de « PINCE ! » au début de chaque seconde
# Version du protocole, notée dans le JSON : 2 = consigne du pincement maintenu précisée
# (doigts collés, petits mouvements) et position / vitesse du poignet enregistrées ;
# 3 = séquence négative « main_repos_profil » et colonnes palm_width / palm_facing ;
# 4 = main tournée vers la GAUCHE de l'écran (pivot de l'avant-bras en pointage absolu) :
#     pincements_repetes_gauche (positif), main_repos_profil_gauche et va_et_vient_gauche
#     (négatifs) ; colonnes pinch_ratio_3d, closing_speed et closing_speed_3d ;
# 5 = vocabulaire à trois pincements (2026-12-22) : pincements pouce-index, pouce-majeur et
#     à trois doigts, au centre et en visant la gauche, main droite PUIS main gauche
#     (étiquettes suffixées _main_droite / _main_gauche) ; colonnes hand_side,
#     pinch_middle, pinch_middle_3d, closing_speed_middle, closing_speed_middle_3d ;
# 6 = défilement à deux doigts (2026-12-22) : défilements vertical / horizontal au centre et
#     de profil, lents, débrayages, alternance main ouverte <-> deux doigts ; négatifs :
#     main ouverte qui pointe vite, glisser à trois doigts, poing, main au repos de profil.
#     Main droite puis main gauche. Colonne index_middle_gap.
PROTOCOL_VERSION = 4  # protocole par défaut (option --protocol)
HAND_CHANGE_MS = 8000  # pause pour changer de main (protocole 5)
HAND_LABELS = {"right": "main_droite", "left": "main_gauche"}
HAND_NAMES = {"right": "DROITE", "left": "GAUCHE"}
VA_ET_VIENT_PERIOD_MS = 2000  # un aller-retour centre -> gauche -> centre toutes les 2 s


@dataclass(frozen=True)
class Sequence:
    label: str  # étiquette écrite dans le CSV
    instructions: tuple[str, ...]  # consigne affichée (sans accents : police OpenCV limitée)
    # Indication rythmée : None, "pince" (« PINCE ! » une fois par seconde) ou
    # "va_et_vient" (« ALLER » puis « RETOUR », un aller-retour toutes les 2 s).
    cue: str | None = None


SEQUENCES = [
    Sequence("main_ouverte", ("Main ouverte, doigts ecartes,", "face a la camera. Bouge-la.")),
    Sequence(
        "pincements_repetes",
        ("Pince pouce-index a chaque PINCE !", "puis relache bien entre deux."),
        cue="pince",
    ),
    Sequence(
        "pincement_maintenu",
        ("Pince et GARDE pouce et index COLLES 10 s.",
         "Petits mouvements lents, sans relacher,", "sans revenir en arriere."),
    ),
    Sequence("poing", ("Poing ferme, pouce pose sur l'index replie.", "Bouge le poing.")),
    Sequence("poing_ouvre_ferme", ("Ouvre et ferme le poing,", "sans pincer.")),
    Sequence("main_relachee", ("Main relachee, naturelle,", "comme au repos devant l'ecran.")),
    Sequence("parasites", ("Gestes libres SANS pincer :", "se gratter, montrer, saluer...")),
    Sequence(
        "main_repos_profil",
        ("Main detendue DE COTE (profil),", "pouce contre l'index, comme au repos.",
         "Bouge un peu, sans montrer la paume."),
    ),
    Sequence(
        "pincements_repetes_gauche",
        ("Main placee comme pour viser la GAUCHE", "de l'ecran (avant-bras tourne) :",
         "pince a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "main_repos_profil_gauche",
        ("Main au repos, placee a GAUCHE", "(comme pour viser la gauche de l'ecran),",
         "SANS pincer. Bouge un peu."),
    ),
    Sequence(
        "va_et_vient_gauche",
        ("SANS pincer : main du centre vers la", "GAUCHE de l'ecran puis retour,",
         "un aller-retour toutes les 2 s."),
        cue="va_et_vient",
    ),
    Sequence(
        "pincement_vers_camera",
        ("Index pointe VERS la camera :", "pince a chaque PINCE !"),
        cue="pince",
    ),
]


# Protocole 5 : les mêmes séquences avec chaque main. Pour les pincements « répétés », un
# pincement à chaque PINCE ! puis relâcher franchement ; « gauche » = main placée comme pour
# viser la GAUCHE de l'écran (avant-bras tourné : c'est là que le majeur paraît collé au
# pouce, voir docs/journal.md du 2026-12-22).
SEQUENCES_V5 = [
    Sequence(
        "index_repetes",
        ("Pince POUCE-INDEX a chaque PINCE !", "bref, puis relache bien.",
         "Majeur et autres doigts detendus."),
        cue="pince",
    ),
    Sequence(
        "index_repetes_gauche",
        ("Main placee pour viser la GAUCHE", "de l'ecran : POUCE-INDEX",
         "a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "majeur_repetes",
        ("Pince POUCE-MAJEUR a chaque PINCE !", "bref, puis relache bien.",
         "Index leve, loin du pouce."),
        cue="pince",
    ),
    Sequence(
        "majeur_repetes_gauche",
        ("Main placee pour viser la GAUCHE :", "POUCE-MAJEUR a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "trois_doigts_repetes",
        ("Pince POUCE + INDEX + MAJEUR", "a chaque PINCE !, puis relache.",
         "Annulaire et auriculaire : comme tu veux."),
        cue="pince",
    ),
    Sequence(
        "trois_doigts_repetes_gauche",
        ("Main placee pour viser la GAUCHE :", "POUCE + INDEX + MAJEUR",
         "a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "trois_doigts_maintenu",
        ("Pince POUCE + INDEX + MAJEUR et GARDE", "10 s en DEPLACANT la main",
         "(comme pour glisser une fenetre)."),
    ),
    Sequence("poing", ("Poing ferme, pouce pose sur les doigts", "replies. Bouge le poing.")),
    Sequence(
        "main_repos_profil_gauche",
        ("Main au repos, placee a GAUCHE", "(comme pour viser la gauche),",
         "SANS pincer. Bouge un peu."),
    ),
]


# Main GAUCHE seulement : séquences en miroir, main placée pour viser la DROITE de l'écran.
# C'est de ce côté qu'une main gauche pivote et passe de profil (comme la main droite qui
# vise la gauche). Ajoutées après les séquences communes (2026-12-22).
SEQUENCES_V5_LEFT_HAND_MIRROR = [
    Sequence(
        "index_repetes_droite",
        ("Main placee pour viser la DROITE", "de l'ecran : POUCE-INDEX",
         "a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "majeur_repetes_droite",
        ("Main placee pour viser la DROITE :", "POUCE-MAJEUR a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "trois_doigts_repetes_droite",
        ("Main placee pour viser la DROITE :", "POUCE + INDEX + MAJEUR",
         "a chaque PINCE !"),
        cue="pince",
    ),
    Sequence(
        "main_repos_profil_droite",
        ("Main au repos, placee a DROITE", "(comme pour viser la droite),",
         "SANS pincer. Bouge un peu."),
    ),
]


# Côté où la main passe de profil : la main droite qui vise la GAUCHE de l'écran, la main
# gauche qui vise la DROITE (avant-bras tourné vers l'intérieur).
PROFILE_SIDE = {"right": "GAUCHE", "left": "DROITE"}


def scroll_sequences(side: str) -> list[Sequence]:
    """Protocole 6 : séquences de défilement pour une main (consignes selon le côté de
    profil de cette main). Posture : index et majeur tendus, annulaire et auriculaire
    replies, pouce replie ou sur le cote, LOIN de l'index et du majeur."""
    profile = PROFILE_SIDE[side]
    posture = "Index + majeur tendus, pouce LOIN."
    return [
        Sequence("defil_vertical", ("DEFILEMENT deux doigts :", posture,
                                    "suis MONTE / DESCENDS."), cue="haut_bas"),
        Sequence("defil_horizontal", ("DEFILEMENT deux doigts :", posture,
                                      "suis GAUCHE / DROITE."), cue="gauche_droite"),
        Sequence("defil_vertical_profil",
                 (f"Main placee pour viser la {profile} :", posture, "MONTE / DESCENDS."),
                 cue="haut_bas"),
        Sequence("defil_horizontal_profil",
                 (f"Main placee pour viser la {profile} :", posture, "GAUCHE / DROITE."),
                 cue="gauche_droite"),
        Sequence("defil_lent", ("Deux doigts, TRES LENTEMENT :", "suis la consigne",
                                "(vertical puis horizontal)."), cue="lent"),
        Sequence("debrayages", ("Deux doigts : MONTE, puis LACHE la", "posture et redescends,",
                                "et recommence (debrayage)."), cue="debrayage"),
        Sequence("ouverte_deux_doigts", ("Alterne DEUX DOIGTS (bouge) et", "MAIN OUVERTE (bouge)",
                                         "a chaque consigne."), cue="ouverte_deux"),
        Sequence("main_ouverte_rapide", ("Main OUVERTE : pointe et deplace-la", "VITE partout",
                                         "(comme pour viser l'ecran).")),
        Sequence("trois_doigts_glisser", ("GLISSER : pince pouce + index + majeur", "et deplace",
                                          "la main, relache, recommence.")),
        Sequence("poing", ("Poing ferme, pouce pose sur les doigts", "replies. Bouge le poing.")),
        Sequence("main_repos_profil", (f"Main au repos, placee a {profile}", "(de profil),",
                                       "SANS pincer. Bouge un peu.")),
    ]


def protocol_sequences(protocol: int, hands: list[str]) -> list[tuple[str | None, Sequence]]:
    """Séquences à enregistrer, dans l'ordre : (main ou None, séquence). Protocole 5 : les
    séquences v5 pour chaque main de `hands`, étiquettes suffixées par la main."""
    if protocol == 6:
        result = []
        for side in hands:
            for seq in scroll_sequences(side):
                label = f"{seq.label}_{HAND_LABELS[side]}"
                instructions = (f"[MAIN {HAND_NAMES[side]}]",) + seq.instructions
                result.append((side, Sequence(label, instructions, seq.cue)))
        return result
    if protocol != 5:
        result = []
        for seq in SEQUENCES:
            result.append((None, seq))
        return result
    result = []
    for side in hands:
        sequences = list(SEQUENCES_V5)
        if side == "left":
            sequences += SEQUENCES_V5_LEFT_HAND_MIRROR
        for seq in sequences:
            label = f"{seq.label}_{HAND_LABELS[side]}"
            instructions = (f"[MAIN {HAND_NAMES[side]}]",) + seq.instructions
            result.append((side, Sequence(label, instructions, seq.cue)))
    return result


def dataset_columns() -> list[str]:
    columns = ["label", "t_in_sequence_ms", "timestamp_ms", "handedness", "hand_side"]
    columns += HAND_COLUMNS
    columns.append("hand_size")
    # Position du poignet dans l'image (0 à 1, image en miroir) et sa vitesse en tailles de
    # main par seconde : permet de vérifier si les décrochages arrivent pendant les gestes
    # rapides. Vitesse vide à la première image et après une perte de la main.
    columns += ["wrist_x", "wrist_y", "wrist_speed"]
    # Vitesse de fermeture des doigts (baisse de pinch_ratio / pinch_ratio_3d par seconde,
    # sur ~200 ms) : un vrai pincement rapproche activement les doigts.
    columns += ["closing_speed", "closing_speed_3d"]
    # Idem pour le pouce-majeur (protocole 5) : un vrai pincement du majeur le rapproche.
    columns += ["closing_speed_middle", "closing_speed_middle_3d"]
    for i in range(21):
        for axis in ("x", "y", "z"):
            columns.append(f"{axis}{i}")
    return columns


def speed_since(hand, previous, timestamp_ms: int, aspect: float) -> float | None:
    """Vitesse du poignet depuis l'image précédente (tailles de main par seconde).

    `previous` : (timestamp_ms, landmarks) de l'image précédente avec main, ou None.
    """
    if previous is None:
        return None
    previous_ms, previous_landmarks = previous
    dt_s = (timestamp_ms - previous_ms) / 1000.0
    return wrist_speed(hand.landmarks, previous_landmarks, dt_s, aspect)


def optional_text(value, decimals: int = 3) -> str:
    return "" if value is None else f"{value:.{decimals}f}"


def dataset_row(
    label: str, t_ms: int, timestamp_ms: int, hand, features, aspect: float, speed=None,
    closing=None, closing_3d=None, closing_middle=None, closing_middle_3d=None,
) -> list:
    """Une ligne du CSV : étiquette, descripteurs, poignet, 21 points normalisés.

    Sans main, toutes les colonnes après hand_present sont vides. `hand_side` : main de
    l'utilisateur (étiquette MediaPipe corrigée du miroir).
    """
    row = [label, t_ms, timestamp_ms]
    if hand is None:
        row += ["", ""]
    else:
        row += [hand.handedness, hand.side]
    row += hand_columns(features)
    if hand is None:
        row.append("")
        row += ["", "", ""]
        row += ["", ""]
        row += ["", ""]
        row += [""] * 63
        return row
    row.append(f"{features.hand_size:.4f}")
    wrist_x, wrist_y, _ = hand.landmarks[WRIST]
    row += [f"{wrist_x:.4f}", f"{wrist_y:.4f}", "" if speed is None else f"{speed:.3f}"]
    row += [optional_text(closing), optional_text(closing_3d)]
    row += [optional_text(closing_middle), optional_text(closing_middle_3d)]
    for x, y, z in normalize_landmarks(hand.landmarks, aspect):
        row += [f"{x:.4f}", f"{y:.4f}", f"{z:.4f}"]
    return row


def write_json(path: Path, metadata: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def put_text(image, text, org, scale=0.6, color=(255, 255, 255), thickness=2) -> None:
    """Texte lisible sur tout fond : contour noir puis texte."""
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_overlay(image, hand, features, sequence, number, total, t_ms, duration_ms, recording):
    h, w = image.shape[:2]
    if hand is not None:
        pts = []
        for lm in hand.landmarks:
            pts.append((int(lm[0] * w), int(lm[1] * h)))
        for a, b in BONES:
            cv2.line(image, pts[a], pts[b], (80, 200, 80), 2)

    put_text(image, f"{number}/{total}  {sequence.label}", (12, 28), 0.65, (0, 220, 255))
    y = 58
    for line in sequence.instructions:
        put_text(image, line, (12, y), 0.6)
        y += 28

    if recording:
        cv2.circle(image, (w - 30, 25), 9, (0, 0, 255), -1)
        put_text(image, "REC", (w - 85, 32), 0.6, (0, 0, 255))
        # Barre de progression en bas de l'image.
        cv2.rectangle(image, (0, h - 8), (int(w * t_ms / duration_ms), h), (0, 0, 255), -1)
        if sequence.cue == "pince" and t_ms % 1000 < METRONOME_FLASH_MS:
            put_text(image, "PINCE !", (w // 2 - 90, h // 2), 1.6, (0, 255, 255), 4)
        elif sequence.cue in SCROLL_CUES:
            put_text(image, scroll_cue(sequence.cue, t_ms).text, (w // 2 - 200, h // 2), 1.1,
                     (0, 255, 255), 3)
        elif sequence.cue == "va_et_vient":
            if t_ms % VA_ET_VIENT_PERIOD_MS < VA_ET_VIENT_PERIOD_MS // 2:
                put_text(image, "<- ALLER (gauche)", (w // 2 - 170, h // 2), 1.1,
                         (0, 255, 255), 3)
            else:
                put_text(image, "RETOUR (centre) ->", (w // 2 - 170, h // 2), 1.1,
                         (255, 200, 0), 3)
    else:
        remaining = (duration_ms - t_ms) // 1000 + 1
        put_text(image, "Prepare-toi...", (w // 2 - 90, h // 2 - 50), 0.8)
        put_text(image, str(remaining), (w // 2 - 20, h // 2 + 30), 2.5, (0, 220, 255), 5)

    if features is not None:
        put_text(
            image,
            f"index {features.pinch_ratio:.2f}  majeur {features.pinch_middle:.2f} "
            f"(3D {features.pinch_middle_3d:.2f})  replies {features.folded_fingers}",
            (12, h - 20),
            0.5,
        )
    else:
        put_text(image, "aucune main", (12, h - 20), 0.5, (0, 0, 255))
    return image


def show_image(image) -> bool:
    """Affiche l'image ; True si l'utilisateur demande l'arrêt (q ou Échap)."""
    cv2.imshow(WINDOW_NAME, image)
    key = cv2.waitKey(1) & 0xFF
    return key in (ord("q"), 27)


def run_phase(*, frames, tracker, cfg, aspect, sequence, number, total, duration_ms, writer,
              display=show_image) -> bool:
    """Affiche (et enregistre si `writer`) pendant `duration_ms`. False si l'utilisateur quitte.

    Arguments par mot-clé seulement (`*`) : un appel avec des arguments dans le désordre
    échoue tout de suite au lieu de mélanger les objets. `display(image)` renvoie True pour
    arrêter (remplacé par une fonction muette dans les tests).
    """
    start_ms = None
    previous = None  # (timestamp_ms, landmarks) de la dernière image avec main
    # Vitesses de fermeture. ATTENTION au nom des variables : une boucle « for tracker in ... »
    # sur ces objets écrasait le suivi de main `tracker` (bug du 2026-12-22 : après une image
    # sans main, tracker.detect était appelé sur un ClosingSpeed).
    closing = ClosingSpeed()
    closing_3d = ClosingSpeed()
    closing_middle = ClosingSpeed()
    closing_middle_3d = ClosingSpeed()
    closing_speeds = [closing, closing_3d, closing_middle, closing_middle_3d]
    for frame in frames:
        if start_ms is None:
            start_ms = frame.timestamp_ms
        t_ms = frame.timestamp_ms - start_ms
        if t_ms >= duration_ms:
            return True

        hands = tracker.detect(frame.rgb, frame.timestamp_ms)
        hand = hands[0] if hands else None
        features = None
        speed = None
        closing_speed = None
        closing_speed_3d = None
        speed_middle = None
        speed_middle_3d = None
        if hand is not None:
            features = compute_features(
                hand.landmarks, cfg.fingers.folded_below, cfg.fingers.folded_below_3d, aspect
            )
            speed = speed_since(hand, previous, frame.timestamp_ms, aspect)
            previous = (frame.timestamp_ms, hand.landmarks)
            closing_speed = closing.update(frame.timestamp_ms, features.pinch_ratio)
            closing_speed_3d = closing_3d.update(frame.timestamp_ms, features.pinch_ratio_3d)
            speed_middle = closing_middle.update(frame.timestamp_ms, features.pinch_middle)
            speed_middle_3d = closing_middle_3d.update(frame.timestamp_ms,
                                                       features.pinch_middle_3d)
        else:
            previous = None  # après une perte de la main, les vitesses repartent de zéro
            for speed_tracker in closing_speeds:
                speed_tracker.reset()
        if writer is not None:
            writer.writerow(
                dataset_row(sequence.label, t_ms, frame.timestamp_ms, hand, features, aspect,
                            speed, closing_speed, closing_speed_3d, speed_middle,
                            speed_middle_3d)
            )

        image = draw_overlay(
            frame.bgr, hand, features, sequence, number, total, t_ms, duration_ms,
            recording=writer is not None,
        )
        if display(image):
            return False
    return False  # le flux de la caméra s'est arrêté


def main() -> None:
    parser = argparse.ArgumentParser(description="Enregistrement guidé de gestes étiquetés.")
    parser.add_argument("--participant", default="P00",
                        help="code pseudonyme (ex. P01), jamais un nom (RGPD)")
    parser.add_argument("--seconds", type=float, default=10, help="durée de chaque séquence (s)")
    parser.add_argument("--countdown", type=float, default=3, help="compte à rebours (s)")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--protocol", type=int, choices=[4, 5, 6], default=PROTOCOL_VERSION,
                        help="4 = pincement pouce-index (défaut) ; 5 = trois pincements ; "
                             "6 = défilement à deux doigts (5 et 6 : main droite puis "
                             "main gauche)")
    parser.add_argument("--hands", default="right,left",
                        help="protocoles 5 et 6 : mains enregistrées, dans l'ordre (right,left ; "
                             "right ; left)")
    args = parser.parse_args()
    hands = []
    for side in args.hands.split(","):
        side = side.strip()
        if side not in HAND_LABELS:
            parser.error(f"--hands : main inconnue « {side} » (right, left)")
        hands.append(side)
    plan = protocol_sequences(args.protocol, hands)

    cfg = load_config(args.config)
    camera_cfg = apply_cli_overrides(cfg.camera, args.camera, args.backend, args.width, args.height)
    cfg = replace(cfg, camera=camera_cfg)
    backend = None if camera_cfg.backend == "auto" else camera_cfg.backend

    print(f"Ouverture de la caméra {camera_cfg.index}...")
    with Camera(camera_cfg.index, camera_cfg.width, camera_cfg.height, backend=backend) as cam, \
            HandTracker(max_hands=1) as tracker:
        csv_path, metadata = record_session(
            cam=cam, tracker=tracker, cfg=cfg, plan=plan, participant=args.participant,
            protocol=args.protocol, hands=hands, seconds=args.seconds,
            countdown_s=args.countdown, dataset_dir=DATASET_DIR,
        )
    cv2.destroyAllWindows()
    done = len(metadata["dataset"]["completed"])
    scripts = {5: "analyse_vocabulaire.py", 6: "analyse_defilement.py"}
    script = scripts.get(args.protocol, "analyse_gestures.py")
    print(f"{done}/{len(plan)} séquences enregistrées. Analyse : "
          f"python scripts/{script} {csv_path.relative_to(PROJECT_ROOT)}")


def record_session(*, cam, tracker, cfg, plan, participant: str, protocol: int,
                   hands: list[str], seconds: float, countdown_s: float, dataset_dir: Path,
                   pause_ms: float = HAND_CHANGE_MS, display=show_image,
                   now: datetime | None = None) -> tuple[Path, dict]:
    """Enregistre toutes les séquences de `plan` ; renvoie (chemin du CSV, métadonnées).

    `cam` : caméra ouverte (`info` et `frames()`) ; `tracker` : suivi de main (`detect`).
    Séparé de main() pour être testé avec une fausse caméra et un faux suivi
    (tests/test_record_gestures.py).
    """
    aspect = cam.info.width / cam.info.height
    metadata = build_metadata(cfg, cam.info.summary())
    metadata["dataset"] = {
        "participant": participant,
        "protocol_version": protocol,
        "hands": hands if protocol in (5, 6) else ["right"],
        "seconds": seconds,
        "countdown_s": countdown_s,
        "metronome": "un PINCE ! par seconde dans les séquences à métronome ; un "
                     "aller-retour toutes les 2 s pour va_et_vient_gauche",
        "aspect": aspect,
        "landmarks": "x,y,z relatifs au poignet, unités homogènes (x et z multipliés par "
                     "aspect), divisés par la taille de main 2D",
        "sequences": [],
        "completed": [],
    }
    for _, seq in plan:
        metadata["dataset"]["sequences"].append(
            {"label": seq.label, "instructions": " ".join(seq.instructions), "cue": seq.cue}
        )

    dataset_dir.mkdir(parents=True, exist_ok=True)
    if now is None:
        now = datetime.now()
    stem = now.strftime("%Y-%m-%d_%H-%M-%S")
    csv_path = dataset_dir / f"{stem}.csv"
    json_path = dataset_dir / f"{stem}.json"
    print(f"Enregistrement dans {csv_path}")
    write_json(json_path, metadata)  # tout de suite, au cas où le script s'arrête en route

    frames = cam.frames()
    total = len(plan)
    with open(csv_path, "w", encoding="utf-8", newline="", buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(dataset_columns())
        previous_side = None
        for number, (side, seq) in enumerate(plan, start=1):
            if side is not None and previous_side is not None and side != previous_side:
                # Pause pour changer de main (rien n'est enregistré pendant la pause).
                pause = Sequence("changement_de_main",
                                 (f"CHANGE DE MAIN : main {HAND_NAMES[side]}",
                                  "L'autre main hors du champ."))
                if not run_phase(frames=frames, tracker=tracker, cfg=cfg, aspect=aspect,
                                 sequence=pause, number=number, total=total,
                                 duration_ms=pause_ms, writer=None, display=display):
                    break
            previous_side = side
            if not run_phase(frames=frames, tracker=tracker, cfg=cfg, aspect=aspect,
                             sequence=seq, number=number, total=total,
                             duration_ms=countdown_s * 1000, writer=None, display=display):
                break
            if not run_phase(frames=frames, tracker=tracker, cfg=cfg, aspect=aspect,
                             sequence=seq, number=number, total=total,
                             duration_ms=seconds * 1000, writer=writer, display=display):
                break
            metadata["dataset"]["completed"].append(seq.label)
            print(f"  {number}/{total} {seq.label} : terminé")

    # Réécrit à la fin pour y noter les séquences réellement terminées.
    write_json(json_path, metadata)
    return csv_path, metadata


if __name__ == "__main__":
    main()
