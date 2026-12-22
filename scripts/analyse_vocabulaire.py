"""Analyse d'un enregistrement du protocole v5 : vocabulaire à trois pincements.

Usage (venv activé, depuis la racine du projet) :

    python scripts/analyse_vocabulaire.py data/datasets/AAAA-MM-JJ_HH-MM-SS.csv [autres.csv]
    python scripts/analyse_vocabulaire.py --config config/gestures.yaml data/datasets/*.csv

Affiche, pour régler middle_enter / middle_far / index_far / min_middle_closing_speed /
three_finger_guard (config/gestures.yaml) :
1. les distances et la vitesse de fermeture du majeur AU CONTACT, et les seuils proposés
   (marge P5 / P95 et Youden), en 2D et en 3D ;
2. la part des pincements à trois doigts et des poings acceptés par chaque garde anti-poing ;
3. la matrice de confusion des trois gestes (main droite / gauche, centre / gauche), par rejeu
   de la vraie machine à états, avec la configuration actuelle puis 8 variantes.
La logique est dans src/airdesk/vocabulary_analysis.py (testée).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from airdesk.config import load_config
from airdesk.gesture_analysis import read_dataset
from airdesk.vocabulary_analysis import (
    GESTURE_COLUMNS,
    apply_variant,
    confusion_matrix,
    contact_groups,
    guard_rates,
    parse_label,
    propose_contact_thresholds,
    variants,
)


def fmt_proposal(name: str, proposal, positive: str, negative: str) -> str:
    if proposal is None:
        return f"  {name} : données manquantes ({positive} / {negative})"
    return (f"  {name} : {positive} P5 {proposal.p5_positives:.2f} (n={proposal.n_positives})"
            f" | {negative} P95 {proposal.p95_negatives:.2f} (n={proposal.n_negatives})"
            f" | marge {proposal.margin:+.2f} -> milieu {proposal.threshold:.2f}"
            f" | Youden {proposal.youden_threshold:.2f} (J = {proposal.youden_j:.2f})")


def print_confusion(rows, title: str) -> None:
    print(f"\n{title}")
    header = f"  {'attendu':<13} {'main':<7} {'position':<8} {'essais':>6} |"
    for column in GESTURE_COLUMNS:
        header += f" {column:>11}"
    print(header)
    for row in rows:
        line = f"  {row.expected:<13} {row.hand:<7} {row.position:<8} {row.attempts:>6} |"
        for column in GESTURE_COLUMNS:
            line += f" {row.counts.get(column, 0):>11}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse du protocole v5 (trois pincements).")
    parser.add_argument("csv", type=Path, nargs="+", help="jeux de données (record_gestures.py)")
    parser.add_argument("--config", type=Path, default=None, help="fichier YAML de réglages")
    parser.add_argument("--all-variants", action="store_true",
                        help="matrice complète pour chacune des 8 variantes (sinon : résumé)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pinch = cfg.pinch
    samples = []
    for path in args.csv:
        samples += read_dataset(path)
        print(f"Jeu de données : {path}")
    labels = []
    for s in samples:
        if s.label not in labels:
            labels.append(s.label)
    unknown = [label for label in labels if parse_label(label).expected is None]
    print(f"Séquences : {len(labels)}" + (f" (non utilisées : {', '.join(unknown)})"
                                          if unknown else ""))
    window = max(pinch.decide_frames, pinch.min_press_frames)
    print(f"Configuration : enter {pinch.enter}, middle_enter {pinch.middle_enter}, "
          f"middle_far {pinch.middle_far}, index_far {pinch.index_far}, "
          f"min_middle_closing_speed {pinch.min_middle_closing_speed}, decide_frames "
          f"{pinch.decide_frames}, garde {pinch.three_finger_guard}, règle {pinch.rule}")

    # 1. Seuils au contact
    print(f"\n1. AU CONTACT (fenêtre de décision : {window} images)")
    for measure, name in (("ratio", "2D"), ("ratio3d", "3D")):
        groups = contact_groups(samples, pinch.enter, measure, window)
        p = propose_contact_thresholds(groups, measure)
        print(f" Mesure du majeur {name} : contacts index {len(groups.index)} (dont de profil "
              f"{len(groups.index_profile)}), majeur {len(groups.middle)}, trois doigts "
              f"{len(groups.three)}")
        print(fmt_proposal("pouce-majeur (middle_enter < seuil < middle_far)",
                           p.middle_boundary, "index", "trois doigts"))
        print(fmt_proposal("pouce-index (index_far)", p.index_boundary, "majeur",
                           "trois doigts"))
        print(fmt_proposal("fermeture du majeur (min_middle_closing_speed)", p.middle_closing,
                           "majeur + trois doigts", "index"))
        print(fmt_proposal("  idem contre les index de PROFIL (droite->gauche, gauche->droite)",
                           p.middle_closing_profile, "majeur + trois doigts", "index profil"))

    # 2. Garde anti-poing des trois doigts
    rates = guard_rates(samples, pinch.enter, cfg.fingers.folded_below,
                        pinch.pinching_min_extension)
    print("\n2. ANTI-POING DES TROIS DOIGTS (images avec pouce-index < enter)")
    print(f"  trois doigts (n={rates.n_three}) acceptés : garde free {rates.three_free:.0%}, "
          f"garde pinching {rates.three_pinching:.0%}")
    print(f"  poings (n={rates.n_fist}) acceptés : garde free {rates.fist_free:.0%}, "
          f"garde pinching {rates.fist_pinching:.0%}")
    print(fmt_proposal("min(ext index, ext majeur) (pinching_min_extension)",
                       rates.pinching_extension, "trois doigts", "poing"))

    # 3. Matrices de confusion
    print_confusion(confusion_matrix(samples, pinch, cfg.fingers),
                    "3. REJEU, configuration actuelle (nombre de gestes émis)")
    closing = pinch.min_middle_closing_speed if pinch.min_middle_closing_speed > 0 else 0.4
    print(f"\n   Variantes (seuils de la configuration, fermeture testée {closing:g}) :")
    for variant in variants(closing):
        variant_pinch = apply_variant(pinch, variant)
        rows = confusion_matrix(samples, variant_pinch, cfg.fingers)
        if args.all_variants:
            print_confusion(rows, f"   {variant.name}")
            continue
        summary = summarize_rows(rows)
        print(f"   {variant.name:<36} {summary}")
    print("\nLecture : un clic gauche de profil qui devient « glisser » est l'erreur la plus "
          "grave ;\nen cas de doute, préférer les seuils qui gardent 0 glisser sur les lignes "
          "« index ».")


def summarize_rows(rows) -> str:
    """Résumé d'une variante : gestes corrects / essais, et erreurs graves."""
    expected_gesture = {"index": "clic", "majeur": "clic droit", "trois doigts": "glisser"}
    good = 0
    attempts = 0
    index_to_drag = 0
    false_on_negatives = 0
    for row in rows:
        if row.expected in expected_gesture:
            good += row.counts.get(expected_gesture[row.expected], 0)
            attempts += row.attempts
        if row.expected == "index":
            index_to_drag += row.counts.get("glisser", 0)
        if row.expected == "rien":
            for column in GESTURE_COLUMNS:
                false_on_negatives += row.counts.get(column, 0)
    rate = f"{good}/{attempts}" if attempts else "-"
    return (f"bons gestes {rate:>9} | index -> glisser {index_to_drag:>3} | "
            f"gestes sur négatifs {false_on_negatives:>3}")


if __name__ == "__main__":
    main()
