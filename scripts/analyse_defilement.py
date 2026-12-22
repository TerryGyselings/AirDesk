"""Analyse d'un enregistrement du protocole v6 : défilement à deux doigts.

Usage (venv activé, depuis la racine du projet) :

    python scripts/analyse_defilement.py data/datasets/AAAA-MM-JJ_HH-MM-SS.csv [autres.csv]

Affiche, pour régler la section `scroll` de config/gestures.yaml :
1. la séparation de la posture deux doigts contre chaque négatif, descripteur par
   descripteur (marge P5 / P95 et Youden) ;
2. le rejeu de la VRAIE machine à états sur chaque séquence : épisodes de défilement, crans
   sur le bon axe et dans le bon sens (selon le métronome), crans inattendus (débrayages,
   négatifs), faux clics / glisser, délai entre l'entrée en posture et le premier cran.
La logique est dans src/airdesk/scroll_analysis.py (testée).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from airdesk.config import load_config
from airdesk.log_analysis import mean_and_p95
from airdesk.scroll_analysis import (
    MIXED_SEQUENCES,
    NEGATIVE_SEQUENCES,
    POSITIVE_SEQUENCES,
    base_label,
    posture_separations,
    read_scroll_dataset,
    replay_all,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse du protocole v6 (défilement).")
    parser.add_argument("csv", type=Path, nargs="+", help="jeux de données (record_gestures.py)")
    parser.add_argument("--config", type=Path, default=None, help="fichier YAML de réglages")
    args = parser.parse_args()

    cfg = load_config(args.config)
    samples = []
    for path in args.csv:
        samples += read_scroll_dataset(path)
        print(f"Jeu de données : {path}")
    sc = cfg.scroll
    print(f"Réglages scroll : doigts >= {sc.min_finger_extension}, autres < "
          f"{sc.max_folded_extension}, pouce >= {sc.min_thumb_distance}, fermeture du pouce "
          f"<= {sc.max_thumb_closing_speed}, écart <= {sc.max_index_middle_gap}, "
          f"enter_frames {sc.enter_frames}, exit_grace_ms {sc.exit_grace_ms}, axis_lock "
          f"{sc.axis_lock_distance}, dead_zone {sc.dead_zone}, gain {sc.gain}")

    print("\n1. SÉPARATION DE LA POSTURE (défilements continus contre chaque négatif)")
    for sep in posture_separations(samples):
        p = sep.proposal
        if p is None:
            print(f"  {sep.descriptor:<36} vs {sep.negative:<20} : données manquantes")
            continue
        sense = ">=" if sep.positive_is_high else "<"
        print(f"  {sep.descriptor:<36} vs {sep.negative:<20} : marge {p.margin:+.2f}, "
              f"seuil proposé {sense} {sep.threshold():.2f} (Youden J = {p.youden_j:.2f})")

    print("\n2. REJEU DE LA MACHINE")
    print(f"  {'séquence':<42} {'épis.':>5} {'bon axe':>8} {'bon sens':>9} {'inattendus':>10} "
          f"{'gestes':>7}")
    delays = []
    false_scroll = 0.0
    false_gestures = 0
    for r in replay_all(samples, cfg.pinch, cfg.fingers, cfg.scroll):
        base, _ = base_label(r.label)
        axis_total = r.correct_axis + r.wrong_axis
        axis = f"{r.correct_axis}/{axis_total}" if axis_total else "-"
        direction_total = r.correct_direction + r.wrong_direction
        direction = f"{100 * r.correct_direction / direction_total:.0f} %" \
            if direction_total else "-"
        print(f"  {r.label:<42} {r.episodes:>5} {axis:>8} {direction:>9} "
              f"{r.unexpected:>10.1f} {len(r.gestures):>7}")
        if base in POSITIVE_SEQUENCES or base in MIXED_SEQUENCES:
            delays += r.first_notch_delays
        if base in NEGATIVE_SEQUENCES:
            false_scroll += r.unexpected
            if base != "trois_doigts_glisser":
                false_gestures += len(r.gestures)
    if delays:
        mean, p95 = mean_and_p95(delays)
        print(f"\n  Entrée en posture -> premier cran : moyenne {mean:.0f} ms, P95 {p95:.0f} ms "
              f"(enter_frames + axis_lock_distance {sc.axis_lock_distance}) ; si c'est trop "
              "lent : axis_lock_distance 0,10.")
    print(f"  Crans émis sur les négatifs : {false_scroll:.1f} ; gestes sur les négatifs "
          f"(hors glisser voulu) : {false_gestures}")
    print("  Débrayages : la colonne « inattendus » compte les crans émis pendant le retour "
          "(saut) ; elle doit rester proche de 0.")


if __name__ == "__main__":
    main()
