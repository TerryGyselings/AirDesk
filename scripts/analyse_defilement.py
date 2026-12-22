"""Analyse d'un enregistrement du protocole v6 : défilement à deux doigts.

Usage (venv activé, depuis la racine du projet) :

    python scripts/analyse_defilement.py data/datasets/AAAA-MM-JJ_HH-MM-SS.csv [autres.csv]

Affiche, pour régler la section `scroll` de config/gestures.yaml :
1. la séparation de la posture deux doigts contre chaque négatif, descripteur par
   descripteur (marge P5 / P95 et Youden) ;
2. le rejeu de la VRAIE machine à états sur chaque séquence (point suivi filtré par le
   même filtre 1€ que app.py) : épisodes de défilement, crans sur le bon axe, sens par
   rapport à la main et par rapport au métronome (décalé du temps de réaction), crans
   inattendus (débrayages, négatifs), faux clics / glisser, délai entre l'entrée en posture
   et le premier cran (1re entrée de la séquence et entrées suivantes séparées).
La logique est dans src/airdesk/scroll_analysis.py (testée).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from airdesk.config import load_config
from airdesk.log_analysis import mean_and_p95
from airdesk.scroll_analysis import (
    CUE_REACTION_MS,
    MIXED_SEQUENCES,
    NEGATIVE_SEQUENCES,
    POSITIVE_SEQUENCES,
    base_label,
    posture_separations,
    read_scroll_dataset,
    replay_all,
)

ARROW_LETTERS = {"right": "D", "left": "G", "up": "H", "down": "B"}


def arrows_cell(r) -> str:
    """« D7 G1 (sens 88 %) » : flèches par touche, et part dans le sens de la main."""
    if not r.arrows:
        return "-"
    parts = []
    for key in ("right", "left", "up", "down"):
        if key in r.arrows:
            parts.append(f"{ARROW_LETTERS[key]}{r.arrows[key]}")
    text = " ".join(parts)
    text += f" (sens {percent(r.arrow_direction_ok, r.arrow_direction_wrong)})"
    if r.arrows_unexpected:
        text += f", {r.arrows_unexpected} inattendue(s)"
    return text


def percent(ok: float, wrong: float) -> str:
    if ok + wrong == 0:
        return "-"
    return f"{100 * ok / (ok + wrong):.0f} %"


def print_delays(title: str, delays: list[float]) -> None:
    if not delays:
        print(f"  Posture -> premier cran, {title} : aucune mesure")
        return
    mean, p95 = mean_and_p95(delays)
    print(f"  Posture -> premier cran, {title} : n={len(delays)}, moyenne {mean:.0f} ms, "
          f"P95 {p95:.0f} ms")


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
          f"enter_frames {sc.enter_frames}, vitesse d'entrée <= {sc.max_entry_speed} "
          f"(débrayage {sc.clutch_window_ms:g} ms), exit_grace_ms {sc.exit_grace_ms}, "
          f"axis_lock {sc.axis_lock_distance}, relock_ratio {sc.relock_ratio}, dead_zone "
          f"{sc.dead_zone}, gain {sc.gain}")

    print()
    print("1. SÉPARATION DE LA POSTURE (défilements continus contre chaque négatif)")
    for sep in posture_separations(samples):
        p = sep.proposal
        if p is None:
            print(f"  {sep.descriptor:<36} vs {sep.negative:<20} : données manquantes")
            continue
        sense = ">=" if sep.positive_is_high else "<"
        print(f"  {sep.descriptor:<36} vs {sep.negative:<20} : marge {p.margin:+.2f}, "
              f"seuil proposé {sense} {sep.threshold():.2f} (Youden J = {p.youden_j:.2f})")

    print()
    print("2. REJEU DE LA MACHINE (point suivi filtré comme en direct)")
    print(f"  {'séquence':<42} {'épis.':>5} {'bon axe':>11} {'sens/main':>9} "
          f"{'sens/métr.':>10} {'inattendus':>10} {'gestes':>6}  flèches")
    first_delays = []
    later_delays = []
    false_scroll = 0.0
    false_arrows = 0
    false_gestures = 0
    filter_cfg = cfg.filter.for_mode(cfg.pointer.mode)
    for r in replay_all(samples, cfg.pinch, cfg.fingers, cfg.scroll, filter_cfg):
        base, _ = base_label(r.label)
        axis_total = r.correct_axis + r.wrong_axis
        axis = f"{r.correct_axis}/{axis_total}" if axis_total else "-"
        print(f"  {r.label:<42} {r.episodes:>5} {axis:>11} "
              f"{percent(r.hand_direction_ok, r.hand_direction_wrong):>9} "
              f"{percent(r.cue_direction_ok, r.cue_direction_wrong):>10} "
              f"{r.unexpected:>10.1f} {len(r.gestures):>6}  {arrows_cell(r)}")
        if base in POSITIVE_SEQUENCES or base in MIXED_SEQUENCES:
            if r.first_entry_delay is not None:
                first_delays.append(r.first_entry_delay)
            later_delays += r.later_entry_delays
        if base in NEGATIVE_SEQUENCES:
            false_scroll += r.unexpected
            false_arrows += r.arrows_unexpected
            if base != "trois_doigts_glisser":
                false_gestures += len(r.gestures)
    print()
    print("  sens/main : le cran suit-il le déplacement réel de la main sur la même image ;")
    if sc.arrows_per_stroke:
        rhythm = f"une flèche par trait, à {sc.arrow_trigger} taille de main"
    else:
        rhythm = f"une flèche par {sc.arrow_step} taille de main"
    print("  flèches : D droite, G gauche, H haut, B bas ; sens = dans le sens de la main "
          f"(réglage : vertical {sc.vertical_output}, horizontal {sc.horizontal_output}, "
          f"{rhythm}).")
    print(f"  sens/métr. : comparé au métronome décalé de {CUE_REACTION_MS} ms (temps de "
          "réaction) ; inclut les écarts de l'utilisateur à la consigne.")
    print_delays("1re entrée de chaque séquence", first_delays)
    print_delays("entrées suivantes (débrayages, reprises)", later_delays)
    print(f"  Crans émis sur les négatifs : {false_scroll:.1f} ; flèches : {false_arrows} ; "
          f"gestes sur les négatifs "
          f"(hors glisser voulu) : {false_gestures}")
    print("  Débrayages : la colonne « inattendus » compte les crans émis pendant le retour "
          "(saut) ; elle doit rester proche de 0.")


if __name__ == "__main__":
    main()
