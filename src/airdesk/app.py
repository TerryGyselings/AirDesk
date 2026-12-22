"""Boucle principale : relie les cinq couches.

    webcam -> mains (MediaPipe) -> choix de la main -> filtre 1€ -> machine à états -> souris
                                                                        \\-> fenêtre de debug
                                                                        \\-> journal (--log)
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import cv2

from airdesk.actuator import create_actuator, detect_screen
from airdesk.actuator.system import resolve_double_click_ms
from airdesk.capture import Camera
from airdesk.config import apply_cli_overrides, apply_hand_override, load_config
from airdesk.interpretation import GestureStateMachine, State, compute_features
from airdesk.interpretation.features import (
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    WRIST,
    distance_2d,
    wrist_speed,
)
from airdesk.interpretation.hand_selection import (
    HandCandidate,
    HandSelector,
    TrackerModePolicy,
)
from airdesk.interpretation.pointing import in_zone, zone_to_screen
from airdesk.interpretation.state_machine import ClickAt, PressAt
from airdesk.perception import HandTracker, PointFilter
from airdesk.session_log import SessionLog, build_metadata
from airdesk.ui import draw_debug

WINDOW_NAME = "AirDesk - debug (q ou Echap pour quitter)"
SLOW_CAMERA_FPS = 25
GESTURE_LABEL_MS = 800  # durée d'affichage du geste reconnu dans la fenêtre de debug


def warn_if_slow_camera(fps: float) -> None:
    """Prévient si la caméra est lente : souvent le manque de lumière (pose plus longue)."""
    if fps < SLOW_CAMERA_FPS:
        print(f"  ATTENTION : la caméra ne donne que {fps:.1f} images/s (< {SLOW_CAMERA_FPS}). "
              "Peu de lumière ? Éclairer la pièce : la webcam allonge son temps de pose quand "
              "il fait sombre, et le curseur devient moins fluide.")


def pin_offset_px(events, cursor, actuator) -> float | None:
    """Écart en pixels entre la main (position réelle, `cursor`) et le point épinglé d'un
    ClickAt / PressAt de l'image : ce que l'épinglage « corrige ». None sans événement
    épinglé."""
    if cursor is None:
        return None
    for event in events:
        if isinstance(event, (ClickAt, PressAt)):
            x, y = actuator.to_pixels(event.u, event.v)
            return math.hypot(cursor[0] - x, cursor[1] - y)
    return None


def hand_candidate(hand, features, aspect: float, pointer_landmark: int, zone) -> HandCandidate:
    """Ce dont le sélecteur de main a besoin, en unités homogènes (x multiplié par l'aspect).
    `in_zone` : le point de pointage (non filtré) de cette main est dans la zone d'interaction
    (geste d'activation de la main dominante qui reprend le contrôle)."""
    wx, wy, _ = hand.landmarks[WRIST]
    mx, my, _ = hand.landmarks[MIDDLE_MCP]
    size = distance_2d((wx * aspect, wy, 0.0), (mx * aspect, my, 0.0))
    px, py, _ = hand.landmarks[pointer_landmark]
    return HandCandidate((wx * aspect, wy), size, hand.side, features.open_palm,
                         in_zone(px, py, zone))


def long_press_message(long_press_ms: float, system_double_click_ms: float) -> str:
    """Ligne affichée au démarrage. Le double-clic par appui long suit le clic envoyé au
    contact : sous le délai de double-clic du système, un seul clic le complète ; au-delà,
    deux clics (voir GestureStateMachine._update_long_press)."""
    if long_press_ms <= 0:
        return "Double-clic par appui long : désactivé"
    if long_press_ms < system_double_click_ms:
        detail = "1 clic de complément après celui du contact"
    else:
        detail = "2 clics après celui du contact"
    return (f"Double-clic par appui long : {long_press_ms:g} ms (délai de double-clic du "
            f"système : {system_double_click_ms:g} ms -> {detail})")


SIDE_NAMES = {"right": "droite", "left": "gauche", "any": "n'importe laquelle"}


OUTPUT_NAMES = {"wheel": "molette", "arrows": "flèches"}


def scroll_message(scroll) -> str:
    """« Défilement à deux doigts : vertical molette, horizontal flèches »."""
    return (f"Défilement à deux doigts : vertical {OUTPUT_NAMES[scroll.vertical_output]}, "
            f"horizontal {OUTPUT_NAMES[scroll.horizontal_output]}")


def scroll_point_raw(hand, aspect: float) -> tuple[float, float]:
    """Point suivi pour le défilement : milieu des bouts de l'index et du majeur, en unités
    homogènes (x multiplié par l'aspect, comme y), avant filtrage."""
    ix, iy, _ = hand.landmarks[INDEX_TIP]
    mx, my, _ = hand.landmarks[MIDDLE_TIP]
    return ((ix + mx) / 2 * aspect, (iy + my) / 2)


def run(
    camera_index: int | None = None,
    config_path: Path | None = None,
    dry_run: bool = False,
    show_preview: bool = True,
    backend: str | None = None,
    width: int | None = None,
    height: int | None = None,
    log: bool = False,
    hand_side: str | None = None,
) -> None:
    """Lance AirDesk. Les options à None (caméra, `hand_side`) reprennent la valeur des
    fichiers de config."""
    cfg = load_config(config_path)
    # Priorité : ligne de commande > config/local.yaml > défauts.
    camera_cfg = apply_cli_overrides(cfg.camera, camera_index, backend, width, height)
    hand_cfg = apply_hand_override(cfg.hand, hand_side)
    cfg = replace(cfg, camera=camera_cfg, hand=hand_cfg)  # config effective, enregistrée
    print(f"Main dominante : {SIDE_NAMES[hand_cfg.preferred]} (option --hand pour changer).")

    absolute = cfg.pointer.mode == "absolute"
    screen = None
    if absolute:
        screen = detect_screen(cfg.pointer.screen)
        print(f"Pointage absolu sur l'écran {cfg.pointer.screen} : {screen.width}x{screen.height}"
              f" en ({screen.x}, {screen.y})")
    else:
        print("Pointage relatif (comme un pavé tactile).")
    actuator = create_actuator(dry_run, cfg.pointer.pixels_per_frame_width, screen)
    # Délai de double-clic du SYSTÈME, lu une fois ici (la machine à états reste sans
    # dépendance système) : il décide du nombre de clics du double-clic par appui long.
    system_double_click_ms = resolve_double_click_ms("auto")
    # Délai de l'aimant : "auto" = le même. Enregistré tel quel dans le log.
    double_click_ms = system_double_click_ms
    if cfg.pinch.double_click_ms != "auto":
        double_click_ms = resolve_double_click_ms(cfg.pinch.double_click_ms)
    cfg = replace(cfg, pinch=replace(cfg.pinch, double_click_ms=double_click_ms))
    if absolute:
        print(f"Double-clic aimanté : {double_click_ms:g} ms, "
              f"{cfg.pinch.double_click_snap:g} taille de main")
    print(long_press_message(cfg.pinch.long_press_ms, system_double_click_ms))
    if cfg.scroll.enabled:
        cursor = "figé" if cfg.scroll.freeze_cursor else "suit la main"
        print(scroll_message(cfg.scroll) + f" ; curseur {cursor}")
    machine = GestureStateMachine(cfg.engagement, cfg.pinch, cfg.fingers, cfg.pointer,
                                  system_double_click_ms, cfg.scroll)
    selector = HandSelector(cfg.hand.preferred, cfg.hand.max_jump, cfg.engagement.hold_ms)
    filter_cfg = cfg.filter.for_mode(cfg.pointer.mode)
    pointer_filter = PointFilter(filter_cfg.min_cutoff, filter_cfg.beta, filter_cfg.d_cutoff)
    # Second filtre 1€, mêmes réglages : point suivi du défilement (bouts index + majeur).
    scroll_filter = PointFilter(filter_cfg.min_cutoff, filter_cfg.beta, filter_cfg.d_cutoff)
    was_scrolling = False

    fps = 0.0
    last_frame_time = time.perf_counter()
    previous_hand = None  # (timestamp_ms, landmarks) de la main suivie, pour sa vitesse
    tracker_policy = TrackerModePolicy(cfg.hand.preferred, cfg.hand.track_support,
                                       cfg.hand.two_hands_hold_ms,
                                       cfg.hand.search_after_lost_frames)
    pilot_found = False  # main pilote trouvée à l'image précédente
    other_hand_seen = False  # main non pilote vue à l'image précédente
    pilot_side = None  # côté de la main pilote à l'image précédente
    gesture_label = ""  # dernier geste reconnu, affiché un moment dans la fenêtre de debug
    gesture_label_ms = 0.0

    print(f"Ouverture de la caméra {camera_cfg.index} (quelques secondes)...")
    forced_backend = None if camera_cfg.backend == "auto" else camera_cfg.backend
    camera = Camera(camera_cfg.index, camera_cfg.width, camera_cfg.height, backend=forced_backend)
    with camera as cam, HandTracker(max_hands=2) as tracker:
        # Les essais écartés expliquent pourquoi on n'a pas eu le backend ou la résolution
        # demandés (ex. « dshow, 1280x720 : trop lent » puis « 640x480 : ok »).
        for attempt in cam.attempts:
            if not attempt.ok:
                print(f"  essai écarté : {attempt.describe()}")
        info = cam.info
        print(
            f"Caméra {camera_cfg.index} : backend {info.backend.upper()}, "
            f"{info.width}x{info.height} {info.pixel_format}, {info.fps:.1f} images/s mesurées"
        )
        warn_if_slow_camera(info.fps)

        # Sans --log, nullcontext() est un « with » qui ne fait rien et donne None.
        if log:
            metadata = build_metadata(cfg, info.summary())
            if screen is not None:
                metadata["screen"] = {"x": screen.x, "y": screen.y, "width": screen.width,
                                      "height": screen.height}
            session = SessionLog(metadata)
        else:
            session = nullcontext()

        with session as logger:
            if logger is not None:
                print(f"Mesures enregistrées dans {logger.csv_path} (+ réglages dans le .json)")
            print("AirDesk démarré. Montre ta main ouverte face à la caméra pour activer.")
            for frame in cam.frames():
                t_start = time.perf_counter()
                frame_height, frame_width = frame.bgr.shape[:2]
                aspect = frame_width / frame_height

                # 1) Les mains, leurs descripteurs, puis le rôle de chacune.
                # 2 mains à chercher seulement quand c'est utile pour trouver la main pilote
                # (voir TrackerModePolicy) : sinon MediaPipe relance à chaque image la détection
                # de paume, coûteuse (19 ms au lieu de 9).
                idle = machine.state == State.IDLE
                tracker_hands = tracker_policy.hands_to_search(
                    frame.timestamp_ms, idle, pilot_found, other_hand_seen,
                    selector.backup_piloting())
                hands = tracker.detect(frame.rgb, frame.timestamp_ms, tracker_hands)
                all_features = []
                candidates = []
                for hand in hands:
                    f = compute_features(hand.landmarks, cfg.fingers.folded_below,
                                         cfg.fingers.folded_below_3d, aspect=aspect)
                    all_features.append(f)
                    candidates.append(hand_candidate(hand, f, aspect, cfg.pointer.landmark,
                                                     cfg.pointer.zone))
                roles = selector.select(candidates, idle=idle, t_ms=frame.timestamp_ms)
                selected = roles.pilot
                events = []
                if roles.takeover:
                    # La main dominante reprend le contrôle : on relâche un glisser en cours.
                    events += machine.take_over(frame.timestamp_ms)
                side = selector.pilot_side if selected is not None else None
                if side is not None and side != pilot_side:
                    # Changement de main : le filtre et la vitesse ne doivent pas mélanger
                    # les positions des deux mains.
                    pointer_filter.reset()
                    scroll_filter.reset()
                    previous_hand = None
                pilot_side = side
                # Avec le modèle 1 main, MediaPipe peut s'accrocher à l'autre main : le
                # sélecteur la refuse, et TrackerModePolicy fait chercher 2 mains.
                pilot_found = selected is not None
                other_hand_seen = len(hands) > (1 if pilot_found else 0)

                features = None
                pointer = None
                hand = None
                speed = None
                scroll_point = None
                scroll_size = None
                if selected is not None:
                    hand = hands[selected]
                    features = all_features[selected]
                    raw = hand.landmarks[cfg.pointer.landmark]
                    pointer = pointer_filter(raw[0], raw[1], frame.timestamp_ms / 1000.0)
                    sx, sy = scroll_point_raw(hand, aspect)
                    scroll_point = scroll_filter(sx, sy, frame.timestamp_ms / 1000.0)
                    scroll_size = candidates[selected].hand_size  # unités homogènes
                    if previous_hand is not None:
                        dt_s = (frame.timestamp_ms - previous_hand[0]) / 1000.0
                        speed = wrist_speed(hand.landmarks, previous_hand[1], dt_s, aspect)
                    previous_hand = (frame.timestamp_ms, hand.landmarks)
                else:
                    pointer_filter.reset()
                    scroll_filter.reset()
                    previous_hand = None

                # 2) Interprétation puis action.
                events += machine.update(frame.timestamp_ms, features, pointer, speed,
                                         scroll_point, scroll_size)
                scrolling = machine.state == State.SCROLLING
                if was_scrolling and not scrolling:
                    actuator.reset_scroll()  # fin du défilement : on oublie les fractions
                was_scrolling = scrolling
                if machine.gesture_event:
                    gesture_label = machine.gesture_event
                    gesture_label_ms = frame.timestamp_ms
                for event in events:
                    actuator.apply(event)

                processing_ms = (time.perf_counter() - t_start) * 1000.0
                now = time.perf_counter()
                dt = now - last_frame_time
                last_frame_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)  # moyenne glissante, plus lisible

                if logger is not None:
                    wrist = None
                    cursor = None
                    if hand is not None:
                        wrist = (hand.landmarks[WRIST][0], hand.landmarks[WRIST][1])
                        if absolute:
                            u, v = zone_to_screen(pointer[0], pointer[1], cfg.pointer.zone)
                            cursor = actuator.to_pixels(u, v)
                    pin_offset = pin_offset_px(events, cursor, actuator)
                    logger.write_frame(
                        frame.timestamp_ms, features, machine.state.value, events,
                        processing_ms, wrist=wrist, wrist_speed=speed, cursor=cursor,
                        closing_speed=machine.closing_speed,
                        closing_speed_3d=machine.closing_speed_3d,
                        entry_block=machine.entry_block,
                        tracker_hands=tracker_hands,
                        contact_ms=machine.event_contact_ms,
                        pin_kind=machine.pin_kind,
                        pin_offset_px=pin_offset,
                        second_tap=machine.second_tap_candidate,
                        closing_speed_middle=machine.closing_speed_middle,
                        gesture=machine.gesture_event,
                        decision_ms=machine.decision_ms,
                        ambiguous=machine.ambiguous,
                        pilot_side=side,
                        takeover=roles.takeover,
                        scroll_posture=machine.scroll_posture if features is not None else "",
                        scroll_dx=machine.scroll_dx,
                        scroll_dy=machine.scroll_dy,
                        scroll_axis=machine.scroll_axis,
                        scroll_key=machine.scroll_key,
                    )

                if show_preview:
                    # La zone sert aussi en mode relatif (activation, pincement, main baissée).
                    label = ""
                    if frame.timestamp_ms - gesture_label_ms <= GESTURE_LABEL_MS:
                        label = gesture_label
                    image = draw_debug(
                        frame.bgr, hands, selected, features, machine.state, fps,
                        processing_ms, cfg.pointer.zone, support=roles.support,
                        gesture_label=label, hold_progress=machine.hold_progress,
                        contact_point=machine.contact_point, pilot_side=side,
                        dominant_side=cfg.hand.preferred, scroll_axis=machine.scroll_axis,
                        scroll_point=None if scroll_point is None
                        else (scroll_point[0] / aspect, scroll_point[1]),
                    )
                    cv2.imshow(WINDOW_NAME, image)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

    cv2.destroyAllWindows()

