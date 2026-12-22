"""Machine à états d'engagement et des trois pincements.

Elle répond au problème du « Midas touch » (Jacob, 1991) : la main bouge tout le temps,
donc rien ne doit se déclencher tant que l'utilisateur ne l'a pas clairement demandé.

    VEILLE ──(main ouverte maintenue hold_ms, dans la zone)──▶ ACTIF
    ACTIF ──(contact pouce-index ou pouce-majeur accepté, dans la zone)──▶ DÉCISION
    DÉCISION ──(index seul)──▶ PINCEMENT      + clic gauche au point du contact
    DÉCISION ──(majeur seul)──▶ PINCEMENT     + clic droit au point du contact
    DÉCISION ──(index + majeur)──▶ GLISSER    + bouton enfoncé au point du contact
    PINCEMENT (index) ──(tenu long_press_ms)──▶ PINCEMENT  + double-clic (une fois)
    PINCEMENT ──(doigts ouverts)──▶ ACTIF
    GLISSER ──(pouce-index ouvert)──▶ ACTIF   + bouton relâché
    n'importe quel état ──(main perdue > lost_timeout_ms)──▶ VEILLE (+ relâché si glisser)
    n'importe quel état ──(main sous la zone > rest_ms)──▶ VEILLE   (+ relâché si glisser)
    ACTIF ──(posture deux doigts stable enter_frames images)──▶ DÉFILEMENT
    DÉFILEMENT ──(posture quittée exit_grace_ms, ou pouce au contact)──▶ ACTIF

Défilement (2026-12-22, voir interpretation/scroll.py) : index et majeur tendus, pouce loin.
Défilement façon pavé tactile : le contenu suit le déplacement de la main. Le curseur suit
TOUJOURS la main (scroll.freeze_cursor false). Option freeze_cursor true : curseur figé,
puis écart absorbé ou saut à la sortie.

Vocabulaire (2026-12-22) : le geste est reconnu par les doigts qui touchent le pouce, plus
par la durée ni le déplacement. Le curseur n'est JAMAIS gelé : il suit la main à chaque
image. Les clics sont complets (appui + relâchement) et « épinglés » au point du contact :
l'actionneur y place le curseur, clique, puis le curseur revient sur la main dans la même
image (MoveTo forcé). Le bouton n'est tenu que pendant un glisser à trois doigts.

Cette classe ne connaît ni la caméra, ni la souris : elle reçoit des mesures et renvoie
des événements. C'est ce qui permet de la tester sans webcam (voir tests/).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from airdesk.config import (
    EngagementConfig,
    FingersConfig,
    PinchConfig,
    PointerConfig,
    ScrollConfig,
)
from airdesk.interpretation.features import HandFeatures
from airdesk.interpretation.pinch_rules import (
    AMBIGUOUS,
    BLOCK_CLOSING,
    FREE_FINGERS,
    GESTURE_INDEX,
    GESTURE_MIDDLE,
    GESTURE_THREE,
    PINCHING_FINGERS,
    ClosingSpeed,
    ContactThresholds,
    PinchHysteresis,
    RuleThresholds,
    classify_contact,
    decide_gesture,
    middle_measure,
    pinch_measure,
)
from airdesk.interpretation.pointing import below_zone, in_zone, zone_to_screen
from airdesk.interpretation.scroll import (
    ScrollTracker,
    absorb_offset,
    clamp_offset,
    scroll_posture,
)


class State(Enum):
    IDLE = "veille"
    ACTIVE = "actif"
    DECIDING = "decision"  # contact vu, geste pas encore décidé
    HOLDING = "pincement"  # clic émis, doigts encore fermés
    DRAGGING = "glisser"
    SCROLLING = "defilement"


# Libellés des gestes reconnus (fenêtre de debug, colonne gesture du log).
LABEL_CLICK = "clic"
LABEL_DOUBLE = "double-clic"
LABEL_RIGHT = "clic droit"
LABEL_DRAG = "glisser"


@dataclass(frozen=True)
class Move:
    """Déplacement relatif du curseur, en unités normalisées de l'image."""

    dx: float
    dy: float


@dataclass(frozen=True)
class MoveTo:
    """Position absolue du curseur, en fractions de l'écran (0 à 1) : pointage absolu."""

    u: float
    v: float


@dataclass(frozen=True)
class Click:
    """Clic complet à la position actuelle du curseur (pointage relatif)."""

    button: str = "left"  # "left" ou "right"
    count: int = 1  # 2 = double-clic


@dataclass(frozen=True)
class ClickAt:
    """Clic complet en un point « épinglé » (fractions de l'écran) : le point du contact, ou
    celui du 1er clic d'un double-clic. L'actionneur y place le curseur puis clique."""

    u: float
    v: float
    button: str = "left"
    count: int = 1


@dataclass(frozen=True)
class Press:
    button: str = "left"


@dataclass(frozen=True)
class Release:
    button: str = "left"


@dataclass(frozen=True)
class PressAt:
    """Bouton enfoncé au point du contact (début d'un glisser, pointage absolu)."""

    u: float
    v: float


@dataclass(frozen=True)
class Scroll:
    """Défilement, en crans de molette (fractions permises : molette haute résolution).
    dy > 0 = molette vers le haut ; dx > 0 = défilement vers la droite."""

    dx: float
    dy: float


@dataclass(frozen=True)
class KeyPress:
    """Pression (appui + relâchement) d'une flèche du clavier : "left", "right", "up" ou
    "down". Défilement par flèches (scroll.horizontal_output / vertical_output "arrows")."""

    key: str


Event = Move | MoveTo | Click | ClickAt | Press | Release | PressAt | Scroll | KeyPress


class GestureStateMachine:
    """Machine à états d'engagement et des trois pincements.

    Deux détecteurs de pincement (PinchHysteresis, pinch_rules.py) : un sur la mesure
    pouce-index (`pinch.measure`), un sur la mesure pouce-majeur (`pinch.middle_measure`).
    Chacun applique la règle anti-poing (`pinch.rule`) avec les doigts libres du geste
    supposé, la vitesse de fermeture (règle F), max_contact_speed, et gère sa sortie
    (hystérésis, délai, relâchement rapide, relâchement relatif).

    Pointage : `pointer.mode` "absolute" émet MoveTo (zone de l'image -> écran entier),
    "relative" émet Move. En relatif, la machine ne connaît pas la position du curseur :
    Click / Press simples, sans épinglage ni double-clic aimanté.
    """

    def __init__(
        self,
        engagement: EngagementConfig,
        pinch: PinchConfig,
        fingers: FingersConfig | None = None,
        pointer: PointerConfig | None = None,
        system_double_click_ms: float = 500,
        scroll: ScrollConfig | None = None,
    ):
        """`system_double_click_ms` : délai de double-clic du SYSTÈME (GetDoubleClickTime
        sous Windows, 500 ms à défaut), lu une fois par app.py au démarrage. Il décide du
        nombre de clics du double-clic par appui long (voir _update_long_press).
        `scroll` : réglages du défilement à deux doigts (défaut : ScrollConfig())."""
        if scroll is None:
            scroll = ScrollConfig()
        if fingers is None:
            fingers = FingersConfig()
        if pointer is None:
            pointer = PointerConfig(mode="relative")
        if pinch.three_finger_guard not in ("free", "pinching"):
            raise ValueError(f"three_finger_guard inconnu : '{pinch.three_finger_guard}'. "
                             "Choix : free, pinching.")
        if pinch.drag_release_grace_ms < 0:
            raise ValueError("drag_release_grace_ms doit être positif ou nul "
                             f"(reçu : {pinch.drag_release_grace_ms}).")
        self.engagement = engagement
        self.pinch = pinch
        self.system_double_click_ms = system_double_click_ms
        self.pointer = pointer
        self.scroll = scroll
        self.state = State.IDLE
        # Défilement : images de posture d'affilée, suivi du point, début d'une sortie,
        # écart curseur - main (fractions d'écran) et dernière position de la main à l'écran.
        self._scroll_tracker = ScrollTracker(scroll)
        self._posture_frames = 0
        self._scroll_exit_ms: float | None = None
        self._last_scroll_exit_ms: float | None = None  # dernière sortie (débrayage)
        # Pincement commencé pendant post_exit_block_ms et pas encore relâché.
        self._held_since_scroll = False
        self._offset = (0.0, 0.0)
        self._prev_hand_target: tuple[float, float] | None = None
        self._contact_offset = (0.0, 0.0)  # écart au moment du contact (clics épinglés)
        # Lus par l'interface et le log : posture (raison du refus ou "oui"), crans émis à
        # cette image, axe verrouillé ("v", "h" ou "").
        self.scroll_posture = ""
        self.scroll_dx = 0.0
        self.scroll_dy = 0.0
        self.scroll_key = ""  # flèches envoyées à cette image (« right », « right+right »...)
        self.scroll_axis = ""
        index_thresholds = RuleThresholds(
            enter=pinch.enter,
            min_index_extension=pinch.min_index_extension,
            folded_below=fingers.folded_below,
            min_index_extension_3d=pinch.min_index_extension_3d,
            folded_below_3d=fingers.folded_below_3d,
            require_palm_facing=pinch.require_palm_facing,
            min_palm_width=pinch.min_palm_width,
            min_closing_speed=pinch.min_closing_speed,
            min_closing_speed_3d=pinch.min_closing_speed_3d,
            max_contact_speed=pinch.max_contact_speed,
            closing_grace_ms=pinch.closing_grace_ms,
            pinching_min_extension=pinch.pinching_min_extension,
        )
        # Le détecteur du majeur a ses propres seuils d'entrée / sortie, sans exemption de
        # 2e tape (pas de double-clic droit).
        middle_thresholds = RuleThresholds(
            enter=pinch.middle_enter,
            min_index_extension=pinch.min_index_extension,
            folded_below=fingers.folded_below,
            min_index_extension_3d=pinch.min_index_extension_3d,
            folded_below_3d=fingers.folded_below_3d,
            require_palm_facing=pinch.require_palm_facing,
            min_palm_width=pinch.min_palm_width,
            min_closing_speed=pinch.min_closing_speed,
            min_closing_speed_3d=pinch.min_closing_speed_3d,
            max_contact_speed=pinch.max_contact_speed,
            closing_grace_ms=0.0,
            pinching_min_extension=pinch.pinching_min_extension,
        )
        self._index_pinch = PinchHysteresis(
            pinch.rule, index_thresholds, pinch.exit, pinch.release_grace_ms,
            pinch.exit_on_fold, pinch.release_cancel_margin, pinch.release_fast_margin,
            pinch.release_rise, pinch.drag_release_grace_ms,
        )
        self._middle_pinch = PinchHysteresis(
            pinch.rule, middle_thresholds, pinch.middle_exit, pinch.release_grace_ms,
            pinch.exit_on_fold, pinch.release_cancel_margin, pinch.release_fast_margin,
            0.0,
        )
        self._contact_thresholds = ContactThresholds(
            enter=pinch.enter, middle_enter=pinch.middle_enter,
            middle_far=pinch.middle_far, index_far=pinch.index_far,
        )
        # Vitesses de fermeture (règle F, condition du majeur, colonnes du log).
        # Celles de l'index sont calculées sur pinch_ratio / pinch_ratio_3d (comme avant),
        # celle du majeur sur la mesure du majeur choisie.
        self._closing = ClosingSpeed()
        self._closing_3d = ClosingSpeed()
        self._closing_middle = ClosingSpeed()
        self.closing_speed: float | None = None
        self.closing_speed_3d: float | None = None
        self.closing_speed_middle: float | None = None
        # Pourquoi un pincement ne peut pas commencer à cette image (colonne entry_block du
        # log) : "veille", "hors_zone", "pincement_en_cours", "defilement",
        # "apres_defilement" (post_exit_block_ms), ou la raison de la règle ("ratio",
        # "autres_doigts", "fermeture"...) ; "" si l'entrée est possible.
        self.entry_block = ""
        self._arm_start_ms: float | None = None
        self._last_seen_ms: float | None = None
        self._prev_pointer: tuple[float, float] | None = None
        self._last_target: tuple[float, float] | None = None  # dernier MoveTo émis
        self._below_since_ms: float | None = None  # depuis quand la main est sous la zone
        # Contact en cours : instant, point de pointage, images depuis le contact, vitesse de
        # fermeture du majeur quand son contact a été accepté (condition du majeur).
        self._contact_ms = 0.0
        self._contact_frames = 0
        self._anchor: tuple[float, float] | None = None
        self._middle_contact_closing: float | None = None
        self._waited = False  # la décision a dû attendre (cas ambigu)
        self._double_done = False  # double-clic par appui long déjà émis pour ce pincement
        # Clic gauche émis au contact de ce pincement : instant, et s'il était aimanté (2e clic
        # d'un double-clic par deux tapes). Sert au double-clic par appui long.
        self._click_ms = 0.0
        self._click_snapped = False
        self._held_finger = ""  # doigt dont on attend l'ouverture : "index", "middle", ""
        # Clics épinglés (pointage absolu) : point de l'écran du clic ou de l'appui en cours.
        self._pin: tuple[float, float] | None = None
        # Dernier clic gauche, pour aimanter le clic suivant (double-clic par deux tapes) :
        # instant du clic, point épinglé, point de pointage au contact.
        self._last_click_ms: float | None = None
        self._last_click_pin: tuple[float, float] | None = None
        self._last_click_anchor: tuple[float, float] | None = None
        # Point de pointage du dernier clic gauche, pour l'exemption de fermeture de la 2e tape
        # (voir _is_second_tap_candidate). None après un glisser, un clic droit, un double-clic.
        self._grace_anchor: tuple[float, float] | None = None
        self.second_tap_candidate = False
        self._snapped = False  # le clic en cours est aimanté sur le clic précédent
        # Lus par l'interface et le log :
        # - gesture : geste reconnu pour le pincement en cours ("" sinon) ;
        # - gesture_event : geste émis À CETTE IMAGE ("" sinon) ;
        # - hold_progress : remplissage de l'anneau d'appui long (0 à 1) ;
        # - decision_ms : délai contact -> geste, sur l'image de la décision ;
        # - ambiguous : la décision a attendu (cas ambigu), sur l'image de la décision ;
        # - contact_point : point de pointage du contact en cours (anneau), ou None ;
        # - event_contact_ms : instant du contact, sur l'image où le geste est émis ;
        # - pin_kind : "click", "click_snap", "double", "right", "press" ou "".
        self.gesture = ""
        self.gesture_event = ""
        self.hold_progress = 0.0
        self.decision_ms: float | None = None
        self.ambiguous = False
        self.contact_point: tuple[float, float] | None = None
        self.event_contact_ms: float | None = None
        self.pin_kind = ""

    # --- Image par image ----------------------------------------------------------------------

    def update(
        self,
        t_ms: float,
        features: HandFeatures | None,
        pointer: tuple[float, float] | None,
        wrist_speed: float | None = None,
        scroll_point: tuple[float, float] | None = None,
        scroll_size: float | None = None,
    ) -> list[Event]:
        """Fait avancer la machine d'une image. `features` et `pointer` valent None sans main.

        `wrist_speed` : vitesse du poignet (tailles de main / s), pour la condition facultative
        `max_contact_speed` (None = inconnue, pas de refus).
        `scroll_point` / `scroll_size` : point suivi pour le défilement (milieu des bouts de
        l'index et du majeur, filtré) et taille de main, en unités homogènes. À défaut : le
        point de pointage et features.hand_size."""
        events: list[Event] = []
        self.scroll_dx = 0.0
        self.scroll_dy = 0.0
        self.scroll_key = ""
        self.gesture_event = ""
        self.decision_ms = None
        self.ambiguous = False
        self.event_contact_ms = None
        self.pin_kind = ""

        # --- Pas de main visible ---
        if features is None or pointer is None:
            self._arm_start_ms = None
            self._prev_pointer = None
            self._reset_closing()
            self.entry_block = ""
            lost_for = 0.0
            if self._last_seen_ms is not None:
                lost_for = t_ms - self._last_seen_ms
            if self.state != State.IDLE and lost_for > self.engagement.lost_timeout_ms:
                self._go_idle(events)
            return events

        self._last_seen_ms = t_ms
        self.closing_speed = self._closing.update(t_ms, features.pinch_ratio)
        self.closing_speed_3d = self._closing_3d.update(t_ms, features.pinch_ratio_3d)
        middle_value = middle_measure(features, self.pinch.middle_measure)
        self.closing_speed_middle = self._closing_middle.update(t_ms, middle_value)

        zone = self.pointer.zone
        inside = in_zone(pointer[0], pointer[1], zone)

        # --- Veille : on attend une main ouverte maintenue (dans la zone, si demandé) ---
        if self.state == State.IDLE:
            self.entry_block = "veille"
            arming = features.open_palm
            if self.engagement.activate_in_zone and not inside:
                arming = False  # main ouverte posée en bas, hors zone : ce n'est pas un appel
            if arming:
                if self._arm_start_ms is None:
                    self._arm_start_ms = t_ms
                elif t_ms - self._arm_start_ms >= self.engagement.hold_ms:
                    self._activate(pointer)
            else:
                self._arm_start_ms = None
            return events

        # --- Main baissée sous la zone pendant rest_ms : retour en veille ---
        # Pas pendant un défilement : un trait vers le bas finit souvent en bas de l'image
        # (log 2026-12-22_17-46-38 : veille 60 ms après la sortie, le délai avait couru
        # pendant le trait). Le compteur repart de zéro à la sortie.
        lowered = below_zone(pointer[1], zone) and self.state != State.SCROLLING
        if self.engagement.rest_ms > 0 and lowered:
            if self._below_since_ms is None:
                self._below_since_ms = t_ms
            elif t_ms - self._below_since_ms >= self.engagement.rest_ms:
                self._go_idle(events)
                self.entry_block = "veille"
                return events
        else:
            self._below_since_ms = None

        # --- 1) Le geste ---
        index_value = pinch_measure(features, self.pinch.measure)
        if scroll_point is None:
            scroll_point = pointer
        if scroll_size is None:
            scroll_size = features.hand_size
        block = scroll_posture(features, self.closing_speed, self.scroll)
        self.scroll_posture = block or "oui"
        if self.state == State.SCROLLING:
            if self._update_scrolling(t_ms, features, block, index_value, middle_value,
                                      scroll_point, scroll_size, events):
                if not self.scroll.freeze_cursor:
                    self._move_cursor(pointer, events)  # le curseur suit toujours la main
                return events
            self._leave_scroll(t_ms, pointer)
        elif self.state == State.ACTIVE and self._scroll_entry(t_ms, block, inside,
                                                               scroll_point, wrist_speed):
            if not self.scroll.freeze_cursor:
                self._move_cursor(pointer, events)
            return events
        elif self.state == State.ACTIVE:
            self._update_active(t_ms, features, pointer, wrist_speed, inside, index_value,
                                middle_value, events)
        elif self.state == State.DECIDING:
            self._update_deciding(t_ms, features, pointer, wrist_speed, index_value,
                                  middle_value, events)
        elif self.state == State.HOLDING:
            self._update_holding(t_ms, features, wrist_speed, index_value, middle_value,
                                 events)
        elif self.state == State.DRAGGING:
            self._update_dragging(t_ms, features, wrist_speed, index_value, events)

        # --- 2) Le curseur suit la main, toujours (aucun gel) ---
        self._move_cursor(pointer, events)
        return events

    def take_over(self, t_ms: float) -> list[Event]:
        """Une autre main prend le contrôle (main dominante qui revient, voir
        hand_selection.py) : on relâche un glisser en cours, on oublie le contact et la série
        de clics, et on reste ACTIF (la nouvelle main a fait le geste d'activation)."""
        events: list[Event] = []
        if self.state == State.DRAGGING:
            events.append(Release())
        self.state = State.ACTIVE
        self._reset_pinch()
        self._reset_closing()
        self._prev_pointer = None  # pas de saut relatif entre les deux mains
        self._below_since_ms = None
        self._arm_start_ms = None
        self._posture_frames = 0
        self._offset = (0.0, 0.0)  # nouvelle main : le curseur la rejoint
        self._prev_hand_target = None
        self.scroll_axis = ""
        return events

    # --- Défilement ------------------------------------------------------------------------------

    def _scroll_entry(self, t_ms, block, inside, scroll_point, wrist_speed) -> bool:
        """ACTIF : posture deux doigts stable `enter_frames` images, dans la zone, aucun
        pincement en cours, poignet lent -> DÉFILEMENT. Renvoie True à l'image d'entrée.

        Vitesse (2026-12-22, protocole v6) : en pointage rapide main ouverte, l'annulaire et
        l'auriculaire se replient à moitié et la posture passe ; le poignet y va à 3,7-3,9
        tailles de main / s, contre 0,4-0,8 en défilement lent. Il faut donc
        wrist_speed <= max_entry_speed à CHAQUE image comptée (vitesse inconnue : pas de
        refus). Sauf pendant clutch_window_ms après une sortie de défilement : le débrayage
        (on lâche, on revient vite, on reprend) doit rester possible."""
        too_fast = False
        if self.scroll.max_entry_speed > 0 and wrist_speed is not None \
                and wrist_speed > self.scroll.max_entry_speed:
            clutching = (self._last_scroll_exit_ms is not None and
                         t_ms - self._last_scroll_exit_ms <= self.scroll.clutch_window_ms)
            too_fast = not clutching
        if block is not None or too_fast or not self.scroll.enabled or not inside \
                or self._index_pinch.pinched or self._middle_pinch.pinched:
            self._posture_frames = 0
            if block is None and too_fast:
                self.scroll_posture = "mouvement"  # posture vue, mais poignet trop rapide
            return False
        self._posture_frames += 1
        if self._posture_frames < self.scroll.enter_frames:
            return False
        self.state = State.SCROLLING
        self._posture_frames = 0
        self._scroll_exit_ms = None
        self._scroll_tracker.start(scroll_point)  # nouvel ancrage : aucun saut
        self._offset = (0.0, 0.0)  # écart remis à zéro à chaque entrée
        self.entry_block = "defilement"
        return True

    def _update_scrolling(self, t_ms, features, block, index_value, middle_value,
                          scroll_point, scroll_size, events) -> bool:
        """DÉFILEMENT : émet Scroll tant que la posture tient. Renvoie False quand on sort.

        - pouce au contact de l'index ou du majeur : sortie IMMÉDIATE (le contact sera traité
          normalement à l'image suivante, avec toutes ses règles) ;
        - posture quittée : sortie après `exit_grace_ms` ; pendant ce délai rien n'est émis
          (la main revient peut-être en arrière), et si la posture revient, on reprend
          d'un nouvel ancrage, en gardant l'axe (ScrollTracker.resume).
        """
        self.entry_block = "defilement"
        if index_value < self.pinch.enter or middle_value < self.pinch.middle_enter:
            return False
        if block is not None:
            if self._scroll_exit_ms is None:
                self._scroll_exit_ms = t_ms
            return t_ms - self._scroll_exit_ms < self.scroll.exit_grace_ms
        if self._scroll_exit_ms is not None:
            self._scroll_exit_ms = None
            self._scroll_tracker.resume(scroll_point)
            return True
        dx, dy = self._scroll_tracker.update(scroll_point, scroll_size)
        self.scroll_axis = self._scroll_tracker.axis or ""
        if dx != 0 or dy != 0:
            events.append(Scroll(dx, dy))
            self.scroll_dx = dx
            self.scroll_dy = dy
        for key in self._scroll_tracker.keys:  # axe réglé sur les flèches du clavier
            events.append(KeyPress(key))
        self.scroll_key = "+".join(self._scroll_tracker.keys)
        return True

    def _blocked_after_scroll(self, t_ms, index_value, middle_value) -> bool:
        """Aucun nouveau pincement pendant `post_exit_block_ms` après une sortie de
        défilement (log 2026-12-22_17-46-38 : 4 glisser sur 5 démarraient 77 à 266 ms après
        la sortie ; en relâchant la posture après un trait vers le bas, les doigts se
        replient vers le pouce, pouce-majeur 0,11 à 0,26 : un faux pincement à trois doigts).

        Un pincement commencé pendant ce délai et encore tenu après ne déclenche rien tant
        qu'il n'a pas été relâché (doigts au-dessus des seuils de sortie) : pas de glisser
        différé."""
        if self._last_scroll_exit_ms is None or self.scroll.post_exit_block_ms <= 0:
            return False
        touching = index_value < self.pinch.enter or middle_value < self.pinch.middle_enter
        if t_ms - self._last_scroll_exit_ms < self.scroll.post_exit_block_ms:
            if touching:
                self._held_since_scroll = True
            return True
        if self._held_since_scroll:
            released = index_value >= self.pinch.exit and middle_value >= self.pinch.middle_exit
            if not released:
                return True
            self._held_since_scroll = False
        return False

    def _leave_scroll(self, t_ms, pointer) -> None:
        """Sortie du défilement : retour en ACTIF. Par défaut (freeze_cursor false) le curseur
        a suivi la main tout du long : aucun écart. Curseur figé (freeze_cursor true), en
        pointage absolu : l'écart entre le curseur figé et la main est gardé (mode absorb)
        puis résorbé par _move_cursor, ou annulé (jump)."""
        self.state = State.ACTIVE
        self._last_scroll_exit_ms = t_ms  # débrayage et blocage des pincements après
        self._held_since_scroll = False
        self._below_since_ms = None  # « main baissée » : repart de zéro à la sortie
        self.scroll_axis = ""
        self._posture_frames = 0
        self._scroll_exit_ms = None
        self._prev_pointer = pointer  # pointage relatif : pas de saut
        self._index_pinch.reset_contact()
        self._middle_pinch.reset()
        if not self.scroll.freeze_cursor:
            return  # le curseur a suivi la main : aucun écart n'est jamais créé
        if self.pointer.mode != "absolute" or self._last_target is None:
            return
        hand = zone_to_screen(pointer[0], pointer[1], self.pointer.zone)
        self._prev_hand_target = hand
        if self.scroll.exit_cursor == "jump":
            self._offset = (0.0, 0.0)
            return
        offset = (self._last_target[0] - hand[0], self._last_target[1] - hand[1])
        self._offset = clamp_offset(hand, offset)

    # --- États --------------------------------------------------------------------------------

    def _update_active(self, t_ms, features, pointer, wrist_speed, inside, index_value,
                       middle_value, events) -> None:
        """ACTIF : un contact accepté (par l'un des deux détecteurs) ouvre la décision."""
        self.hold_progress = 0.0
        if self._blocked_after_scroll(t_ms, index_value, middle_value):
            self.entry_block = "apres_defilement"
            return
        # Hors zone, un pincement ne peut pas COMMENCER (main baissée, au repos).
        may_start = inside or not self.pinch.only_in_zone
        self.second_tap_candidate = self._is_second_tap_candidate(pointer, features,
                                                                  wrist_speed)
        if not may_start:
            self.entry_block = "hors_zone"
            return
        hypothesis = classify_contact(index_value, middle_value, self._contact_thresholds)
        index_event = self._update_index(t_ms, features, wrist_speed, index_value, hypothesis)
        middle_event = self._update_middle(t_ms, features, wrist_speed, middle_value,
                                           hypothesis)
        self.entry_block = self._index_pinch.last_block or ""
        if hypothesis == GESTURE_MIDDLE:
            self.entry_block = self._middle_pinch.last_block or ""
        if index_event != "start" and middle_event != "start":
            return
        # Contact accepté : on mémorise l'instant et le point, puis on décide (peut-être dès
        # cette image si min_press_frames vaut 1).
        self.state = State.DECIDING
        self._contact_ms = t_ms
        self._contact_frames = 1
        self._anchor = pointer
        self._contact_offset = self._offset
        self.contact_point = pointer
        self._waited = False
        self._double_done = False
        self._try_decide(t_ms, features, index_value, middle_value, events)

    def _update_deciding(self, t_ms, features, pointer, wrist_speed, index_value,
                         middle_value, events) -> None:
        """DÉCISION : on continue de suivre les deux doigts jusqu'à ce que le geste soit sûr."""
        self.entry_block = "pincement_en_cours"
        hypothesis = classify_contact(index_value, middle_value, self._contact_thresholds)
        self._update_index(t_ms, features, wrist_speed, index_value, hypothesis)
        self._update_middle(t_ms, features, wrist_speed, middle_value, hypothesis)
        if not self._index_pinch.pinched and not self._middle_pinch.pinched:
            # Contact perdu avant la décision (glitch du suivi, effleurement) : rien.
            self._back_to_active()
            return
        self._contact_frames += 1
        self._try_decide(t_ms, features, index_value, middle_value, events)

    def _update_holding(self, t_ms, features, wrist_speed, index_value, middle_value,
                        events) -> None:
        """PINCEMENT : clic déjà émis ; double-clic si l'index est tenu ; fin à l'ouverture."""
        self.entry_block = "pincement_en_cours"
        if self._held_finger == "middle":
            ended = self._middle_pinch.update(
                t_ms, middle_value, features.finger_extensions, features.finger_extensions_3d,
                features.palm_width, self.closing_speed_middle, None, wrist_speed,
            ) == "end"
        elif self._held_finger == "index":
            # Relâchement relatif autorisé : il sépare deux tapes rapides fusionnées.
            ended = self._index_pinch.update(
                t_ms, index_value, features.finger_extensions, features.finger_extensions_3d,
                features.palm_width, self.closing_speed, self.closing_speed_3d, wrist_speed,
                True,
            ) == "end"
        else:
            # Contact refusé à la décision : on attend que les deux doigts soient ouverts.
            self._update_index(t_ms, features, wrist_speed, index_value, GESTURE_INDEX)
            self._update_middle(t_ms, features, wrist_speed, middle_value, GESTURE_MIDDLE)
            ended = not self._index_pinch.pinched and not self._middle_pinch.pinched
        if ended:
            self._back_to_active()
            return
        if self.gesture in (LABEL_CLICK, LABEL_DOUBLE):
            self._update_long_press(t_ms, events)

    def _update_dragging(self, t_ms, features, wrist_speed, index_value, events) -> None:
        """GLISSER : le bouton reste enfoncé jusqu'à l'ouverture du pouce-index, tenue
        `drag_release_grace_ms` sans interruption (ni relâchement rapide, ni relâchement
        relatif : voir PinchHysteresis). Le majeur ne sert qu'au démarrage : s'il s'écarte en
        route, le glisser continue."""
        self.entry_block = "pincement_en_cours"
        event = self._index_pinch.update(
            t_ms, index_value, features.finger_extensions, features.finger_extensions_3d,
            features.palm_width, self.closing_speed, self.closing_speed_3d, wrist_speed,
            dragging=True,
        )
        if event == "end":
            events.append(Release())
            self._back_to_active()

    # --- Décision et émission des gestes -------------------------------------------------------

    def _try_decide(self, t_ms, features, index_value, middle_value, events) -> None:
        middle_closing_ok = True
        if self.pinch.min_middle_closing_speed > 0:
            speed = self._middle_contact_closing
            middle_closing_ok = (speed is not None
                                 and speed >= self.pinch.min_middle_closing_speed)
        gesture = decide_gesture(
            self._index_pinch.pinched, self._middle_pinch.pinched, index_value, middle_value,
            middle_closing_ok, self._contact_frames, self.pinch.min_press_frames,
            max(self.pinch.decide_frames, self.pinch.min_press_frames),
            self._contact_thresholds,
        )
        if gesture == AMBIGUOUS:
            if self._contact_frames >= self.pinch.min_press_frames:
                self._waited = True  # on attend au-delà de l'anti-glitch : cas ambigu
            return
        self.decision_ms = t_ms - self._contact_ms
        self.ambiguous = self._waited
        self.event_contact_ms = self._contact_ms
        if gesture == GESTURE_INDEX:
            self._emit_left_click(t_ms, features, events)
        elif gesture == GESTURE_MIDDLE:
            self._emit_right_click(events)
        elif gesture == GESTURE_THREE:
            self._start_drag(events)
        else:
            # Ni index, ni majeur valable (majeur seul qui ne s'est pas fermé, par ex.) : on
            # ignore ce pincement jusqu'à l'ouverture des doigts.
            self.state = State.HOLDING
            self._held_finger = ""
            self.gesture = ""
            self.event_contact_ms = None

    def _emit_left_click(self, t_ms, features, events) -> None:
        self.state = State.HOLDING
        self._held_finger = "index"
        self._middle_pinch.reset()  # le majeur n'a plus de rôle dans ce pincement
        self.gesture = LABEL_CLICK
        self.gesture_event = LABEL_CLICK
        self._click_ms = t_ms
        self._click_snapped = False
        if self.pointer.mode != "absolute":
            events.append(Click("left", 1))
            return
        self._pin = self._pin_point(t_ms, features)
        self._click_snapped = self._snapped
        events.append(ClickAt(self._pin[0], self._pin[1], "left", 1))
        self.pin_kind = "click_snap" if self._snapped else "click"
        # Mémorisé pour aimanter le clic suivant (double-clic par deux tapes).
        self._last_click_ms = t_ms
        self._last_click_pin = self._pin
        self._last_click_anchor = self._anchor
        self._grace_anchor = self._anchor

    def _emit_right_click(self, events) -> None:
        self.state = State.HOLDING
        self._held_finger = "middle"
        self._forget_click_series()
        self._index_pinch.reset_contact()
        self.gesture = LABEL_RIGHT
        self.gesture_event = LABEL_RIGHT
        if self.pointer.mode != "absolute":
            events.append(Click("right", 1))
            return
        self._pin = self._screen_point(self._anchor)
        events.append(ClickAt(self._pin[0], self._pin[1], "right", 1))
        self.pin_kind = "right"

    def _start_drag(self, events) -> None:
        self.state = State.DRAGGING
        self._held_finger = "index"
        self._forget_click_series()
        self._middle_pinch.reset()
        self.gesture = LABEL_DRAG
        self.gesture_event = LABEL_DRAG
        if self.pointer.mode != "absolute":
            events.append(Press())
            return
        self._pin = self._screen_point(self._anchor)
        events.append(PressAt(self._pin[0], self._pin[1]))
        self.pin_kind = "press"

    def _update_long_press(self, t_ms, events) -> None:
        """Pincement pouce-index tenu : l'anneau se remplit ; à long_press_ms, double-clic au
        point du clic, une seule fois par pincement.

        Un clic a DÉJÀ été envoyé au contact. Windows compte les clics rapprochés (moins de
        son délai de double-clic, au même point) : clic, clic = double-clic ; un 3e = triple
        (une ligne ou un paragraphe sélectionné dans un éditeur). Donc :
        - moins de `system_double_click_ms` depuis le clic du contact : UN seul clic, qui
          complète le double-clic avec celui du contact ;
        - sinon (le clic du contact est « oublié » par Windows) : DEUX clics.
        Si le clic du contact était déjà le 2e d'un double-clic par deux tapes (aimanté),
        le double-clic est déjà fait : on n'envoie rien (sinon triple-clic).
        """
        if self._double_done:
            self.hold_progress = 1.0
            return
        held = t_ms - self._contact_ms
        long_press = self.pinch.long_press_ms
        if long_press <= 0:
            self.hold_progress = 0.0
            return
        self.hold_progress = min(1.0, held / long_press)
        if held < long_press:
            return
        self._double_done = True
        self.hold_progress = 1.0
        # Pas d'aimant ni d'exemption après : la tape suivante ne doit pas faire un triple-clic.
        self._forget_click_series()
        if self._click_snapped:
            return  # double-clic déjà fait par deux tapes
        self.gesture = LABEL_DOUBLE
        self.gesture_event = LABEL_DOUBLE
        self.event_contact_ms = self._contact_ms
        self.decision_ms = held
        count = 2
        if t_ms - self._click_ms < self.system_double_click_ms:
            count = 1  # complète le double-clic commencé par le clic du contact
        if self.pointer.mode != "absolute":
            events.append(Click("left", count))
            return
        events.append(ClickAt(self._pin[0], self._pin[1], "left", count))
        self.pin_kind = "double" if count == 2 else "double_complete"

    # --- Détecteurs -----------------------------------------------------------------------------

    def _update_index(self, t_ms, features, wrist_speed, index_value, hypothesis):
        """Détecteur pouce-index. Doigts libres de la règle anti-poing : ceux du geste supposé
        (trois doigts : annulaire et auriculaire ; sinon majeur, annulaire, auriculaire)."""
        free, pinching = self._guard_fingers(GESTURE_INDEX, hypothesis)
        return self._index_pinch.update(
            t_ms, index_value, features.finger_extensions, features.finger_extensions_3d,
            features.palm_width, self.closing_speed, self.closing_speed_3d, wrist_speed,
            False, self.second_tap_candidate, free, pinching,
        )

    def _update_middle(self, t_ms, features, wrist_speed, middle_value, hypothesis):
        """Détecteur pouce-majeur (règle F sur la vitesse de fermeture du majeur)."""
        free, pinching = self._guard_fingers(GESTURE_MIDDLE, hypothesis)
        was_pinched = self._middle_pinch.pinched
        if not was_pinched and self.pinch.min_middle_closing_speed > 0 \
                and middle_value < self.pinch.middle_enter:
            # Condition du majeur, AVANT d'accepter son contact : il doit se rapprocher du
            # pouce. Main de profil, le majeur paraît collé au pouce sans bouger : ce n'est pas
            # un contact (sinon il bloquerait les clics de l'index jusqu'à son ouverture).
            speed = self.closing_speed_middle
            if speed is None or speed < self.pinch.min_middle_closing_speed:
                self._middle_pinch.last_block = BLOCK_CLOSING
                return None
        event = self._middle_pinch.update(
            t_ms, middle_value, features.finger_extensions, features.finger_extensions_3d,
            features.palm_width, self.closing_speed_middle, None, wrist_speed,
            False, False, free, pinching,
        )
        if event == "start" and not was_pinched:
            # Condition du majeur (min_middle_closing_speed) : jugée AU CONTACT du majeur.
            self._middle_contact_closing = self.closing_speed_middle
        return event

    def _guard_fingers(self, finger: str, hypothesis: str | None):
        """(doigts libres, doigts qui pincent ou None) pour la règle anti-poing du détecteur
        `finger`, selon le geste supposé à cette image."""
        if hypothesis == GESTURE_THREE:
            if self.pinch.three_finger_guard == "pinching":
                return FREE_FINGERS[GESTURE_THREE], PINCHING_FINGERS[GESTURE_THREE]
            return FREE_FINGERS[GESTURE_THREE], None
        return FREE_FINGERS[finger], None

    # --- Curseur --------------------------------------------------------------------------------

    def _move_cursor(self, pointer, events) -> None:
        """Le curseur suit la main à chaque image. Après un événement épinglé (clic au point du
        contact), un MoveTo vers la main est forcé : le curseur revient aussitôt sur la main."""
        if self.pointer.mode == "absolute":
            target = self._displayed_target(pointer)
            pinned = False
            for event in events:
                if isinstance(event, (ClickAt, PressAt)):
                    pinned = True
            if pinned or target != self._last_target:
                events.append(MoveTo(target[0], target[1]))
                self._last_target = target
        elif self._prev_pointer is not None:
            dx = pointer[0] - self._prev_pointer[0]
            dy = pointer[1] - self._prev_pointer[1]
            if dx != 0 or dy != 0:
                events.append(Move(dx, dy))
        self._prev_pointer = pointer

    def _displayed_target(self, pointer) -> tuple[float, float]:
        """Position du curseur à l'écran : la main, plus l'écart laissé par la sortie d'un
        défilement (mode absorb), résorbé par le mouvement de la main et gardé dans l'écran."""
        hand = zone_to_screen(pointer[0], pointer[1], self.pointer.zone)
        if self._offset != (0.0, 0.0) and self._prev_hand_target is not None:
            move = (hand[0] - self._prev_hand_target[0], hand[1] - self._prev_hand_target[1])
            self._offset = absorb_offset(self._offset, move, self.scroll.absorb_ratio)
            self._offset = clamp_offset(hand, self._offset)
        self._prev_hand_target = hand
        return (hand[0] + self._offset[0], hand[1] + self._offset[1])

    def _screen_point(self, position) -> tuple[float, float]:
        """Point de l'écran d'un clic épinglé : la position AFFICHÉE du curseur au contact
        (main + écart), pas celle de la main seule."""
        u, v = zone_to_screen(position[0], position[1], self.pointer.zone)
        return (u + self._contact_offset[0], v + self._contact_offset[1])

    # --- Double-clic aimanté ---------------------------------------------------------------------

    def _pin_point(self, t_ms: float, features) -> tuple[float, float]:
        """Point de l'écran du clic gauche : le point du contact, ou, pour le 2e clic d'un
        double-clic par deux tapes, les coordonnées exactes du 1er clic.

        Windows ne reconnaît un double-clic que si les deux clics tombent à ±2 pixels
        (SM_CXDOUBLECLK = 4) et à moins du délai de double-clic du système. Entre deux tapes,
        la main se déplace de 1 à 21 px (logs du 2026-11-24 et du 2026-11-25). Le 2e clic est
        donc « aimanté » sur le 1er s'il arrive à moins de `double_click_ms` du clic précédent
        ET à moins de `double_click_snap` tailles de main de son point de contact."""
        own = self._screen_point(self._anchor)
        self._snapped = False
        if self._last_click_ms is None or self.pinch.double_click_snap <= 0:
            return own
        if t_ms - self._last_click_ms > self.pinch.double_click_ms:
            return own
        size = features.hand_size if features.hand_size > 1e-6 else 1e-6
        dx = self._anchor[0] - self._last_click_anchor[0]
        dy = self._anchor[1] - self._last_click_anchor[1]
        if (dx * dx + dy * dy) ** 0.5 / size > self.pinch.double_click_snap:
            return own
        self._snapped = True
        self._anchor = self._last_click_anchor  # la série garde le point du 1er clic
        return self._last_click_pin

    def _is_second_tap_candidate(self, pointer, features, wrist_speed) -> bool:
        """Ce contact peut-il être la 2e tape d'un double-clic ? (exemption de fermeture de la
        règle F, voir PinchHysteresis). Il faut, après un clic gauche :
        - la main à moins de `double_click_snap` tailles de main du point de ce clic ;
        - un poignet lent : vitesse connue et < `closing_grace_max_speed`.
        Logs réels : 26 vraies 2es tapes à 1-22 px du clic, poignet 0,08 à 0,68 ; contacts
        exemptés à tort en traversant l'écran (log 17-54-53) à 203-333 px, poignet 1,84 à
        4,43. Le délai (closing_grace_ms) est vérifié par PinchHysteresis."""
        if self._grace_anchor is None or self.pinch.double_click_snap <= 0:
            return False
        if wrist_speed is None or wrist_speed >= self.pinch.closing_grace_max_speed:
            return False
        size = features.hand_size if features.hand_size > 1e-6 else 1e-6
        dx = pointer[0] - self._grace_anchor[0]
        dy = pointer[1] - self._grace_anchor[1]
        return (dx * dx + dy * dy) ** 0.5 / size <= self.pinch.double_click_snap

    # --- Remises à zéro --------------------------------------------------------------------------

    def _activate(self, pointer) -> None:
        self.state = State.ACTIVE
        self._arm_start_ms = None
        self._below_since_ms = None
        self._prev_pointer = pointer  # pas de saut du curseur à l'activation
        self._reset_pinch()

    def _go_idle(self, events) -> None:
        """Retour en veille (main perdue ou baissée) : on ne laisse pas le bouton enfoncé."""
        if self.state == State.DRAGGING:
            events.append(Release())
        self.state = State.IDLE
        self._below_since_ms = None
        self._arm_start_ms = None
        self._reset_pinch()
        self._forget_click_series()  # une série de clics ne survit pas à la veille
        self._offset = (0.0, 0.0)  # écart remis à zéro en veille
        self._prev_hand_target = None
        self._posture_frames = 0
        self.scroll_axis = ""

    def _back_to_active(self) -> None:
        """Fin d'un pincement : retour en ACTIF. Le détecteur de l'index garde l'instant de
        sa fin (exemption de la 2e tape) ; celui du majeur repart de zéro."""
        self.state = State.ACTIVE
        self._held_finger = ""
        self.gesture = ""
        self.hold_progress = 0.0
        self.contact_point = None
        self._middle_contact_closing = None
        if self._index_pinch.pinched:
            self._index_pinch.reset_contact()
        self._middle_pinch.reset()

    def _reset_pinch(self) -> None:
        self._index_pinch.reset()
        self._middle_pinch.reset()
        self._held_finger = ""
        self.gesture = ""
        self.hold_progress = 0.0
        self.contact_point = None
        self._middle_contact_closing = None

    def _reset_closing(self) -> None:
        self._closing.reset()
        self._closing_3d.reset()
        self._closing_middle.reset()
        self.closing_speed = None
        self.closing_speed_3d = None
        self.closing_speed_middle = None

    def _forget_click_series(self) -> None:
        """Plus d'aimant de double-clic ni d'exemption de 2e tape pour le contact suivant."""
        self._last_click_ms = None
        self._grace_anchor = None
