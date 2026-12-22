"""Rôle de chaque main visible : main pilote, main d'appoint, reprise par la main dominante.

Les deux mains n'ont pas le même rôle. Dans le modèle de la « chaîne cinématique » de
Guiard (1987), la main dominante agit avec précision (ici : pointer, cliquer) et la main non
dominante sert de référence ou d'appoint. Règles (2026-12-22) :

- la main **dominante** (`hand.preferred`, ou `--hand`) pilote dès qu'elle est visible : en
  veille, c'est toujours elle qui est observée pour le geste d'activation ;
- l'**autre main** ne peut piloter que si la dominante est ABSENTE, et seulement après avoir
  fait elle-même le geste d'activation (main ouverte dans la zone, comme d'habitude) ;
- pendant que l'autre main pilote, si la dominante revient ET fait le geste d'activation
  (ouverte dans la zone pendant `hold_ms`), elle reprend la main (`takeover`). Une main
  dominante simplement posée dans le champ ne coupe pas l'autre main (choix du 2026-12-22) ;
- **main d'appoint** : une autre main visible pendant que la pilote est active (sans effet
  pour l'instant, structure prête pour de futurs gestes à deux mains).

Une fois actif, la main pilote est suivie par continuité : la main du même côté dont le
poignet est le plus proche de sa position précédente, en tailles de main ; au-delà de
`max_jump`, la main pilote est absente (la machine repasse en veille après lost_timeout_ms).

Avant le 2026-12-22, l'autre main ne pilotait JAMAIS : la main pilote sortait du champ et
l'autre main, ouverte au repos 300 ms, suffisait à reprendre le contrôle. C'est maintenant
voulu mais encadré : seulement dominante absente, et avec le geste d'activation complet.

Référence : Guiard, Y. (1987). Asymmetric division of labor in human skilled bimanual
action: The kinematic chain as a model. Journal of Motor Behavior, 19(4), 486-517.

Logique pure : reçoit des descriptions de mains, renvoie des indices. Testable sans webcam.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HandCandidate:
    wrist: tuple[float, float]  # poignet en unités homogènes (x multiplié par l'aspect)
    hand_size: float  # taille de main dans les mêmes unités
    side: str  # "right" / "left" (côté de l'utilisateur)
    open_palm: bool  # fait le geste d'activation
    in_zone: bool = True  # point de pointage dans la zone d'interaction


@dataclass(frozen=True)
class Selection:
    pilot: int | None  # indice de la main pilote, ou None (aucune main ne pilote)
    support: int | None  # indice de la main d'appoint (seulement main pilote active)
    # La main dominante vient de reprendre le contrôle à l'autre main (geste d'activation
    # fait pendant que l'autre pilotait) : app.py prévient la machine (take_over).
    takeover: bool = False


class HandSelector:
    def __init__(self, preferred: str = "right", max_jump: float = 1.5,
                 takeover_hold_ms: float = 300):
        if preferred not in ("right", "left", "any"):
            raise ValueError(f"hand.preferred inconnu : '{preferred}'. Choix : right, left, any.")
        self.preferred = preferred
        self.max_jump = max_jump
        self.takeover_hold_ms = takeover_hold_ms  # = engagement.hold_ms dans app.py
        self._last_wrist: tuple[float, float] | None = None
        self.pilot_side: str | None = None  # côté de la main qui pilote (ou est observée)
        self._takeover_start_ms: float | None = None

    def select(self, candidates: list[HandCandidate], idle: bool, t_ms: float = 0.0) -> Selection:
        """Rôles des mains visibles.

        `idle` : la machine à états est en veille. Hors veille, la main pilote est
        verrouillée : on la suit par continuité. Si elle reste perdue plus de
        lost_timeout_ms, la machine repasse en veille, ce qui libère le verrou.
        `t_ms` : horodatage de l'image (minuterie de reprise par la main dominante).
        """
        takeover = False
        if idle:
            pilot = self._choose_pilot(candidates)
            self._takeover_start_ms = None
        else:
            pilot = self._follow(candidates)
            dominant = self._dominant_takeover(candidates, t_ms)
            if dominant is not None:
                pilot = dominant
                takeover = True
        support = None
        if not idle and pilot is not None:
            support = self._choose_support(candidates, pilot)
        if pilot is not None:
            self._last_wrist = candidates[pilot].wrist
            self.pilot_side = candidates[pilot].side
        elif idle:
            self.pilot_side = None
        return Selection(pilot, support, takeover)

    def is_dominant(self, candidate: HandCandidate) -> bool:
        return self.preferred == "any" or candidate.side == self.preferred

    def backup_piloting(self) -> bool:
        """Vrai si la main observée ou qui pilote n'est PAS la main dominante."""
        return self.preferred != "any" and self.pilot_side is not None \
            and self.pilot_side != self.preferred

    def _largest(self, indexes: list[int], candidates: list[HandCandidate]) -> int:
        best = indexes[0]
        for i in indexes[1:]:
            if candidates[i].hand_size > candidates[best].hand_size:
                best = i
        return best

    def _best_of(self, indexes: list[int], candidates: list[HandCandidate]) -> int | None:
        """Parmi `indexes` : une main ouverte de préférence, sinon la plus grande."""
        open_hands = []
        for i in indexes:
            if candidates[i].open_palm:
                open_hands.append(i)
        if open_hands:
            return self._largest(open_hands, candidates)
        if indexes:
            return self._largest(indexes, candidates)
        return None

    def _choose_pilot(self, candidates: list[HandCandidate]) -> int | None:
        """En veille : la main dominante si elle est visible, sinon l'autre main."""
        if self.preferred == "any":
            return self._best_of(list(range(len(candidates))), candidates)
        dominant = []
        others = []
        for i in range(len(candidates)):
            if candidates[i].side == self.preferred:
                dominant.append(i)
            else:
                others.append(i)
        if dominant:
            return self._best_of(dominant, candidates)
        return self._best_of(others, candidates)

    def _follow(self, candidates: list[HandCandidate]) -> int | None:
        """Actif : la main du même côté que la pilote, la plus proche de sa position."""
        if self._last_wrist is None or self.pilot_side is None:
            return self._choose_pilot(candidates)
        best = None
        best_jump = math.inf
        for i in range(len(candidates)):
            c = candidates[i]
            if self.preferred != "any" and c.side != self.pilot_side:
                continue  # l'autre main ne remplace jamais la pilote par continuité
            size = c.hand_size if c.hand_size > 1e-6 else 1e-6
            jump = math.dist(c.wrist, self._last_wrist) / size
            if jump < best_jump:
                best = i
                best_jump = jump
        if best is None or best_jump > self.max_jump:
            return None
        return best

    def _dominant_takeover(self, candidates: list[HandCandidate], t_ms: float) -> int | None:
        """L'autre main pilote : la main dominante reprend-elle le contrôle à cette image ?
        Il faut qu'elle soit ouverte dans la zone pendant `takeover_hold_ms`."""
        if not self.backup_piloting():
            self._takeover_start_ms = None
            return None
        calling = []
        for i in range(len(candidates)):
            c = candidates[i]
            if c.side == self.preferred and c.open_palm and c.in_zone:
                calling.append(i)
        if not calling:
            self._takeover_start_ms = None
            return None
        if self._takeover_start_ms is None:
            self._takeover_start_ms = t_ms
            return None
        if t_ms - self._takeover_start_ms < self.takeover_hold_ms:
            return None
        self._takeover_start_ms = None
        return self._largest(calling, candidates)

    def _choose_support(self, candidates: list[HandCandidate], pilot: int) -> int | None:
        others = []
        for i in range(len(candidates)):
            if i != pilot:
                others.append(i)
        if not others:
            return None
        return self._largest(others, candidates)


class TrackerModePolicy:
    """Nombre de mains à demander à MediaPipe pour l'image suivante (1 ou 2).

    Chercher 2 mains coûte cher : MediaPipe relance la détection de paume à chaque image
    (19 ms contre 9 avec une main suivie ; log 2026-11-24_18-43-22). Mais en mode 1 main,
    MediaPipe ne renvoie qu'UNE main, souvent celle qu'il suivait déjà : si ce n'est pas la
    main pilote, la main pilote devient invisible.

    Bug constaté le 2026-12-22 (log 16-07-43, 47 125 et 63 016 ms) : après la reprise par la
    main droite, les deux mains restaient dans le champ ; le suivi repassait en mode 1 main,
    MediaPipe renvoyait la gauche (refusée), 3 images sans main pilote, retour en mode
    2 mains, la droite retrouvée, mode 1 main... Cycle régulier pendant 10 s : à l'écran,
    ça clignote. Règles depuis :

    - mode 2 mains dès qu'une raison existe, sans attendre :
      * une main NON pilote a été vue à l'image précédente (en mode 1 main : MediaPipe suit
        la mauvaise main ; en mode 2 mains : deux mains dans le champ) ;
      * l'autre main pilote ou est observée (dominante absente) : pour voir revenir la
        dominante ;
      * une fois actif, `search_after_lost_frames` images d'affilée sans main pilote ;
      * `track_support` : toujours ;
    - retour en mode 1 main seulement après `two_hands_hold_ms` SANS voir de deuxième main,
      et au plus une fois par `two_hands_hold_ms` (pas d'oscillation 1 <-> 2 plus rapide).
      Le passage en mode 2 mains, lui, n'attend jamais : c'est le sens sûr (il ne coûte que
      du temps de calcul) ;
    - `preferred: any` : toute main est pilote, une autre main n'est pas une raison.

    Conséquence assumée : deux mains durablement dans le champ = mode 2 mains (≈ 10 ms de
    plus par image), plutôt qu'une main pilote qui disparaît.
    """

    def __init__(self, preferred: str = "right", track_support: bool = False,
                 two_hands_hold_ms: float = 1000, search_after_lost_frames: int = 3):
        self.preferred = preferred
        self.track_support = track_support
        self.two_hands_hold_ms = two_hands_hold_ms
        self.search_after_lost_frames = search_after_lost_frames
        self._lost_frames = 0  # images d'affilée sans main pilote
        self._mode = 1  # mode demandé à l'image précédente
        self._switch_ms: float | None = None  # instant de la dernière bascule de mode
        self._other_seen_ms: float | None = None  # dernière fois qu'une 2e main a été vue

    def hands_to_search(self, t_ms: float, idle: bool, pilot_found: bool,
                        other_hand_seen: bool, backup_pilot: bool = False) -> int:
        """`pilot_found` (main pilote trouvée), `other_hand_seen` (une main non pilote
        détectée) et `backup_pilot` (l'autre main pilote, voir HandSelector.backup_piloting)
        décrivent l'image PRÉCÉDENTE."""
        if pilot_found:
            self._lost_frames = 0
        else:
            self._lost_frames += 1
        if other_hand_seen and self.preferred != "any":
            self._other_seen_ms = t_ms
        mode = self._choose_mode(t_ms, idle, other_hand_seen, backup_pilot)
        if mode != self._mode:
            self._switch_ms = t_ms
            self._mode = mode
        return mode

    def _choose_mode(self, t_ms, idle, other_hand_seen, backup_pilot) -> int:
        if self.track_support or backup_pilot:
            return 2
        if other_hand_seen and self.preferred != "any":
            return 2  # la main pilote peut être cachée par l'autre en mode 1 main
        if not idle and self._lost_frames >= self.search_after_lost_frames:
            return 2
        if self._mode == 1:
            return 1
        # En mode 2 mains sans raison d'y rester : retour en 1 main seulement après
        # two_hands_hold_ms sans deuxième main, et pas plus d'une bascule par two_hands_hold_ms.
        other_recent = (self._other_seen_ms is not None
                        and t_ms - self._other_seen_ms < self.two_hands_hold_ms)
        if other_recent:
            return 2
        if self._switch_ms is not None and t_ms - self._switch_ms < self.two_hands_hold_ms:
            return 2
        return 1
