"""Chargement des réglages dans des dataclasses typées.

Trois niveaux, du plus faible au plus fort :

1. les valeurs par défaut des dataclasses ci-dessous ;
2. config/gestures.yaml (versionné, commun à toute l'équipe), puis config/local.yaml
   (non versionné, propre à une machine : quelle caméra, quel backend...) ;
3. les options de la ligne de commande (`apply_cli_overrides`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "gestures.yaml"
LOCAL_CONFIG_PATH = PROJECT_ROOT / "config" / "local.yaml"


@dataclass(frozen=True)
class EngagementConfig:
    hold_ms: float = 300
    lost_timeout_ms: float = 1000
    # Main baissée sous la zone d'interaction pendant rest_ms -> veille (0 = désactivé).
    rest_ms: float = 0
    # La main ouverte n'active que si le point de pointage est dans la zone d'interaction.
    activate_in_zone: bool = False


@dataclass(frozen=True)
class PinchConfig:
    enter: float = 0.25
    exit: float = 0.40
    # Règle anti-poing (voir interpretation/pinch_rules.py). Valeurs par défaut du code =
    # comportement d'origine ; les valeurs en service sont dans config/gestures.yaml.
    rule: str = "A"
    min_index_extension: float = 1.0
    min_index_extension_3d: float = 1.0
    # Relâchement reconnu seulement si la condition de sortie tient pendant ce temps
    # (0 = immédiat).
    release_grace_ms: float = 0
    # Mesure comparée à enter / exit : "ratio" (pinch_ratio), "seg78", "seg68" (pinch_seg).
    measure: str = "ratio"
    # Sortir aussi du pincement quand les autres doigts se replient (règles C, D...).
    exit_on_fold: bool = False
    # Entrée en pincement seulement si la paume fait face à la caméra (palm_width).
    require_palm_facing: bool = False
    min_palm_width: float = 0.0
    # Un pincement ne peut commencer que si le point de pointage est dans la zone.
    only_in_zone: bool = False
    # Un relâchement en cours n'est annulé que si la mesure redescend sous exit - cette marge
    # (0 = comportement d'origine). Voir PinchHysteresis.
    release_cancel_margin: float = 0.0
    # Relâchement immédiat au-dessus de exit + cette marge (doigts franchement ouverts).
    # 0 = désactivé (toujours le délai release_grace_ms).
    release_fast_margin: float = 0.0
    # Vitesse du poignet maximale au contact (tailles de main / s). 0 = pas de condition.
    max_contact_speed: float = 0.0
    # Utilisé seulement par l'analyse des jeux de données (gesture_analysis : un épisode plus
    # court que ça compte comme un « faux clic »). La machine à états ne s'en sert plus.
    click_max_ms: float = 300
    min_press_frames: int = 2  # images de contact d'affilée avant de décider (anti-glitch)
    # --- Vocabulaire à trois pincements (2026-12-22, voir state_machine.py) ---
    # Pincement pouce-index tenu au moins ce temps : double-clic (une fois par pincement).
    # Doit rester AU-DESSUS du délai de double-clic du système, sinon triple-clic.
    long_press_ms: float = 450
    # Mesure pouce-majeur : "ratio" (pinch_middle, 2D) ou "ratio3d" (pinch_middle_3d).
    middle_measure: str = "ratio"
    middle_enter: float = 0.10  # majeur en contact sous ce seuil
    middle_exit: float = 0.40  # fin du clic droit au-dessus
    middle_far: float = 0.20  # majeur « nettement loin » au-dessus : index seul sans attendre
    # Index « nettement écarté » au-dessus : majeur seul sans attendre. Doit dépasser enter.
    index_far: float = 0.45
    # Le majeur doit se RAPPROCHER du pouce au contact (baisse de la mesure par seconde, sur
    # 200 ms) pour « trois doigts » et « clic droit ». 0 = pas de condition.
    min_middle_closing_speed: float = 0.0
    # Attente maximale (images) d'un cas ambigu avant de décider. En cas de doute : index.
    decide_frames: int = 3
    # Anti-poing des trois doigts : "free" (un doigt libre, annulaire ou auriculaire, non
    # replié) ou "pinching" (index ET majeur non repliés vers la paume, extension >=
    # pinching_min_extension ; à combiner avec la vitesse de fermeture du majeur).
    three_finger_guard: str = "free"
    pinching_min_extension: float = 0.55
    # Double-clic aimanté (pointage absolu) : un 2e clic gauche à moins de double_click_ms
    # du précédent et à moins de double_click_snap tailles de main de son point de contact
    # est émis au pixel du 1er clic. Dans gestures.yaml, double_click_ms "auto" = délai de
    # double-clic du système (lu par app.py). double_click_snap 0 = pas d'aimant.
    double_click_ms: float | str = 500
    double_click_snap: float = 0.0
    # Fin d'un GLISSER : pouce-index ouverts (>= exit) sans interruption pendant ce temps (ms).
    # Ni relâchement rapide, ni relâchement relatif pendant un glisser.
    drag_release_grace_ms: float = 150
    # Relâchement relatif : remontée de la mesure au-dessus de son minimum pendant l'appui,
    # pendant un appui sur place seulement. 0 = désactivé.
    release_rise: float = 0.0
    # Règles F / F3D : pas de condition de fermeture pour un contact moins de ce temps (ms)
    # après la fin du pincement précédent (2e tape d'un double-clic). 0 = pas d'exemption.
    closing_grace_ms: float = 0.0
    # L'exemption ne vaut que pour un vrai candidat 2e tape : main à moins de
    # double_click_snap du clic précédent ET vitesse du poignet sous ce seuil (tailles de
    # main / s). 0 = jamais d'exemption.
    closing_grace_max_speed: float = 0.0
    # Règles F / F3D (non branchées) : vitesse de fermeture minimale des doigts.
    min_closing_speed: float = 0.0
    min_closing_speed_3d: float = 0.0


@dataclass(frozen=True)
class ScrollConfig:
    """Défilement à deux doigts (index et majeur tendus, comme sur un pavé tactile), voir
    interpretation/scroll.py. Distances en tailles de main. Seuils réglés sur le protocole
    v6 (2026-12-22, scripts/analyse_defilement.py ; chiffres dans config/gestures.yaml)."""

    enabled: bool = True
    # Posture : index et majeur tendus, annulaire et auriculaire repliés, pouce loin.
    min_finger_extension: float = 0.85
    max_folded_extension: float = 0.75
    min_thumb_distance: float = 0.45
    max_thumb_closing_speed: float = 1.0  # un pouce qui approche = un pincement qui commence
    max_index_middle_gap: float = 0.6
    enter_frames: int = 5  # images de posture stable avant d'entrer en défilement
    exit_grace_ms: float = 150  # posture quittée pendant ce temps : sortie
    # Entrée seulement si la vitesse du poignet reste <= max_entry_speed (tailles de main / s)
    # pendant les enter_frames images (0 = pas de condition) ; sauf pendant clutch_window_ms
    # après une sortie de défilement (débrayage).
    max_entry_speed: float = 1.2
    clutch_window_ms: float = 1500
    # Après une sortie de défilement, aucun nouveau pincement n'est accepté pendant ce temps
    # (ms) : en relâchant la posture, les doigts se replient vers le pouce (faux pincement à
    # trois doigts). Un pincement encore tenu à la fin du délai ne déclenche rien tant
    # qu'il n'a pas été relâché. 0 = pas de blocage.
    post_exit_block_ms: float = 400
    # Mouvement : crans de molette par taille de main parcourue, sens naturel (le contenu
    # suit la main), axe verrouillé au-delà de axis_lock_distance, bande morte dead_zone.
    gain: float = 6.0
    # Gain de l'axe horizontal (gain sert au vertical) : dans un tableur, un cran horizontal
    # déplace moins de colonnes qu'un cran vertical de lignes.
    gain_horizontal: float = 9.0
    # Sortie de chaque axe : "wheel" (molette) ou "arrows" (flèches du clavier). PowerPoint
    # en diaporama et Canva ignorent la molette horizontale mais suivent les flèches : par
    # défaut, vertical à la molette, horizontal aux flèches (2026-12-22). En flèches : une
    # pression chaque fois que le parcours sur l'axe atteint arrow_step (tailles de main) ;
    # gain_horizontal ne sert qu'en molette.
    vertical_output: str = "wheel"
    horizontal_output: str = "arrows"
    arrow_step: float = 0.25
    # Une seule flèche par entrée en défilement (une diapositive par trait), envoyée quand le
    # parcours sur l'axe atteint arrow_trigger ; false = une flèche par arrow_step.
    arrows_per_stroke: bool = True
    arrow_trigger: float = 0.2
    natural: bool = True
    axis_lock_distance: float = 0.10
    dead_zone: float = 0.02
    # Changement d'axe en cours de défilement : sur le dernier parcours de axis_lock_distance,
    # si le mouvement sur l'autre axe dépasse relock_ratio fois celui de l'axe verrouillé, on
    # bascule. 0 = jamais de changement d'axe.
    relock_ratio: float = 3.0
    # Curseur pendant le défilement : false (défaut, 2026-12-22) = il suit TOUJOURS la main,
    # aucun écart n'est créé. true = figé pendant le défilement, puis à la sortie :
    # "absorb" (l'écart curseur-main se résorbe avec le mouvement de la main) ou "jump" (le
    # curseur rejoint la main tout de suite). Test réel : figé puis absorbé, le curseur
    # restait à 500-1000 px de la main plus d'une seconde et dérivait.
    freeze_cursor: bool = False
    exit_cursor: str = "absorb"
    absorb_ratio: float = 0.5

    def __post_init__(self):
        errors = []
        for name in ("min_finger_extension", "max_folded_extension", "min_thumb_distance",
                     "max_thumb_closing_speed", "max_index_middle_gap", "exit_grace_ms",
                     "max_entry_speed", "clutch_window_ms", "post_exit_block_ms", "gain",
                     "gain_horizontal", "axis_lock_distance", "dead_zone"):
            if getattr(self, name) < 0:
                errors.append(f"scroll.{name} doit être positif ou nul")
        if self.enter_frames < 1:
            errors.append("scroll.enter_frames doit valoir au moins 1")
        if self.dead_zone >= self.axis_lock_distance and self.axis_lock_distance > 0:
            errors.append("scroll.dead_zone doit rester sous scroll.axis_lock_distance")
        if self.relock_ratio != 0 and self.relock_ratio <= 1:
            errors.append("scroll.relock_ratio doit valoir 0 (désactivé) ou plus de 1")
        for name in ("vertical_output", "horizontal_output"):
            if getattr(self, name) not in ("wheel", "arrows"):
                errors.append(f"scroll.{name} inconnu : '{getattr(self, name)}' "
                              "(choix : wheel, arrows)")
        if self.arrow_step <= 0:
            errors.append("scroll.arrow_step doit être strictement positif")
        if self.arrow_trigger <= 0:
            errors.append("scroll.arrow_trigger doit être strictement positif")
        if self.exit_cursor not in ("absorb", "jump"):
            errors.append(f"scroll.exit_cursor inconnu : '{self.exit_cursor}' "
                          "(choix : absorb, jump)")
        if not 0 < self.absorb_ratio <= 1:
            errors.append("scroll.absorb_ratio doit être dans ]0, 1]")
        if errors:
            raise ValueError("Réglages de défilement invalides : " + " ; ".join(errors) + ".")


@dataclass(frozen=True)
class QualityConfig:
    """Garde-fou de taille de main (interpretation/quality.py). PAS ENCORE branché."""

    min_hand_size_ratio: float = 0.0  # 0 = désactivé
    hand_size_window_ms: float = 2000


@dataclass(frozen=True)
class FingersConfig:
    """Seuils d'extension (bout -> centre de paume / taille de main) d'un doigt replié."""

    folded_below: float = 0.8
    folded_below_3d: float = 0.8


@dataclass(frozen=True)
class ZoneConfig:
    """Zone d'interaction : partie de l'image (fractions 0 à 1) projetée sur tout l'écran."""

    left: float = 0.15
    right: float = 0.85
    top: float = 0.20
    bottom: float = 0.80


@dataclass(frozen=True)
class PointerConfig:
    # "absolute" : la zone d'interaction de l'image correspond à l'écran entier.
    # "relative" : comme un pavé tactile, la main déplace le curseur (gain ci-dessous).
    mode: str = "absolute"
    zone: ZoneConfig = field(default_factory=ZoneConfig)
    # Écran couvert en pointage absolu : "primary" (principal) ou "all" (rectangle
    # englobant de tous les écrans).
    screen: str = "primary"
    pixels_per_frame_width: float = 2400  # gain du mode relatif
    landmark: int = 9


@dataclass(frozen=True)
class FilterConfig:
    min_cutoff: float = 1.0
    beta: float = 8.0
    d_cutoff: float = 1.0


def default_absolute_filter() -> FilterConfig:
    """Coupure plus basse en absolu, où le bruit de la main est plus amplifié."""
    return FilterConfig(min_cutoff=0.5)


@dataclass(frozen=True)
class FilterModes:
    """Réglages du filtre 1€ pour chaque mode de pointage (le bruit n'y est pas amplifié
    pareil : voir config/gestures.yaml)."""

    absolute: FilterConfig = field(default_factory=default_absolute_filter)
    relative: FilterConfig = field(default_factory=FilterConfig)

    def for_mode(self, mode: str) -> FilterConfig:
        if mode == "absolute":
            return self.absolute
        return self.relative


@dataclass(frozen=True)
class HandConfig:
    """Choix de la main suivie quand deux mains sont visibles."""

    preferred: str = "right"  # main pilote : "right", "left" ou "any" (côté de l'utilisateur)
    max_jump: float = 1.5  # saut maximal du poignet entre deux images, en tailles de main
    # Suivre la main d'appoint une fois actif (futurs gestes à deux mains). Coûte ~10 ms par
    # image : MediaPipe doit alors chercher 2 mains à chaque image.
    track_support: bool = False
    # En veille, une main non pilote visible fait chercher 2 mains pendant ce temps (ms).
    two_hands_hold_ms: float = 1000
    # Une fois actif, on ne cherche 2 mains qu'après ce nombre d'images sans main pilote.
    search_after_lost_frames: int = 3


@dataclass(frozen=True)
class CameraConfig:
    """Caméra à utiliser. Dépend de la machine : se règle dans config/local.yaml."""

    index: int = 0
    backend: str = "auto"  # "auto" = selon le système, sinon "dshow", "msmf"...
    width: int = 1280
    height: int = 720


@dataclass(frozen=True)
class Config:
    engagement: EngagementConfig
    pinch: PinchConfig
    pointer: PointerConfig
    filter: FilterModes
    camera: CameraConfig
    fingers: FingersConfig
    quality: QualityConfig
    hand: HandConfig
    scroll: ScrollConfig = field(default_factory=ScrollConfig)


def read_yaml(path: Path) -> dict:
    """Lit un fichier YAML ; renvoie {} s'il n'existe pas ou s'il est vide."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_settings(base: dict, override: dict) -> dict:
    """Fusionne deux réglages lus en YAML, section par section puis clé par clé.

    Une clé présente dans `override` remplace celle de `base` ; les autres sont conservées.
    Exemple : base {"pinch": {"enter": 0.25, "exit": 0.4}} et override {"pinch": {"enter": 0.2}}
    donnent {"pinch": {"enter": 0.2, "exit": 0.4}}. Les dictionnaires reçus ne sont pas modifiés.
    """
    merged: dict = {}
    for section, values in base.items():
        merged[section] = dict(values or {})
    for section, values in override.items():
        if section not in merged:
            merged[section] = {}
        for key, value in (values or {}).items():
            merged[section][key] = value
    return merged


def load_config(path: Path | None = None, local_path: Path | None = LOCAL_CONFIG_PATH) -> Config:
    """Lit gestures.yaml (ou `path`), puis le surcharge avec local.yaml s'il existe.

    `local_path=None` ignore local.yaml (utile dans les tests).
    Les clés absentes gardent leur valeur par défaut.
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH
    raw = read_yaml(path)
    if local_path is not None:
        raw = merge_settings(raw, read_yaml(local_path))

    # Sous-sections imbriquées : pointer.zone et filter.absolute / filter.relative.
    pointer_raw = dict(raw.get("pointer", {}))
    if "zone" in pointer_raw:
        pointer_raw["zone"] = ZoneConfig(**pointer_raw["zone"])

    return Config(
        engagement=EngagementConfig(**raw.get("engagement", {})),
        pinch=PinchConfig(**known_settings(PinchConfig, raw.get("pinch", {}), "pinch")),
        pointer=PointerConfig(**pointer_raw),
        filter=filter_modes(raw.get("filter", {})),
        camera=CameraConfig(**raw.get("camera", {})),
        fingers=FingersConfig(**raw.get("fingers", {})),
        quality=QualityConfig(**raw.get("quality", {})),
        hand=HandConfig(**raw.get("hand", {})),
        scroll=ScrollConfig(**known_settings(ScrollConfig, raw.get("scroll", {}), "scroll")),
    )


# Réglages supprimés : encore présents dans un ancien local.yaml, ils sont ignorés avec un
# avertissement au lieu de faire planter.
REMOVED_SETTINGS = {
    # Vocabulaire à trois pincements (2026-12-22) : plus de gel ni de rattrapage.
    "pinch": {"click_mode", "drag_threshold", "drag_catchup_ms"},
    # Défilement : mode joystick essayé puis abandonné (2026-12-22), pavé tactile seul.
    "scroll": {"mode", "joystick_dead_zone", "joystick_gain", "joystick_exponent",
               "joystick_max_rate"},
}


def known_settings(cls, values: dict, section: str) -> dict:
    """Garde les clés connues de la dataclass `cls` ; prévient pour les réglages supprimés.

    Une clé inconnue qui n'est pas un réglage supprimé reste une erreur (faute de frappe).
    """
    names = set()
    for f in fields(cls):
        names.add(f.name)
    kept = {}
    for key, value in (values or {}).items():
        if key in names:
            kept[key] = value
        elif key in REMOVED_SETTINGS.get(section, set()):
            print(f"Réglage {section}.{key} ignoré : il n'existe plus (voir docs/journal.md).")
        else:
            kept[key] = value  # dataclass refusera la clé : erreur explicite
    return kept


def filter_modes(raw: dict) -> FilterModes:
    """Section `filter` : réglages par mode, ou ancien format à plat (appliqué aux deux)."""
    if "absolute" in raw or "relative" in raw:
        absolute = FilterModes().absolute
        relative = FilterModes().relative
        if "absolute" in raw:
            absolute = FilterConfig(**raw["absolute"])
        if "relative" in raw:
            relative = FilterConfig(**raw["relative"])
        return FilterModes(absolute=absolute, relative=relative)
    if raw:
        same = FilterConfig(**raw)
        return FilterModes(absolute=same, relative=same)
    return FilterModes()


def apply_cli_overrides(
    camera: CameraConfig,
    index: int | None = None,
    backend: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> CameraConfig:
    """Applique les options de la ligne de commande, qui priment sur les fichiers.

    Une option non donnée vaut None et laisse la valeur des fichiers intacte.
    `replace` crée une copie modifiée (les dataclasses sont figées, `frozen=True`).
    """
    changes: dict = {}
    if index is not None:
        changes["index"] = index
    if backend is not None:
        changes["backend"] = backend
    if width is not None:
        changes["width"] = width
    if height is not None:
        changes["height"] = height
    return replace(camera, **changes)


def apply_hand_override(hand: HandConfig, preferred: str | None = None) -> HandConfig:
    """Option --hand de la ligne de commande : elle prime sur gestures.yaml et local.yaml."""
    if preferred is None:
        return hand
    if preferred not in ("right", "left", "any"):
        raise ValueError(f"Main inconnue : '{preferred}'. Choix : right, left.")
    return replace(hand, preferred=preferred)


def save_local_section(path: Path, section: str, values: dict) -> None:
    """Écrit des clés dans une section de local.yaml, sans toucher au reste.

    Les autres clés de la section et les autres sections sont conservées ; les clés données
    remplacent les anciennes (ex. section "pointer", values {"zone": {...}}).
    Attention : le fichier est réécrit par le module yaml, donc les commentaires d'un local.yaml
    existant sont perdus.
    """
    raw = read_yaml(path)
    current = dict(raw.get(section) or {})
    for key, value in values.items():
        current[key] = value
    raw[section] = current
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Réglages propres à cette machine (non versionné). Voir local.example.yaml.\n")
        yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False)


def save_camera_settings(
    path: Path, index: int, backend: str, width: int, height: int
) -> None:
    """Écrit (ou remplace) la caméra dans local.yaml (`scripts/check_camera.py --save`)."""
    save_local_section(
        path, "camera", {"index": index, "backend": backend, "width": width, "height": height}
    )


def save_zone(path: Path, zone: ZoneConfig) -> None:
    """Écrit la zone d'interaction étalonnée dans local.yaml (étalonnage)."""
    values = {"left": round(zone.left, 3), "right": round(zone.right, 3),
              "top": round(zone.top, 3), "bottom": round(zone.bottom, 3)}
    save_local_section(path, "pointer", {"zone": values})
