"""Descripteurs calculés à partir des 21 points de la main.

Toutes les distances sont divisées par la « taille de la main » (poignet -> base du majeur),
pour que les seuils restent valables que l'on soit à 50 cm ou à 2 m de la caméra.

On compare des distances entre points plutôt que des coordonnées y : un test du type
« bout du doigt plus haut que l'articulation » échoue dès que la main est penchée.

Unités. MediaPipe donne x divisé par la LARGEUR de l'image, y divisé par sa HAUTEUR, et z
(profondeur relative au poignet) à peu près à la même échelle que x. En 640x480, une même
longueur vaut donc moins en x qu'en y : une main tournée de 90° semblerait changer de taille.
Les extensions de doigts sont calculées en unités homogènes : X = x·aspect, Y = y,
Z = z·aspect, avec aspect = largeur / hauteur. (`pinch_ratio` et `extended_fingers` gardent
leur calcul d'origine pour ne pas changer le comportement actuel de la machine à états.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12

# (articulation PIP, bout) pour index, majeur, annulaire, auriculaire
FINGERS = [(6, 8), (10, 12), (14, 16), (18, 20)]

# Points qui délimitent la paume : poignet et base des quatre doigts.
PALM_POINTS = [0, 5, 9, 13, 17]
# Bouts des doigts, dans l'ordre index, majeur, annulaire, auriculaire.
FINGER_TIPS = [8, 12, 16, 20]

# Seuil d'extension sous lequel un doigt est compté comme replié (valeur provisoire, réglée
# dans config/gestures.yaml après mesures : voir scripts/analyse_gestures.py).
DEFAULT_FOLDED_BELOW = 0.8

Point = tuple[float, float, float]


@dataclass
class HandFeatures:
    hand_size: float  # distance poignet -> base du majeur (unités normalisées de l'image)
    pinch_ratio: float  # distance pouce-index / taille de main (petit = pincement)
    extended_fingers: int  # nombre de doigts tendus parmi index, majeur, annulaire, auriculaire
    open_palm: bool  # les quatre doigts tendus
    # Extension = distance bout du doigt -> centre de la paume / taille de main.
    # Ordre : index, majeur, annulaire, auriculaire. Tendu ≈ 1,5 ; replié ≈ 0,4.
    finger_extensions: tuple[float, float, float, float]  # dans le plan de l'image (2D)
    index_extension: float  # = finger_extensions[0]
    folded_fingers: int  # nombre d'extensions 2D sous le seuil `folded_below`
    # Même chose avec la profondeur z : un index pointé vers la caméra paraît court en 2D
    # (raccourcissement de perspective) mais garde sa longueur en 3D.
    finger_extensions_3d: tuple[float, float, float, float]
    index_extension_3d: float
    folded_fingers_3d: int
    # Distance du bout du pouce au SEGMENT de l'index (dernière phalange 7-8, ou 6-8), divisée
    # par la taille de main, en unités homogènes 2D. Contrairement à pinch_ratio (distance au
    # seul bout de l'index), elle reste petite quand le pouce touche l'index un peu sous le bout.
    pinch_seg: float
    pinch_seg_68: float
    # Orientation de la paume. Le geste voulu (« OK ») montre la paume à la caméra ; une main
    # au repos est souvent de profil, et la paume paraît alors étroite.
    palm_width: float  # distance base index (5) -> base auriculaire (17) / taille de main
    palm_facing: float  # |composante z| de la normale à la paume : 1 = de face, 0 = de profil
    # Distance pouce-index en 3D (avec la profondeur z), divisée par la taille de main 3D.
    # Hypothèse (usage réel) : main de profil, le pouce passe DEVANT l'index pour la caméra :
    # en 2D ils semblent se toucher, en profondeur ils restent séparés.
    pinch_ratio_3d: float
    # Pouce-MAJEUR (clic droit, glisser à trois doigts) : distance bout du pouce -> bout du
    # majeur / taille de main, en 2D (même calcul que pinch_ratio) et en 3D. Valeur par
    # défaut 1.0 = « majeur loin du pouce » (descripteurs construits à la main, tests).
    # ATTENTION (sessions v4) : main de profil, le bout du majeur paraît collé au pouce en 2D
    # (médiane 0,13-0,17 en visant la gauche) sans le toucher : voir docs/journal.md.
    pinch_middle: float = 1.0
    pinch_middle_3d: float = 1.0
    # Écart bout de l'index -> bout du majeur / taille de main (même calcul que pinch_ratio).
    # Défilement à deux doigts : index et majeur collés ou légèrement écartés (pas un V).
    # Valeur par défaut 0,3 (doigts proches) pour les descripteurs construits à la main.
    index_middle_gap: float = 0.3


def distance_2d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_3d(a: Point, b: Point) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def is_finger_extended(landmarks: list[Point], pip: int, tip: int) -> bool:
    """Un doigt est tendu si son bout est nettement plus loin du poignet que son articulation."""
    wrist = landmarks[WRIST]
    return distance_2d(landmarks[tip], wrist) > 1.15 * distance_2d(landmarks[pip], wrist)


def to_homogeneous(landmarks: list[Point], aspect: float) -> list[Point]:
    """Convertit en unités homogènes (même échelle sur les trois axes) : voir l'en-tête."""
    points = []
    for x, y, z in landmarks:
        points.append((x * aspect, y, z * aspect))
    return points


def palm_center(landmarks: list[Point]) -> Point:
    """Centre de la paume : moyenne du poignet et de la base des quatre doigts."""
    sx = 0.0
    sy = 0.0
    sz = 0.0
    for i in PALM_POINTS:
        x, y, z = landmarks[i]
        sx += x
        sy += y
        sz += z
    n = len(PALM_POINTS)
    return (sx / n, sy / n, sz / n)


def finger_extensions(
    landmarks: list[Point], use_depth: bool = False
) -> tuple[float, float, float, float]:
    """Extension de chaque doigt : distance bout -> centre de la paume / taille de la main.

    Seules des distances entre points interviennent : le résultat ne dépend ni de la position
    de la main dans l'image, ni de sa rotation, ni de sa distance à la caméra.
    `landmarks` doit être en unités homogènes (voir `to_homogeneous`).
    Avec `use_depth`, z est pris en compte (distances 3D, taille de main 3D comprise).
    """
    if use_depth:
        distance = distance_3d
    else:
        distance = distance_2d
    hand_size = distance(landmarks[WRIST], landmarks[MIDDLE_MCP])
    if hand_size < 1e-6:
        hand_size = 1e-6
    center = palm_center(landmarks)
    values = []
    for tip in FINGER_TIPS:
        values.append(distance(landmarks[tip], center) / hand_size)
    return (values[0], values[1], values[2], values[3])


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    """Distance 2D du point p au segment [a, b].

    On projette p sur la droite (a, b) : t = position du projeté (0 en a, 1 en b). Si t sort
    de [0, 1], le point le plus proche est une extrémité du segment.
    """
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    length_squared = abx * abx + aby * aby
    if length_squared < 1e-12:
        return distance_2d(p, a)
    t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / length_squared
    if t < 0:
        t = 0.0
    elif t > 1:
        t = 1.0
    closest = (a[0] + t * abx, a[1] + t * aby, 0.0)
    return distance_2d(p, closest)


def pinch_segment(homogeneous: list[Point], start: int, end: int = INDEX_TIP) -> float:
    """Distance bout du pouce -> segment index [start, end], divisée par la taille de main.

    `homogeneous` : points en unités homogènes (voir to_homogeneous), ou déjà normalisés
    (normalize_landmarks : taille de main = 1, la division ne change alors rien).
    """
    hand_size = distance_2d(homogeneous[WRIST], homogeneous[MIDDLE_MCP])
    if hand_size < 1e-6:
        hand_size = 1e-6
    distance = point_segment_distance(homogeneous[THUMB_TIP], homogeneous[start],
                                      homogeneous[end])
    return distance / hand_size


INDEX_MCP = 5
PINKY_MCP = 17


def palm_width(homogeneous: list[Point]) -> float:
    """Largeur apparente de la paume : distance 2D base index -> base auriculaire / taille.

    De face ≈ 0,8 (main synthétique des tests) ; elle diminue comme le cosinus de l'angle
    quand la main tourne vers le profil.
    """
    hand_size = distance_2d(homogeneous[WRIST], homogeneous[MIDDLE_MCP])
    if hand_size < 1e-6:
        hand_size = 1e-6
    return distance_2d(homogeneous[INDEX_MCP], homogeneous[PINKY_MCP]) / hand_size


def palm_facing(homogeneous: list[Point]) -> float:
    """Part de la normale à la paume dirigée vers la caméra (0 à 1).

    Normale = produit vectoriel (P5 - P0) × (P17 - P0), en 3D homogène (z de MediaPipe).
    On garde la valeur absolue de sa composante z (divisée par sa longueur) : son signe
    dépend de la main (droite ou gauche) et de la face montrée (paume ou dos).
    1 = paume face à la caméra, 0 = main de profil.
    """
    wx, wy, wz = homogeneous[WRIST]
    ax = homogeneous[INDEX_MCP][0] - wx
    ay = homogeneous[INDEX_MCP][1] - wy
    az = homogeneous[INDEX_MCP][2] - wz
    bx = homogeneous[PINKY_MCP][0] - wx
    by = homogeneous[PINKY_MCP][1] - wy
    bz = homogeneous[PINKY_MCP][2] - wz
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-12:
        return 0.0
    return abs(nz) / length


def pinch_ratio_3d(homogeneous: list[Point], tip: int = INDEX_TIP) -> float:
    """Distance 3D bout du pouce -> bout du doigt `tip` (index par défaut, MIDDLE_TIP pour le
    majeur) / taille de main 3D (unités homogènes).

    Fonctionne aussi sur des points déjà normalisés (jeux de données) : le rapport ne dépend
    pas de l'échelle.
    """
    hand_size = distance_3d(homogeneous[WRIST], homogeneous[MIDDLE_MCP])
    if hand_size < 1e-6:
        hand_size = 1e-6
    return distance_3d(homogeneous[THUMB_TIP], homogeneous[tip]) / hand_size


def wrist_speed(
    landmarks: list[Point], previous_landmarks: list[Point], dt_s: float, aspect: float = 1.0
) -> float | None:
    """Vitesse du poignet entre deux images, en tailles de main par seconde.

    Unités homogènes et division par la taille de main : la valeur ne dépend ni du format de
    l'image ni de la distance à la caméra. None si dt_s n'est pas positif.
    """
    if dt_s <= 0:
        return None
    now = to_homogeneous(landmarks, aspect)
    before = to_homogeneous(previous_landmarks, aspect)
    hand_size = distance_2d(now[WRIST], now[MIDDLE_MCP])
    if hand_size < 1e-6:
        return None
    return distance_2d(now[WRIST], before[WRIST]) / dt_s / hand_size


def count_folded(extensions: tuple[float, ...], folded_below: float) -> int:
    """Nombre de doigts dont l'extension est sous le seuil (doigts repliés)."""
    count = 0
    for value in extensions:
        if value < folded_below:
            count += 1
    return count


def normalize_landmarks(landmarks: list[Point], aspect: float = 1.0) -> list[Point]:
    """Points relatifs au poignet et divisés par la taille de la main, en unités homogènes.

    Après normalisation : poignet en (0, 0, 0), base du majeur à une distance 2D de 1.
    C'est ce qu'on enregistre dans les jeux de données : la forme de la main, sans sa
    position ni sa taille dans l'image (et aucune image, RGPD).
    """
    points = to_homogeneous(landmarks, aspect)
    wx, wy, wz = points[WRIST]
    hand_size = distance_2d(points[WRIST], points[MIDDLE_MCP])
    if hand_size < 1e-6:
        hand_size = 1e-6
    normalized = []
    for x, y, z in points:
        normalized.append(((x - wx) / hand_size, (y - wy) / hand_size, (z - wz) / hand_size))
    return normalized


def compute_features(
    landmarks: list[Point],
    folded_below: float = DEFAULT_FOLDED_BELOW,
    folded_below_3d: float = DEFAULT_FOLDED_BELOW,
    aspect: float = 1.0,
) -> HandFeatures:
    """Calcule tous les descripteurs d'une main.

    `aspect` = largeur / hauteur de l'image (ex. 640/480), pour les extensions.
    `folded_below`, `folded_below_3d` : seuils d'extension d'un doigt replié (gestures.yaml).
    """
    hand_size = distance_2d(landmarks[WRIST], landmarks[MIDDLE_MCP])
    if hand_size < 1e-6:
        hand_size = 1e-6

    pinch_ratio = distance_2d(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / hand_size
    pinch_middle = distance_2d(landmarks[THUMB_TIP], landmarks[MIDDLE_TIP]) / hand_size
    index_middle_gap = distance_2d(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) / hand_size

    extended = 0
    for i in range(len(FINGERS)):
        pip, tip = FINGERS[i]
        if is_finger_extended(landmarks, pip, tip):
            extended += 1

    homogeneous = to_homogeneous(landmarks, aspect)
    extensions = finger_extensions(homogeneous, use_depth=False)
    extensions_3d = finger_extensions(homogeneous, use_depth=True)

    return HandFeatures(
        hand_size=hand_size,
        pinch_ratio=pinch_ratio,
        extended_fingers=extended,
        open_palm=extended == 4,
        finger_extensions=extensions,
        index_extension=extensions[0],
        folded_fingers=count_folded(extensions, folded_below),
        finger_extensions_3d=extensions_3d,
        index_extension_3d=extensions_3d[0],
        folded_fingers_3d=count_folded(extensions_3d, folded_below_3d),
        pinch_seg=pinch_segment(homogeneous, 7),
        pinch_seg_68=pinch_segment(homogeneous, 6),
        palm_width=palm_width(homogeneous),
        palm_facing=palm_facing(homogeneous),
        pinch_ratio_3d=pinch_ratio_3d(homogeneous),
        pinch_middle=pinch_middle,
        pinch_middle_3d=pinch_ratio_3d(homogeneous, MIDDLE_TIP),
        index_middle_gap=index_middle_gap,
    )
