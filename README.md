# AirDesk

Piloter son bureau **sans clavier ni souris**, avec la main devant une simple webcam.

Projet innovation-recherche — ESIR, Université de Rennes (2026-2027).

## État actuel (v0.1)

- Suivi de la main en temps réel (MediaPipe Hand Landmarker, 21 points)
- Lissage du curseur par filtre 1€
- Machine à états d'engagement : rien ne se passe tant que la main ouverte n'est pas montrée
- Pointage absolu ou relatif ; clic, double-clic, clic droit et glisser par trois pincements
- Main droite ou main gauche (`--hand`)
- Fenêtre de debug : squelette de la main, état, images/s, temps de traitement

## Gestes

| Geste | Effet |
| --- | --- |
| Main pilote ouverte dans la zone d'interaction pendant 0,3 s | Active le contrôle |
| Déplacer la main dans la zone d'interaction | Place le curseur (pointage absolu) |
| Baisser la main sous la zone pendant 0,5 s | Retour en veille (un glisser est relâché) |
| Pincement pouce-index **bref** | Clic gauche, dès le contact, au point du contact |
| Pincement pouce-index **tenu 0,45 s** (`long_press_ms`) | Double-clic (un anneau se remplit dans la fenêtre de debug) |
| Deux pincements pouce-index rapides sur place | Double-clic aussi (aimanté sur le 1er clic) |
| Pincement pouce-**majeur** | Clic droit, dès le contact |
| Pincement pouce + index + majeur, puis déplacement | Glisser-déposer (bouton enfoncé au contact, relâché à l'ouverture) |
| Index + majeur tendus, pouce loin, puis déplacement | Défilement vertical ou horizontal (comme un pavé tactile) |
| Main hors du champ plus de 1 s | Retour en veille |

Les seuils se règlent dans [`config/gestures.yaml`](config/gestures.yaml).

**Vocabulaire à trois pincements** (2026-12-22) : le geste est reconnu par les doigts qui
touchent le pouce, pas par la durée ni par le déplacement.

- **Le curseur suit toujours la main**, il n'est jamais gelé. Les clics sont complets
  (appui + relâchement) et **épinglés** au point du contact : le curseur y fait un
  aller-retour instantané. Le bouton n'est tenu que pendant un glisser à trois doigts.
- **Décision** : `min_press_frames` images de contact (2) contre les glitchs du suivi. Si le
  2e doigt est « entre deux » (ni loin, ni en contact), AirDesk attend au plus
  `decide_frames` images (3) ; en cas de doute, c'est un **clic gauche, jamais un glisser**.
- **Seuils du majeur réglés sur le protocole v5** (`middle_enter` 0,24, `middle_exit` 0,30,
  `middle_far` 0,45, `index_far` 0,30, garde anti-poing des trois doigts `pinching`) :
  voir `config/gestures.yaml` et le journal du 2026-12-22.
- **Fin d'un glisser** : pouce-index ouverts sans interruption pendant
  `drag_release_grace_ms` (150 ms). Un pic de suivi d'une ou deux images pendant un
  mouvement rapide ne lâche plus l'objet. Pas de relâchement rapide ni relatif en glissant.
- **Double-clic par appui long** : un clic part déjà au contact. Si l'appui long arrive
  moins d'un délai de double-clic du système après lui (`GetDoubleClickTime`, 500 ms par
  défaut), **un seul clic** le complète ; sinon deux. Jamais de triple-clic. Le délai est
  lu une fois au démarrage et affiché avec la ligne « Double-clic par appui long ».
- **Double-clic aimanté** : un 2e clic dans le délai de double-clic du système
  (`double_click_ms: auto`) et à moins de `double_click_snap` (0,08 taille de main) du 1er
  est émis au pixel exact du 1er clic : Windows exige ±2 px, la main bouge de 1 à 21 px
  entre deux tapes.
- **Relâchement relatif** (`release_rise`, 0,15) : sépare deux tapes rapides dont la
  remontée entre les deux creux n'atteint pas `exit`. Seulement pendant un pincement
  pouce-index tenu, jamais pendant un glisser.
- Supprimés : `click_mode` (modes press / release), `drag_threshold`, `drag_catchup_ms`.
  Encore présents dans un `local.yaml`, ils sont ignorés avec un avertissement.

**Bien se placer** :

- **Distance de travail : 40 à 70 cm** de la caméra, la **main entière dans l'image**
  (poignet compris). Trop loin, la main devient petite et le suivi plus bruité ; trop près,
  les doigts sortent du cadre.
- **Geste de pincement : le « OK »**. Le bout du pouce touche le bout de l'index, **paume
  tournée vers l'écran**, les autres doigts **détendus** (ni serrés en poing, ni crispés).
  Pendant un glisser, garder pouce et index collés et bouger la main sans à-coups.
  **Fermer franchement les doigts** (règle F, à l'essai) : un pouce qui se pose lentement
  contre l'index (main au repos de profil) n'est pas pris pour un pincement. Main tournée
  vers la gauche, les autres doigts paraissent plus courts à l'image : ils restent acceptés
  (`fingers.folded_below` 0,65, qui ne sert plus qu'à refuser le poing).
  **Pas de pincement pendant un déplacement rapide** de la main (`max_contact_speed`, 1,8
  taille de main par seconde) : ralentir pour cliquer.
- **Non reconnu** : le pincement index pointé vers la caméra, autres doigts repliés. C'est
  une décision de conception : ce geste ressemble trop à un poing pour être distingué de
  façon fiable. Une main au repos **de profil** (pouce contre l'index) peut encore être prise
  pour un pincement : la condition de paume (`pinch.require_palm_facing`) est désactivée,
  car elle refusait aussi les vrais clics de la main tournée vers la gauche de l'écran.
  Pistes à l'étude : protocole v4 de `record_gestures.py`.

**Pointage** (`pointer` dans `gestures.yaml`) :

- **Absolu (par défaut)** : une **zone d'interaction** de l'image (par défaut 15 %..85 % en
  largeur, 20 %..80 % en hauteur) correspond à tout l'écran. Elle est dessinée en bleu clair
  dans la fenêtre de debug : y garder la main. Hors zone, le curseur reste collé au bord.
- **Main baissée = veille** : on n'active, et on ne commence un pincement, que main dans la
  zone. Une main posée sous la zone pendant 0,5 s remet AirDesk en veille.
  Le curseur ne se désynchronise jamais de la main et n'est jamais figé : c'est le clic qui
  est épinglé au point du contact.
- **Relatif** (`mode: relative`) : comme un pavé tactile, la main déplace le curseur.
- **Plusieurs écrans** : en absolu, seul l'**écran principal** est couvert
  (`screen: primary`) ; les autres écrans ne sont pas accessibles. `screen: all` couvre le
  rectangle qui englobe tous les écrans, mais si les écrans n'ont pas la même taille ou sont
  décalés (ex. un écran vertical à côté d'un écran horizontal), ce rectangle contient des
  zones sans écran où le curseur bute. Pour passer souvent d'un écran à l'autre, préférer le
  mode relatif.
- **Échelle d'affichage** : avec une échelle Windows différente de 100 % (125 %, 150 %...),
  un décalage entre la position visée et le curseur est possible.
- Le filtre 1€ se règle séparément pour chaque mode (`filter.absolute`, `filter.relative`) :
  en absolu, le bruit de la main est plus amplifié. `airdesk --log` puis
  `python scripts/analyse_log.py` mesurent le tremblement du curseur main immobile
  (objectif < 2 px).

**Deux mains** : la **main dominante** (`hand.preferred`, droite par défaut ; `airdesk
--hand left` pour un gaucher, la ligne de commande prime) pilote dès qu'elle est visible.
L'autre main ne pilote que si la dominante est **absente**, et seulement après avoir fait
elle-même le geste d'activation (main ouverte dans la zone). Si la dominante revient et fait
le geste d'activation, elle reprend la main (un glisser de l'autre main est relâché) ; posée
au repos dans le champ, elle ne coupe pas l'autre main. Tant que l'autre main pilote,
AirDesk cherche 2 mains à chaque image (≈ 10 ms de plus) pour voir revenir la dominante.
Les gestes sont les mêmes avec les deux mains.

**Fluidité** : chercher 2 mains coûte cher (≈ 19 ms par image au lieu de 9), mais en mode
1 main MediaPipe ne renvoie qu'une main, parfois la mauvaise. AirDesk passe en 2 mains dès
qu'une main non pilote est vue (ou après `hand.search_after_lost_frames` images sans main
pilote une fois actif), y reste tant que deux mains sont dans le champ, et ne revient en
1 main qu'après `hand.two_hands_hold_ms` sans deuxième main (au plus une bascule par
`two_hands_hold_ms`). Au démarrage, un
avertissement s'affiche si la caméra donne moins de 25 images/s (souvent : pièce trop
sombre).

## Installation

Prérequis : **Python 3.10 à 3.12** (MediaPipe ne suit pas toujours la dernière version) et une webcam.

```bash
git clone https://github.com/TerryGyselings/AirDesk.git
cd AirDesk
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

Pour vérifier qu'on est bien dans le venv : `where python` (Windows) ou `which python`
(macOS / Linux). La première ligne doit pointer vers `...\.venv\Scripts\python.exe`
(ou `.venv/bin/python`). Si elle pointe vers le Python du système, réactiver le venv.

Au premier lancement, le modèle MediaPipe (environ 8 Mo) est téléchargé dans `models/`.

**Placer la caméra** : la main doit rester **entière dans l'image** dans toutes les positions
de travail, y compris quand elle est basse et détendue (bras posé, coude près du corps).
Une caméra fixée en haut de l'écran voit mal le bas : la main sort par le bas de l'image dès
qu'on vise le bas de l'écran confortablement. Préférer une caméra **plus basse** (posée sur
le bureau ou sur un petit support devant l'écran) ou **inclinée vers le bas**, à 40-70 cm de
la main. Vérifier dans la fenêtre de debug : en bougeant la main dans sa position de travail
habituelle, le poignet doit rester visible.

## Lancer

```bash
airdesk --dry-run     # conseillé au début : la vraie souris n'est pas touchée
airdesk --hand left   # main gauche dominante
airdesk               # pilote la vraie souris
airdesk --camera 1    # autre webcam
airdesk --width 640 --height 480   # résolution demandée (défaut : 1280x720)
airdesk --backend dshow            # forcer l'API vidéo : dshow, msmf, avfoundation, v4l2, any
airdesk --dry-run --log            # enregistre les mesures dans data/logs/ (voir « Mesures »)
```

`q` ou `Échap` dans la fenêtre de debug pour quitter.

Au démarrage, AirDesk affiche la caméra réellement utilisée, par exemple
`Caméra 1 : backend DSHOW, 640x480 YUY2, 29.4 images/s mesurées`, précédée des essais écartés.

## Réglages propres à la machine (`config/local.yaml`)

Le bon index de caméra, le backend et la résolution dépendent de chaque ordinateur. On les
enregistre une fois pour toutes dans `config/local.yaml`, **non versionné** (ignoré par git) :

```bash
python scripts/check_camera.py --save   # diagnostic + écrit la 1re combinaison qui marche
airdesk --dry-run                       # utilise directement cette caméra
```

Ou à la main : copier [`config/local.example.yaml`](config/local.example.yaml) en
`config/local.yaml` et l'adapter. Ordre de priorité, du plus fort au plus faible :

1. options de la ligne de commande (`--camera`, `--backend`, `--width`, `--height`) ;
2. `config/local.yaml` (peut aussi surcharger un seuil de geste pour cette machine) ;
3. `config/gestures.yaml` (commun à l'équipe) ;
4. valeurs par défaut du code.

Exemple mesuré (webcam C920 à l'index 1) : ouverture en 2,7 s avec `local.yaml`, contre 11,9 s
en essayant toutes les combinaisons.

## Mesures (pour régler les seuils)

```bash
airdesk --dry-run --log            # faire quelques clics et glisser, puis q
python scripts/analyse_log.py      # analyse le log le plus récent
```

`--log` écrit dans `data/logs/` (ignoré par git) deux fichiers par session :

- `AAAA-MM-JJ_HH-MM-SS.csv` : une ligne par image : horodatage, main présente, `pinch_ratio`,
  doigts tendus, extension de chaque doigt en 2D et 3D, doigts repliés, `pinch_ratio_3d`,
  vitesse de fermeture des doigts (`closing_speed`, `closing_speed_3d`), état, événements
  émis, temps de traitement, **`entry_block`** (pourquoi un pincement ne peut pas commencer :
  `veille`, `hors_zone`, `ratio`, `paume`, `autres_doigts`...), **`tracker_hands`** (1 ou
  2 mains demandées à MediaPipe), **`contact_ms`** (instant du contact des doigts, sur
  l'image du geste émis), **`pin_kind`** et **`pin_offset_px`** (clic épinglé : type et
  écart en pixels entre la main et le point épinglé). Les anciens logs ont aussi
  `anchor_distance` (ancien glisser par déplacement, supprimé). Depuis le 2026-12-22 : `pinch_middle`,
  `pinch_middle_3d`, `closing_speed_middle`, **`gesture`** (geste émis à l'image : clic,
  double-clic, clic droit, glisser), **`decision_ms`** (contact → geste), **`ambiguous`**
  (la décision a attendu), `pilot_side` et `takeover` (main qui pilote, reprise par la
  dominante). **Aucune image** (RGPD) ;
- `AAAA-MM-JJ_HH-MM-SS.json` : les réglages en vigueur (config complète fusionnée, version,
  commit git et modifications non commitées, système, caméra réellement ouverte).

`analyse_log.py` affiche le nombre de chaque geste, la latence contact → geste par geste,
les cas ambigus et ce qu'ils sont devenus, la durée des pincements pouce-index sur place
(pour régler `long_press_ms`, avec le nombre de doubles-clics que donnerait chaque seuil),
puis les images/s, le temps de traitement (moyenne et 95e percentile,
puis séparément en mode 1 main et 2 mains, pour localiser les pics), le nombre de clics et
de glisser, la **latence contact → Press/Click** (moyenne et P95 ; estimée depuis
`pinch_ratio` pour les anciens logs), pour les anciens logs du mode press le déplacement de la main pendant les
clics (pour régler `drag_threshold`), le saut du curseur au début de chaque glisser, la
répartition des écarts des clics épinglés, le rejeu de `release_rise` (ruptures de glisser
et appuis de clic coupés pour 0,12 / 0,15 / 0,18), pour
chaque pincement sans issue la raison du refus (`entry_block`), puis la durée de chaque
pincement avec un histogramme texte
et la position de `click_max_ms`. Les durées sont calculées à partir de `pinch_ratio` et des
seuils `enter`/`exit` lus dans le `.json` du log, et non à partir des états de la machine,
qui dépendent justement de `click_max_ms`.

## Défilement à deux doigts

Posture : **index et majeur tendus** (collés ou légèrement écartés), annulaire et
auriculaire repliés, **pouce replié ou sur le côté, loin des deux doigts**. On entre depuis
l'état actif après `enter_frames` images de posture stable, **main lente**
(`max_entry_speed` : une main ouverte qui pointe vite replie à moitié ses derniers doigts) ;
on sort en quittant la posture (`exit_grace_ms`) ou dès que le pouce touche l'index ou le
majeur (pouce + index + majeur = pincement à trois doigts = **glisser**).

Le contenu **suit le déplacement de la main**, comme sur un pavé tactile. **Pour enchaîner
des traits** dans le même sens : faire le trait en posture deux doigts, puis **ouvrir la
main pour revenir**, et reprendre la posture. Garder la posture en revenant fait défiler
**en arrière**. Ne jamais revenir en rapprochant le pouce : pouce + index + majeur, c'est un
glisser. Pendant `clutch_window_ms` (1,5 s) après une sortie, la condition de vitesse ne
s'applique pas : on peut revenir vite. La reprise repart d'un nouveau point d'ancrage, sans
saut.

**Après un défilement**, aucun pincement n'est accepté pendant `post_exit_block_ms`
(400 ms) : en relâchant la posture après un trait vers le bas, les doigts se replient vers
le pouce, ce qui ressemblait à un glisser. Le délai « main baissée = veille » (`rest_ms`)
ne court pas pendant le défilement : un trait qui finit en bas de l'image ne met plus en
veille. L'axe horizontal a son propre gain (`gain_horizontal`, 1,5 fois `gain`) : dans un
tableur, un cran horizontal déplace moins de colonnes qu'un cran vertical de lignes.

**Vertical à la molette, horizontal aux flèches** (par défaut ; démarrage : « Défilement à
deux doigts : vertical molette, horizontal flèches »). PowerPoint en diaporama et Canva
ignorent la molette mais suivent les flèches du clavier. **Une diapositive par trait** :
une seule flèche par entrée en défilement, quand le trait atteint `arrow_trigger` (0,2 taille
de main) ; main vers la gauche → flèche droite (diapositive suivante), main vers la droite →
flèche gauche. Pour la diapositive suivante, **ouvrir la main** (débrayage), revenir, refaire
le trait ; un retour en gardant la posture n'envoie rien. `arrows_per_stroke: false` revient
à une flèche par `arrow_step` (0,25 taille de main) de parcours. **Effets de bord** : dans un
tableur, les flèches déplacent la cellule active (au lieu de faire défiler la feuille) ;
dans un champ de texte, elles déplacent le curseur de saisie. Pour revenir à la molette
horizontale : `scroll.horizontal_output: wheel` (dans `config/local.yaml`, par exemple).
Le vertical peut aussi passer aux flèches (`vertical_output: arrows`).

Sens naturel (`natural` : main vers le haut = contenu qui monte), axe
choisi au premier mouvement net (`axis_lock_distance`) et changé si la main part franchement
dans l'autre direction (`relock_ratio`), et **le curseur suit toujours la main**
(`freeze_cursor: false`). Sous Windows, molette haute résolution (`SendInput`, fractions de
cran) ; ailleurs, pynput par crans. Seuils de posture réglés sur le protocole v6 (journal du
2026-12-22).

```bash
python scripts/record_gestures.py --participant P01 --protocol 6     # ~5 min, guidé
python scripts/analyse_defilement.py data/datasets/AAAA-MM-JJ_HH-MM-SS.csv
```

## Protocole v5 : les trois pincements (main droite et main gauche)

```bash
python scripts/record_gestures.py --participant P01 --protocol 5     # ~5 min, guidé
python scripts/analyse_vocabulaire.py data/datasets/AAAA-MM-JJ_HH-MM-SS.csv
```

9 séquences de 10 s par main (droite, pause pour changer de main, puis gauche, avec 4
séquences de plus où la main gauche vise la DROITE, son côté « profil ») : pouce-index
répétés au centre et en visant la gauche, pouce-majeur idem, trois doigts répétés idem, trois
doigts maintenus en déplaçant la main, poing, main au repos à gauche. `analyse_vocabulaire.py`
affiche les distances et la vitesse de fermeture du majeur **au contact** avec les seuils
proposés (marge P5 / P95 et Youden, en 2D et en 3D), la part des trois doigts et des poings
acceptés par chaque garde anti-poing (`three_finger_guard` : `free` ou `pinching`), et la
**matrice de confusion** des trois gestes par main et par position, par rejeu de la vraie
machine à états, pour la configuration actuelle et 8 variantes. Il accepte aussi les sessions
v4 (pouce-index seul, main droite).

## Jeux de données étiquetés (poing contre pincement)

Problème étudié : un poing fermé pose le pouce sur l'index replié, ce que `pinch_ratio` seul
prend pour un pincement (« Midas touch »). Pour choisir une règle à partir de mesures :

```bash
python scripts/record_gestures.py --participant P01     # ~2 min, guidé à l'écran
python scripts/analyse_gestures.py data/datasets/A.csv data/datasets/B.csv --test data/datasets/C.csv
```

- `record_gestures.py` enchaîne 8 séquences de 10 s (main ouverte, pincements répétés au
  métronome, pincement maintenu, poing, poing qui s'ouvre et se ferme, main relâchée, gestes
  parasites, pincements index vers la caméra), avec un compte à rebours de 3 s. Il écrit dans
  `data/datasets/` (ignoré par git) l'étiquette, les descripteurs et les 21 points normalisés
  de chaque image, plus un `.json` des réglages. **Aucune image** ; `--participant` est un code
  pseudonyme, jamais un nom.
- `analyse_gestures.py` donne, par étiquette, les distributions de `pinch_ratio` et des
  extensions de doigts, compare les règles A, B, C, D (et leurs versions 3D) avec une
  matrice de confusion, et propose des seuils avec leur marge. Il simule ensuite les
  **épisodes** de pincement (ce que ressent l'utilisateur) pour plusieurs valeurs de `exit` et
  de délai de relâchement : ruptures d'un glisser, faux clics, faux glisser, pincements
  répétés détectés, et recommande la meilleure configuration. Les seuils sont appris sur les
  fichiers d'entraînement et évalués sur le fichier `--test` ; sans `--test`, les résultats
  sont optimistes. Le pincement « index vers la caméra » est hors vocabulaire (information).
  La configuration est choisie sur l'entraînement seulement, le test ne sert qu'à vérifier.
  Options : `--sweep-csv data/analyses/balayage.csv` (toutes les configurations),
  `--ruptures-non-fiables` (si le pincement maintenu a pu être relâché pendant l'enregistrement).
- Mesures de pincement comparées : `pinch_ratio` (pouce → bout de l'index) et `pinch_seg`
  (pouce → dernière phalange de l'index, variante `pinch_seg_68` sur deux phalanges).
- Protocole v2 de `record_gestures.py` : consigne du pincement maintenu précisée (doigts
  collés, petits mouvements lents) et position / vitesse du poignet enregistrées.
  Protocole v3 : séquence négative `main_repos_profil` (main détendue de côté, pouce contre
  l'index) et orientation de la paume (`palm_width`, `palm_facing`), pour régler
  `min_palm_width`.
  Protocole v4 : main tournée vers la **gauche** de l'écran (en pointage absolu, l'avant-bras
  pivote et la main passe de profil) : `pincements_repetes_gauche` (positif),
  `main_repos_profil_gauche` et `va_et_vient_gauche` (négatifs, un aller-retour toutes les
  2 s). L'analyse compare, au moment où les doigts passent sous `enter`, `pinch_ratio`,
  `pinch_ratio_3d`, la vitesse de fermeture (2D et 3D) et `palm_width`, et les règles A, D,
  E (D en 3D), F et F3D (D + fermeture minimale).
- **Configuration en service** (`config/gestures.yaml`) : **règle F à l'essai** (D + doigts
  qui se ferment au contact, `min_closing_speed` 0,4, exemption de 300 ms après un
  relâchement pour la 2e tape d'un double-clic), mesure `ratio`, enter 0,25 / exit 0,40,
  délai de relâchement 66 ms, sans sortie sur repli. Repli : `rule: D`. `rule: A` et
  `release_grace_ms: 0` redonnent le comportement d'origine, pour comparer.
- Descripteur clé, l'**extension** d'un doigt : distance bout du doigt → centre de la paume,
  divisée par la taille de la main (tendu ≈ 1,5, replié ≈ 0,4). Calculée en 2D et en 3D :
  un index pointé vers la caméra paraît court en 2D (perspective).
- Les nouveaux paramètres (`pinch.rule`, `min_index_extension`, `fingers.folded_below`...) sont
  dans `config/gestures.yaml` mais **pas encore utilisés** par la machine à états.

## Dépannage de la caméra

**Diagnostic** : `python scripts/check_camera.py` teste les index 0 à 3, chaque backend du
système et deux résolutions, puis affiche pour chaque combinaison la résolution obtenue, le
format, les images/s mesurées, la luminosité moyenne et un verdict. Aucune image n'est enregistrée.

| Symptôme | Cause probable | Que faire |
| --- | --- | --- |
| Image noire | Mauvais index (carte d'acquisition, caméra infrarouge) ou backend MSMF | `check_camera.py`, puis `--camera N` |
| Image figée | Caméra virtuelle éteinte (OBS Virtual Camera...) | Choisir un autre index |
| Démarrage long (~10 s), puis 640x480 | Webcam trop lente en 1280x720 (format YUY2) et MSMF bloqué | `python scripts/check_camera.py --save` : démarrage en ~3 s |
| « Impossible d'obtenir une image » | Caméra prise par une autre appli, ou accès refusé | Fermer Teams/Zoom/Discord/navigateur ; voir autorisations ci-dessous |

Ce que fait AirDesk à l'ouverture : il essaie les backends du système dans l'ordre
(Windows : DirectShow puis Media Foundation ; macOS : AVFoundation ; Linux : V4L2), lit
10 images de « chauffe » et rejette l'essai si l'image est noire, figée, ou à moins de
20 images/s en 1280x720. Il passe alors au backend suivant, puis à 640x480. Chaque essai est
limité à 5 s, car certains pilotes (MSMF) bloquent indéfiniment.

Autorisations :
- **Windows** : *Paramètres > Confidentialité et sécurité > Caméra* : activer l'accès à la
  caméra **et** « Autoriser les applications de bureau à accéder à la caméra ».
- **macOS** : *Réglages Système > Confidentialité et sécurité > Caméra* : autoriser le terminal.
- **Linux** : l'utilisateur doit appartenir au groupe `video` (`ls -l /dev/video*`).

## Compatibilité

| Système | État | Remarque |
| --- | --- | --- |
| Windows 10/11 | ✅ | Aucun réglage |
| macOS | ✅ | Autoriser le terminal dans *Réglages Système > Confidentialité et sécurité > Accessibilité* (et *Caméra*) |
| Linux X11 | ✅ | — |
| Linux Wayland | ⚠️ | L'injection d'événements souris est bloquée : ouvrir une session « Xorg » à l'écran de connexion |

## Tests

```bash
pytest          # tests unitaires (pas besoin de webcam)
ruff check .    # style et erreurs courantes
```

## Architecture

```
src/airdesk/
├── capture/         1. webcam (OpenCV) : choix du backend, détection d'image noire, repli
├── perception/      2. squelette des mains (MediaPipe, 2 mains) + filtre 1€
├── interpretation/  3. descripteurs, règles de pincement, choix de la main, zone -> écran,
│                       machine à états
├── actuator/        4. actions sur le système (souris via pynput, écrans via PyMonCtl)
├── ui/              5. retour visuel (fenêtre de debug)
├── app.py           boucle principale qui relie les couches
├── config.py        réglages : gestures.yaml + local.yaml + ligne de commande
├── session_log.py   écriture des mesures (--log)
├── log_analysis.py  analyse des mesures (utilisé par scripts/analyse_log.py)
└── gesture_analysis.py  analyse des jeux de données étiquetés (règles de pincement)

scripts/
├── check_camera.py      diagnostic des webcams (--save : écrit config/local.yaml)
├── analyse_log.py       résumé et histogramme d'un log
├── record_gestures.py   enregistrement guidé de gestes étiquetés
└── analyse_gestures.py  comparaison des règles de pincement, seuils proposés
```

Chaque couche ne dépend que de celles du dessus : la machine à états, par exemple, ne connaît ni la caméra ni la souris, ce qui permet de la tester sans matériel.

## Feuille de route

- [x] v0.1 — pointage, clic, glisser
- [ ] Défilement (deux doigts) et changement de fenêtre (balayage)
- [ ] Gestion directe des fenêtres (PyWinCtl) : agrandir, réduire, fermer
- [ ] Overlay transparent de retour visuel (PyQt6)
- [ ] Banc de mesure : latence, faux positifs, tâche de Fitts ISO 9241-411

## Références principales

- Zhang et al. (2020). *MediaPipe Hands: On-device Real-time Hand Tracking*. arXiv:2006.10214
- Casiez, Roussel & Vogel (2012). *1€ Filter*. CHI '12. doi:10.1145/2207676.2208639
- Jacob (1991). *What You Look At Is What You Get* (problème du « Midas touch »). ACM TOIS. doi:10.1145/123078.128728
- Hincapié-Ramos et al. (2014). *Consumed Endurance* (fatigue du bras). CHI '14. doi:10.1145/2556288.2557130
