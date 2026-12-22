# Journal de bord

Une entrée par séance ou par décision importante : date, ce qui a été fait, ce qui a été mesuré, ce qui bloque.
Ce journal sert de matière première au rapport final.

## 2026-11-24 — Base du projet (v0.1)

- Choix de la pile : Python + MediaPipe Hand Landmarker + OpenCV + pynput, un seul programme
  pour les 5 couches de l'architecture (voir rapport, section 4).
- Écarté pour l'instant : partir de gesture-synth (TypeScript, navigateur) — un navigateur ne peut
  pas piloter la souris ni les fenêtres du système, et le dépôt n'a pas de licence.
- Implémenté : suivi de la main, filtre 1€, machine à états (veille / actif / pincement / glisser),
  pointage relatif, clic et glisser par pincement, fenêtre de debug.
- 16 tests unitaires (filtre, descripteurs, machine à états), sans webcam.
- À faire : premier essai réel sur Windows et macOS, mesurer images/s et latence, régler les seuils.

## 2026-11-24 — Ouverture fiable de la caméra (Windows)

- Symptôme : fenêtre de debug noire sous Windows 11, aucune main détectée.
- Diagnostic (`scripts/check_camera.py`, 4 index × DSHOW/MSMF × 1280x720/640x480) :
  - index 0 = carte d'acquisition Elgato HD60 S+ (1920x1080 à 60 i/s imposés, image noire
    sans source HDMI) : c'est elle qu'ouvrait AirDesk par défaut, d'où l'écran noir ;
  - index 1 = webcam Logitech C920 : DSHOW reste en YUY2 (MJPG ignoré, quel que soit l'ordre
    de réglage) → 10 i/s en 1280x720, 30 i/s en 640x480 ; MSMF bloque indéfiniment ;
  - index 2 = OBS Virtual Camera éteinte : image fixe (écart entre images = 0,000).
- Décisions :
  - backend choisi selon l'OS, DirectShow en premier sous Windows ; MJPG demandé avec DSHOW ;
  - chaque essai dans un thread avec délai de 5 s (un appel bloqué dans le pilote ne peut pas
    être interrompu depuis Python) ; vérifié : DSHOW fonctionne encore après un blocage MSMF ;
  - essai rejeté si image noire (luminosité < 5/255), figée (écart moyen < 0,5 ; bruit de
    capteur mesuré ≈ 2,4 sur la C920) ou < 20 i/s en 1280x720 ;
  - ordre de repli : backend suivant, puis 640x480 ;
  - en cas d'échec total, recherche des autres index pour suggérer celui qui marche.
- Mesure : avec la C920, ouverture automatique en ~12 s (720p trop lent ~4 s + MSMF bloqué 5 s
  + 640x480 ~3 s) ; ~3 s avec `--width 640 --height 480 --backend dshow`.
- À faire : vérifier si 640x480 suffit à la précision du suivi ; essayer MJPG avec un autre
  pilote (Logitech) ou un autre backend pour retrouver le 720p à 30 i/s.

## 2026-11-24 — Dépôt git, réglages par machine, journal de mesures

- Dépôt git initialisé et poussé sur GitHub (un seul commit de départ : l'archive v0.1
  d'origine n'était pas disponible pour séparer la base du travail caméra).
- Réglages par machine dans `config/local.yaml` (non versionné), priorité :
  ligne de commande > local.yaml > gestures.yaml > défauts. `check_camera.py --save` l'écrit.
  Mesure : ouverture de la C920 en 2,7 s au lieu de 11,9 s.
- `airdesk --log` : un CSV par session (une ligne par image, aucune image enregistrée) et un
  JSON des réglages (config fusionnée, version, commit + modifications non commitées, système,
  caméra). Sans ce JSON, un log ne dit plus avec quels seuils il a été mesuré.
- Durée d'un pincement calculée depuis `pinch_ratio` et l'hystérésis enter/exit, et non depuis
  les états de la machine : ceux-ci dépendent de `click_max_ms`, le seuil qu'on veut régler.
  L'issue observée (clic / glisser) est gardée à côté pour comparer.
- Premier log réel (10 s, sans main) : 30,1 i/s, traitement 11,2 ms en moyenne, 11,8 ms au
  95e percentile.
- À faire : sessions de mesure avec plusieurs utilisateurs (clics volontaires puis glisser)
  pour fixer `click_max_ms` et `pinch.enter/exit`.

## 2026-11-24 — Poing pris pour un pincement : outillage de mesure

- Constat en réel : poing fermé = pouce posé sur l'index replié → `pinch_ratio` petit →
  clics et glisser involontaires (« Midas touch », Jacob 1991).
- Nouveau descripteur, l'extension d'un doigt : distance bout → centre de la paume (moyenne
  des points 0, 5, 9, 13, 17), divisée par la taille de la main. Insensible à la position, à
  la rotation et à la distance. Sur main synthétique : tendu ≈ 1,5, replié ≈ 0,4.
- Calculée en 2D et en 3D : un index pointé vers la caméra paraît court en 2D
  (raccourcissement de perspective). La 3D utilise z de MediaPipe, à l'échelle de x.
- Unités : MediaPipe divise x par la largeur et y par la hauteur de l'image. En 640x480, sans
  correction, une main tournée de 90° change de proportions (1,48 contre 1,54 sur la main de
  test). Les extensions sont donc calculées en unités homogènes (x et z multipliés par
  largeur/hauteur). Décision en attente : `pinch_ratio` et `extended_fingers` n'ont PAS cette
  correction, pour ne pas changer le comportement actuel ; à revoir avec la nouvelle règle.
- Règles candidates (`interpretation/pinch_rules.py`) : A = actuelle, B = A + index tendu,
  C = B + au moins un autre doigt non replié, B3D / C3D. Paramètres préparés dans
  gestures.yaml, **non branchés** sur la machine à états : décision après mesures.
- Protocole : `scripts/record_gestures.py`, 8 séquences étiquetées de 10 s ; pincements
  répétés au métronome (1 par seconde) pour connaître le nombre attendu.
- Analyse : distributions par étiquette ; matrices de confusion image par image (positif =
  pincement maintenu sans sa première seconde) ; épisodes avec hystérésis pour les séquences
  au métronome ; seuil proposé = milieu entre P95 des négatifs et P5 des positifs (marge =
  écart), vérifié par l'indice de Youden (Youden, 1950). Seuils appris sur l'entraînement,
  évalués sur un fichier de test séparé.
- Essai technique : 8 séquences enregistrées et analysées de bout en bout (sans main devant la
  caméra), puis supprimées.
- À faire : enregistrer (plusieurs sessions, plusieurs participants), analyser, puis choisir
  la règle et ses seuils.

## 2026-11-24 — Règle D, métriques par épisode (2 sessions de P01)

- Données : entraînement 16-00-54, test 16-03-49, même participant (P01) : le test mesure la
  stabilité d'une séance à l'autre, pas la généralisation à une autre personne. Main deux
  fois plus petite au test (hand_size médiane 0,116 contre 0,212) : assis plus loin.
- Constats image par image (seuils appris sur l'entraînement) :
  - `ext_autres_max` sépare poing et pincement (marge +0,26, seuil 0,87 ; 3D : +0,22, 0,91) ;
    l'extension de l'index non (chevauchement : l'index se plie pour pincer) ;
  - B / C : rappel test 35-37 % ; D : 58 % (A : 69 %), 7 faux positifs sur 299 images de poing
    au test contre 126 pour A.
- Décision : le pincement « index vers la caméra » (autres doigts repliés) sort du vocabulaire.
- Nouvelle règle D (et D3D) = A + au moins un doigt parmi majeur/annulaire/auriculaire non
  replié, sans condition sur l'index.
- Garde-fou de taille de main (hand_size / médiane des 2 s précédentes) : **réfuté**. Les
  images « décrochées » du pincement maintenu ont une taille de main normale (P95 du rapport
  1,13 contre P5 0,94 pour les images saines, J = 0). Code conservé, désactivé (0).
- Les « ruptures » du pincement maintenu sont des plages de 0,6 à 0,8 s avec pinch_ratio
  ≈ 0,9-1,0, taille de main normale, doigts tendus, à intervalle régulier (~2,5 s) : soit de
  vraies réouvertures pendant le déplacement, soit un décrochage du pouce lié au mouvement.
  Un délai de relâchement (66-150 ms) ne les absorbe pas. À éclaircir (question posée ; le jeu
  de données ne garde pas la position absolue de la main, donc pas la vitesse).
- Métriques par épisode (simulation fidèle à la machine : une image sans main ne relâche pas,
  seule une absence > 1 s le fait) : aucune configuration (A/D/D3D × exit 0,40/0,50 × délai
  0/66/100/150 ms) n'atteint 0 faux glisser et ≤ 1 faux clic au test.
- Cause principale des faux glisser de D : la sortie ne regarde que pinch_ratio. Un poing
  entré par erreur (un doigt dépasse un instant le seuil) reste « pincé » 5,9 s. Piste :
  appliquer aussi la condition « autre doigt ouvert » pour rester en pincement. Autre source :
  main relâchée avec pinch_ratio ≈ 0,3-0,4, entre enter et exit.
- Rien n'est branché sur la machine à états.

## 2026-11-24 — pinch_seg, sortie sur repli, sélection sur l'entraînement

- Réponse de P01 sur le pincement maintenu : « pas sûr » d'avoir gardé le pincement tout le
  long. Les ruptures de ces deux fichiers sont donc traitées comme non fiables
  (`--ruptures-non-fiables`) : affichées, mais hors classement. Consigne de
  record_gestures.py précisée (doigts collés, petits mouvements lents, sans revenir en
  arrière) ; protocole v2, qui enregistre aussi la position et la vitesse du poignet (en
  tailles de main par seconde) pour relier les ruptures aux mouvements rapides.
- Méthode : filtres et classement sur l'ENTRAÎNEMENT seulement. Avec 180 configurations,
  choisir d'après le test reviendrait à régler les paramètres sur le test, qui ne mesurerait
  plus rien ; le test sert uniquement à vérifier le choix.
- `pinch_seg` (pouce -> segment 7-8 de l'index) et `pinch_seg_68` (segment 6-8), recalculés
  à partir des points enregistrés. Distributions proches de pinch_ratio ; seg68 est plus
  petite sur le poing (P95 0,25 contre 0,40), ce qui rapproche le poing du pincement.
  Hypothèse « moins de ruptures » non confirmée sur ces fichiers (ruptures identiques,
  3 / 5), mais ces ruptures ne sont pas fiables : à refaire avec le protocole v2.
- Sortie sur repli (`exit_on_fold`) : supprime les faux glisser au test (D, ratio, 0,25 /
  0,40, 66 ms : 3 -> 0), mais coupe les longs faux épisodes en courts (faux clics 6 -> 9) et
  ajoute des ruptures au test (5 -> 8).
- Résultat : aucune des 180 configurations n'atteint 0 faux glisser ET au plus 1 faux clic
  sur l'entraînement (au mieux 4 faux clics). Configuration d'origine : 16 faux clics et
  8 faux glisser à l'entraînement.
- Décision (P01) : brancher malgré tout la 1re configuration du classement, D, ratio,
  enter 0,25 / exit 0,40, délai 66 ms, sans sortie sur repli. Chiffres entraînement / test :
  faux clics 4 / 6, faux glisser 0 / 3, répétés 8/10 / 9/10, contre 16 / 11 faux clics et
  8 / 11 faux glisser pour la configuration d'origine. folded_below = 0,87 (appris).
- Branchement : la machine à états délègue l'entrée / sortie du pincement à PinchHysteresis
  (même code que l'analyse). `rule: A` + `release_grace_ms: 0` redonne l'ancien comportement
  (tests d'origine inchangés). Démarrage réel vérifié sans erreur ; pas encore testé en usage.
- À faire : sessions protocole v2 (plusieurs participants), puis réévaluer pinch_seg,
  exit_on_fold et le délai sur des ruptures fiables, et relier les ruptures à la vitesse du
  poignet.

## 2026-11-24 — Premier usage réel : paume de profil, pointage absolu, choix de la main

Retour d'usage réel de P01 (sans --dry-run) : « ça marche bien », avec trois défauts.

1. **Main de profil au repos = faux clic / glisser.** Au repos, main de côté, le pouce
   rejoint l'index et les autres doigts sont à moitié ouverts : la règle D accepte.
   - Descripteurs ajoutés : `palm_width` (distance 5 -> 17 / taille de main, 2D homogène)
     et `palm_facing` (|composante z| de la normale (P5−P0) × (P17−P0)).
   - Condition d'entrée `require_palm_facing` + `min_palm_width`, et nouvelle séquence
     négative `main_repos_profil` (protocole v3).
   - **Surprise des mesures** : les vrais pincements « OK » de P01 ont une paume étroite
     (palm_width médiane 0,46, P5 0,26 ; main synthétique de face : 0,80). La valeur
     provisoire synthétique de 0,40 rejetait 22 % / 35 % des images de pincement maintenu
     et faisait tomber les pincements répétés de 9/10 à 5/10 au test. **Décision (P01) :
     0,22**, sous le P5 des vrais pincements ; elle écarte encore une main franchement de
     profil (synthétique à 80° : 0,14). À régler avec une session v3.
   - Sur les anciens fichiers, ni palm_width ni palm_facing ne séparent pincement et
     négatifs (J ≈ 0). C'est attendu : ils n'ont pas de séquence de main de profil.
2. **Désynchronisation main / curseur** (pointage relatif) : nouveau pointage **absolu** par
   défaut. La zone d'interaction (15 %..85 % × 15 %..75 % de l'image) est projetée sur
   l'écran principal (PyMonCtl ; pywinctl.getScreenSize est déprécié), et collée aux bords
   hors zone. Le curseur reste figé pendant un pincement court.
   - Tremblement : en absolu, 1 px caméra ≈ 5,7 px écran (contre 3,75 en relatif). Filtre 1€
     réglé par mode ; valeur de départ en absolu min_cutoff 0,5 (au lieu de 1,0), car pour
     un passe-bas et un bruit blanc, l'écart-type restant varie comme √(coupure)
     (Casiez et al., 2012).
   - Mesure ajoutée : position du curseur et vitesse du poignet dans `--log` ;
     `analyse_log.py` donne l'écart-type du curseur pendant les périodes immobiles
     (≥ 1 s, poignet < 0,5 taille de main/s). Objectif < 2 px, **pas encore mesuré**.
   - Multi-écrans : `pointer.screen: primary | all`. Limite : le rectangle englobant de
     deux écrans de formats différents contient des zones sans écran.
3. **Suivi de la mauvaise main** : 2 mains détectées. En veille, on prend la main qui fait le
   geste d'activation (préférence `hand.preferred`). Une fois actif, on suit la main par
   continuité (poignet le plus proche, saut maximal de 1,5 taille de main), et l'autre est
   ignorée. Le verrou saute au retour en veille.
   - **Latéralité MediaPipe inversée** avec notre image en miroir : sur 2 sessions main
     droite, « Left » sur 97 % des images. Corrigé à un seul endroit
     (`hand_tracker.user_side`).
- Vérifié : 178 tests ; démarrage réel sans erreur (écran 2560x1440 détecté, colonnes du
  log). **Pas encore testé en usage réel** : pointage absolu, deux mains, main de profil.

## 2026-11-24 — Deuxième essai réel : zone, main baissée, rôles des mains, performances

Retour d'usage de P01 (commit 843a220) :
- pointage absolu **précis** (croix d'une fenêtre en 1-2 essais), léger tremblement non
  gênant ; mais **zone inconfortable** (il faut reculer et lever le bras) ;
- main au repos de profil, pouce contre l'index : **encore un clic** avec min_palm_width 0,22 ;
- deux mains : la main activée reste suivie, mais **quand elle sort du champ, l'autre main
  prend le contrôle** ;
- log 17-33-21 : 24 i/s et 18,8 ms de traitement (contre 30 i/s et 9,2 ms), section
  « tremblement » absente, issue « aucune » pour les vrais clics.

Analyses et décisions :
- **Changement de main, cause** (log 17-33-21) : la main droite sort à 43,0 s ; 1 s plus
  tard, veille ; le sélecteur prend la main gauche, à demi fermée, qui **s'ouvre** (4 doigts,
  paume de face 0,96) 300 ms : activation à 44,2 s. Ce n'était pas une erreur de suivi : le
  geste d'activation, trop facile pour une main au repos, pouvait être fait par n'importe
  quelle main. **Décision (P01) : des rôles** (Guiard, 1987, modèle de la chaîne
  cinématique : main dominante pour la précision, main non dominante comme référence).
  Seule la main préférée active et pilote ; l'autre est une main d'appoint, sans effet seule,
  sans rôle dès que la main pilote est perdue (structure prête pour de futurs gestes à deux
  mains, ignorée pour l'instant). Toute activation exige en plus la main ouverte DANS la zone.
- **Main baissée = veille** : pincement seulement dans la zone (`only_in_zone`), veille après
  500 ms sous la zone (`rest_ms`, Release propre si glisser), activation seulement dans la
  zone (`activate_in_zone`, indispensable : sinon une main ouverte posée en bas se
  réactiverait et la machine oscillerait). Règle de conception, indépendante des seuils : elle
  vise aussi la main au repos de profil, souvent basse.
- **Zone** : zone par défaut abaissée de 0,05 (y 0,20..0,80) : en usage réel,
  point de pointage collé en bas 3 % du temps contre 0,15 % en haut, hauteur médiane 0,50.
- **Performances** : avec une main visible, 8,6 ms (modèle 1 main) contre 19,2 ms (modèle 2
  mains). MediaPipe ne suit une main qu'une fois TOUTES les mains demandées trouvées ; sinon
  il relance la détection de paume à chaque image. num_hands étant fixé à la création, deux
  modèles : 2 mains en veille (choisir la main pilote) et après une perte, 1 main une fois
  actif. Le gain n'apparaît qu'une fois actif (en veille, main visible : toujours ≈ 19 ms).
  Caméra à 24,8 i/s en fin de journée : avertissement au démarrage sous 25 i/s.
- **Tremblement, mesure corrigée** : la section s'affichait bien avec le code actuel, mais la
  mesure comptait la dérive lente (médiane 16 px, max 30 px). Désormais : tremblement =
  écart-type autour d'une moyenne glissante. **Le résultat dépend de la fenêtre** : le curseur
  est déjà lissé par le 1€ (coupure 0,5 Hz), son tremblement restant est lent, et une fenêtre
  de 300 ms le prend en partie pour de la dérive (mesure optimiste ; vérifié par un test :
  sinusoïde ±3 px à 1 Hz, 2,1 px mesurés sur 1 s, bien moins sur 300 ms). Objectif jugé sur
  1 s. Log 17-33-21 : **médiane 2,75 px, maximum 4,36 px sur 1 s** (0,45 à 3,3 px sur 300 ms),
  au-dessus de l'objectif de 2 px mais jugé « non gênant » par P01.
- **Issue des clics** : avec release_grace_ms = 66, le clic est émis après la fin mesurée
  sur pinch_ratio ; l'issue est désormais cherchée jusqu'à fin + délai + 1 image. Log
  17-33-21 : les 5 clics et 3 glisser sont retrouvés.
- **Main de profil** : pas de session v3 encore. L'analyse comparative (main_repos_profil
  contre pincement maintenu et répétés ; pinch_ratio, pinch_seg, palm_width, palm_facing,
  ext_autres_max, wrist_y ; marge et Youden dans le meilleur sens) est prête.
  min_palm_width reste à 0,22.
- À faire : étalonnage de la zone par poste, session v3, puis décider de l'indice contre la main de
  profil ; vérifier en réel le gain de fluidité une fois actif.

## 2026-11-24 — Étalonnage de la zone mis de côté

- Deux essais d'étalonnage de la zone d'interaction, tous deux **non concluants en réel** :
  1. 5 s de mouvements libres, zone = percentiles 3-97 : trop court, zone incohérente
     (x 0,05..0,89, y 0,37..0,86). Jamais commité sur main.
  2. Étalonnage guidé (5 cibles en plein écran, capture quand la main est immobile 1 s,
     zone depuis les 4 coins étirée de 3 %, validation avant d'enregistrer) : **les cibles
     bas-gauche et bas-droite ne se valident pas**.
- **Cause : la position de la caméra.** Placée haut, elle voit mal le bas : en position
  confortable pour viser les coins du bas, la main sort du cadre, et aucune capture n'est
  possible. Le problème n'est pas l'algorithme, mais le champ de la caméra par rapport à la
  posture de travail.
- L'étalonnage guidé est conservé sur la branche **`wip/etalonnage-guide`** (commit
  5400355, « non validé en réel : coins bas hors du champ quand la caméra est haute »),
  avec sa logique testée (StillnessDetector, zone_from_corners, center_offset) et son
  affichage plein écran.
- Sur main : zone de l'ancien étalonnage retirée de config/local.yaml ; retour à la zone par
  défaut de gestures.yaml (x 0,15..0,85, y 0,20..0,80).
- Pistes pour plus tard :
  - **conseiller à l'utilisateur** de placer la caméra plus bas (sur le bureau, devant
    l'écran) ou inclinée vers le bas, pour que la main reste dans le champ en position
    basse et détendue (conseil ajouté au README, section Installation) ;
  - **afficher un avertissement** dans la fenêtre de debug (et pendant l'étalonnage) quand
    la main sort par le bas de l'image, ou quand le poignet s'approche du bord bas ;
  - reprendre ensuite l'étalonnage guidé de la branche, une fois la caméra bien placée.

## 2026-11-24 — Essai réel complet ; clic devenu glisser ; main qui pivote vers la gauche

Retour d'usage de P01 (logs 18-19-43 et 18-22-34, commit fb6d299) :
- **OK** : activation, glisser de fenêtre (7/7), croix de fermeture, main baissée = veille,
  poings, gestes parasites, main gauche ignorée. Tremblement médian **1,43 px** sur 1 s
  (objectif < 2 px atteint ; maximum 4,97 px).
- **Constat clé : le pivot de la main vers la gauche.** En pointage absolu, quand la main
  droite va vers la GAUCHE de l'écran, l'avant-bras pivote et la main se retrouve de profil ;
  elle fait alors des clics / pincements involontaires, comme la main au repos de profil. La
  condition sur la paume (palm_width) ne peut donc pas être la solution : elle refuse aussi
  les vrais clics à gauche. Preuve, log 18-19-43 à 82 515 ms : vrai clic à gauche (curseur
  x ≈ 290 px) refusé par la paume (palm_width 0,06-0,15 < 0,22). **`require_palm_facing`
  désactivé.**
- **Clic devenu glisser (79 296 ms, 344 ms < click_max_ms 400).** Cause : en relâchant
  lentement, pinch_ratio oscille autour d'exit (0,3983, 0,4035, 0,3969, 0,4014, 0,3970...) ;
  chaque passage juste sous 0,40 annulait la confirmation du relâchement (66 ms), et le Press
  partait à 422 ms. Corrections : (1) pas de Press pendant qu'un relâchement est en cours de
  confirmation, la durée s'arrêtant au début du relâchement ; (2) un relâchement en cours
  n'est annulé que si la mesure redescend sous exit − 0,05 (`release_cancel_margin`). La
  correction (1) seule ne suffisait pas sur ce cas réel (Press à 469 ms) ; avec (2), la
  séquence réelle donne bien un clic (testé). Contrepartie : pendant un glisser, laisser la
  mesure filer juste au-dessus de 0,40 puis revenir à 0,36 ne rattrape plus le glisser.
- **Pincements refusés sans explication** : 82 515 ms = paume (ci-dessus) ; 95 515 ms =
  AirDesk en veille (main sous la zone). Nouvelle colonne `entry_block` du log, et raison
  affichée par analyse_log.py pour chaque pincement sans issue.
- **Performances** : 24 i/s (caméra), 12,5 ms en moyenne mais 26,6 ms au 95e percentile.
  Colonne `tracker_hands` (1 ou 2 mains demandées) et temps par mode dans analyse_log.py pour
  localiser les pics (hypothèse : images en mode 2 mains, en veille ou après une perte).
- **Hypothèse pour la main de profil**, à tester avec la session v4 :
  - de profil, le pouce passe DEVANT l'index vu de la caméra : pinch_ratio en 2D voit un
    contact qui n'existe pas en profondeur → `pinch_ratio_3d` (z mis à l'échelle de x,
    divisé par la taille de main 3D) ;
  - un vrai pincement FERME activement les doigts, un pivot non → `closing_speed` (baisse de
    pinch_ratio par seconde sur ~200 ms) et `closing_speed_3d` ;
  - règles candidates E (= D avec pinch_ratio_3d), F (= D + closing_speed minimale) et F3D.
    Non branchées : décision après la session v4.
- Protocole v4 : `pincements_repetes_gauche` (positif), `main_repos_profil_gauche` et
  `va_et_vient_gauche` (négatifs, un aller-retour centre ↔ gauche toutes les 2 s, le geste qui
  provoque les faux clics en réel).

## 2026-11-24 — Clic « comme une souris » (mode press) ; moins de mode 2 mains

Retour d'usage (log 18-43-22, commit 1c3379b) : le clic devenu glisser est corrigé (12 clics,
dont 328 et 344 ms, aucun glisser parasite) et les clics à gauche passent. **Mais un délai
est ressenti à chaque clic.**

- **Cause de la latence** : en mode « release », le clic n'est émis qu'au relâchement
  confirmé, soit durée du pincement + release_grace_ms. Estimé depuis pinch_ratio :
  **363 ms en moyenne, 422 ms au P95** entre le contact des doigts et le clic (log 18-43-22),
  sans compter la caméra ni MediaPipe.
- **Décision : `click_mode: press` par défaut**, comme une souris : Press dès que le
  pincement est présent sur `min_press_frames` = 2 images (filtre anti-glitch, une image
  isolée ne produit rien), Release au relâchement confirmé. Le système distingue clic,
  double-clic et glisser. Latence attendue : environ 1 image (≈ 40 ms à 24 i/s).
  `click_mode: release` reste disponible pour comparer, la colonne `contact_ms` du log et
  analyse_log.py mesurent la latence des deux modes.
- **Curseur figé pendant l'appui, puis glisser** : sinon le tremblement de la main pendant
  le pincement déplacerait le clic. Le curseur reste figé tant que la main ne s'est pas
  éloignée du point de contact de plus de `drag_threshold`. Déplacement du poignet pendant
  24 vrais clics (logs 18-19-43, 18-22-34, 18-43-22, en tailles de main) : 20 sous 0,12,
  traîne 0,23 / 0,34 / 0,36 / 0,50. **Choix : 0,15**, à revoir avec la colonne
  `anchor_distance` (en mode press, l'utilisateur sait que le curseur est figé).
  Contrepartie : un clic qui bouge plus que ça (la traîne) devient un petit glisser.
- **Rattrapage au début du glisser** (`drag_catchup_ms: 100`) : en pointage absolu, au
  dépassement du seuil le curseur devrait sauter du point figé à la main (≈ 0,15 taille de
  main, de l'ordre de 100 px, à vérifier : analyse_log.py affiche ce saut pour chaque
  glisser). Il rejoint la main par interpolation linéaire en 100 ms ; 0 = saut direct.
- **Perte de la main ou main baissée, bouton enfoncé** : Release, y compris pendant un
  appui sur place (mode press).
- **Mode 2 mains** : 479 images sur 1106 (43 %) dans le log 18-43-22, dont **435 en veille
  sans aucune main visible**, 24 en veille avec une main, et seulement 20 une fois actif
  (19 juste après une perte). Chercher 2 mains coûte 18,9 ms par image sur un champ vide,
  contre 11 ms pour une main. Nouvelle règle (`TrackerModePolicy`) : en veille, 2 mains
  seulement si une main NON pilote est visible sans la main pilote (pendant 1 s) ; une fois
  actif, seulement après 3 images d'affilée sans main pilote. Essai sans fenêtre, main
  pilote visible en veille : 100 % des images en mode 1 main, 9,1 ms en moyenne (18,4 ms
  avant la règle).
- Correction de l'analyse : le nombre de glisser comptait chaque Press ; il compte désormais
  les passages à l'état « glisser », pour que les clics du mode press (Press + Release) ne
  soient pas comptés comme des glisser.

## 2026-11-24 — Double-clic, pincements en mouvement, tremblement

Retour d'usage du mode press (log 19-12-46) : latence 42 ms (P95 62) au lieu de ~363 ms,
9,3 ms par image, 2 % d'images en mode 2 mains. Restaient le double-clic et 2 pincements en
trop.

- **Double-clic, cause 1** : entre deux tapes rapides, les doigts ne restent ouverts que 1 à
  2 images ; le délai de relâchement (66 ms) et la marge d'annulation fusionnaient les tapes.
  Rejoué dans la machine (64,9-67,8 s, 14 tapes) : 5 Press / 4 Release avant ; **11 / 11 avec
  `release_fast_margin: 0.05`** (relâchement immédiat au-dessus de 0,45) ; 8 / 7 avec 0,15.
  Choix de 0,05 plutôt que 0,15 : pics pendant un glisser qui continue (24 glisser, 4 logs) :
  3 au-dessus de 0,40, aucun au-dessus de 0,45. Les 2 tapes restantes ne dépassent jamais
  0,40. Le clic réel de 79 296 ms reste un clic (testé).
- **Double-clic, cause 2** : le curseur bougeait de 1 à 4 px entre deux clics (Windows :
  ±2 px). Verrou `double_click_lock_ms: auto` (GetDoubleClickTime, 500 ms ici) : après un
  clic, curseur figé tant que la main reste à moins de drag_threshold ; rejoué : les 11
  Press au même pixel. Fin du verrou : rattrapage progressif.
- **Pincements en mouvement** (72 140 et 72 421 ms, devenus des glisser) : vitesse du
  poignet au contact 3,06 et 1,87 taille de main/s, contre une médiane de 0,34 (P95 1,65) sur
  80 pincements suivis d'un clic ou d'un glisser. Seuil 1,8 : les 2 refusés, 3 des 80 aussi
  (3,13 / 3,63 / 4,82, peut-être involontaires). Marge mince : `max_contact_speed` laissé à
  0 (désactivé) ; règle candidate G (D + vitesse) ajoutée à l'analyse v4.
- Saut du curseur au début des glisser (sans rattrapage) : médiane 95 px, max 153.
- **Tremblement : médiane 3,01 px sur 1 s** (1,43 px au log 18-19-43), au-dessus de
  l'objectif de 2 px. À revoir plus tard : filtre ou éclairage (caméra à 24 i/s le soir).

## 2026-11-25 — Curseur en temps réel, clics épinglés, tapes fusionnées

Essai réel du double-clic (log 16-35-12, 30 i/s, latence 34 ms) : deux défauts.

**1. Curseur figé gênant.** Le verrou du double-clic (500 ms après chaque clic) est supprimé.
- **Clics épinglés** : la machine émet `PressAt(u, v)` / `ReleaseAt(u, v)` (pointage
  absolu, mode press). Press au point du contact, Release au même point pour un clic sur
  place ; au-delà de `drag_threshold`, glisser et Release simple à la position réelle.
- **Le curseur reste figé bouton enfoncé sur place** (décision après mesure) : la main dérive
  pendant les clics de 4 à 11 px en médiane (logs 19-12, 19-28, 16-35), jusqu'à 118 px, et
  **57 clics sur 82 dépassent 4 px**, le seuil de glisser de Windows (SM_CXDRAG). Un curseur
  en temps réel bouton enfoncé ferait partir des débuts de sélection ou de glisser-déposer.
  Avant le Press (1 image) et après le Release, le curseur suit la main (rattrapage
  `drag_catchup_ms`).
- **Écart avec la demande** : l'aller-retour « point épinglé → position réelle » juste après le
  Press n'est pas fait. Bouton enfoncé, ce retour serait lui-même un glisser (jusqu'à ~50 px
  pour un clic aimanté). L'actionneur place le curseur au point épinglé puis appuie ; c'est
  la machine qui le ramène vers la main après le Release.
- **Double-clic aimanté** : un 2e Press à moins de `double_click_ms` (auto = GetDoubleClickTime,
  500 ms) du Press précédent et à moins de `double_click_snap` tailles de main de son contact
  est émis au pixel exact du 1er clic (Windows exige ±2 px). Écart entre deux contacts
  rapprochés (< 500 ms, 3 logs en mode press) : 1 à 21 px ; 570 à 700 px par taille de main
  (rapport cursor / anchor_distance), donc 0,03 à 0,037. **Choix : 0,08** (45 à 56 px,
  marge d'environ x2). Rejoué sur les 14 tapes du log 19-12-46 : les 11 Press et 11 Release
  au même point.
- Mesure : colonnes `pin_kind` et `pin_offset_px` (écart main → point épinglé), répartition
  dans analyse_log.py.

**2. Doubles-clics rapides non reconnus : tapes fusionnées.** Courbes pinch_ratio :
- 13 250 ms (« clic » de 796 ms) : creux 0,11 → remontée à **0,392** → creux 0,128, puis
  plateau 0,399-0,401 pendant ~200 ms qui retarde aussi le Release ;
- 58 375 ms (« clic » de 406 ms) : creux 0,162 → **0,338** → creux 0,105 ;
- 15 171-15 546 ms : **pas de fusion** (Press 15 218, Release 15 406, Press 15 577, Release
  15 875 ; 359 ms entre les Press, curseur verrouillé), séquence identique au double-clic
  réussi de 52 577. **Non expliqué par le log** (cible qui change au 1er clic ?).

Dans les deux premiers cas, la remontée entre les tapes ne dépasse pas exit (0,40) : un seul
appui. **Relâchement relatif** (`release_rise`, pinch_rules.py) : relâchement quand la mesure
remonte de `release_rise` au-dessus de son minimum depuis le contact (et au-dessus de enter).
C'est l'idée de la proéminence d'un détecteur de pics. Rejeu sur pinch_ratio (`rise_splits`, log_analysis.py),
62 glisser dans 9 logs ; une ligne = un appui coupé en deux :

| release_rise | garde | ruptures de glisser | appuis de clic coupés | 13 250 / 58 375 séparés |
|---|---|---|---|---|
| 0,15 | aucune | 20 (dont 8 dans les logs du mode press) | 26 | oui / oui |
| 0,12 | main < 95 px du contact | 9 | 26 | oui / oui |
| **0,15** | main < 95 px du contact | **7** (17-22-29 : 4, 17-33-21 : 3) | 26 | oui / oui |
| 0,18 | main < 95 px du contact | 7 | 22 | oui / **non** |

- **Garde** : la machine ne l'autorise que pendant un appui sur place (état PINCHING), jamais
  pendant un glisser.
- Les 7 ruptures restantes sont toutes dans des logs du mode release, 170-234 ms après le
  contact (creux 0,07-0,15, pics 0,27-0,35). Les vraies tapes se font 79-313 ms après le
  contact, avec des pics de 0,27 à 0,55 : ni le temps ni l'amplitude ne les distinguent.
  Aucune rupture dans les 3 logs du mode press.
- Risque : en mode press, une rupture au début d'un glisser donne clic + glisser, soit sous
  Windows un « double-clic glissé » (sélection par mots).
- Rejoué dans la machine (règle D) sur les deux épisodes réels : 2 Press / 2 Release chacun
  avec 0,15, 1 seul sans.
- **Décision : livré désactivé (`release_rise: 0.0`), proposition 0,15.** analyse_log.py
  affiche le rejeu de chaque log pour 0,12 / 0,15 / 0,18 ; à activer après un essai.

**Commit séparé** : le mode press et TrackerModePolicy (état du log 19-12-46 : 42 ms, ~9 ms
par image) ont été commités à part (f72f52c), testés dans une copie de travail temporaire ;
le travail sur le double-clic reste dans un second commit.

## 2026-11-25 — Essai réel : release_rise activé à 0,15

Essai réel avec `release_rise: 0.15` (log 17-10-10, 1603 images en 53,4 s, 30 i/s) :
**concluant**. Les doubles-clics rapides passent, les clics rapides sont séparés, aucun glisser
n'est coupé, et il n'y a plus d'à-coup du curseur après un clic.

- Latence contact → Press : moyenne 34 ms, P95 47 ms (30 appuis).
- **4 doubles-clics aimantés** : écart main → point du 1er clic, médiane 2,9 px au Press
  (max 8,1), 7,1 px au Release (max 12,2).
- Autres clics épinglés : press 26 (médiane 1,7 px, max 18), release 24 (médiane 8,3 px,
  P95 38, max 42 px) ; c'est la dérive pendant l'appui que l'épinglage annule.
- Rejeu de release_rise 0,15 sur ce log : 0 rupture de glisser.
- Déplacement de la main pendant les clics : max 0,10 taille de main, sous drag_threshold
  (0,15).
- **Décision : `release_rise: 0.15` activé.**
- **À surveiller** : 4 pincements refusés pour « autres_doigts » (règle D : majeur, annulaire
  et auriculaire repliés), dont 3 en début de session (11 860, 13 735, 15 469 ms, 375 à
  562 ms chacun) et un à 58 203 ms (360 ms). Hypothèse : le geste « OK » (autres doigts
  ouverts) n'est pas toujours respecté, surtout en début de session. Si ça persiste,
  comparer les extensions des doigts de ces pincements avec `folded_below` (0,87).

## 2026-11-25 — Analyse v4 : règle F à l'essai

Sessions v4 du protocole d'enregistrement (17-13-15 / 17-16-37), analysées avec
analyse_gestures.py.

- **Le cas « gauche » n'est pas reproduit à l'enregistrement** : `va_et_vient_gauche` ne
  passe jamais sous enter, `main_repos_profil_gauche` 1 fois. On ne peut pas trancher sur
  ces séquences : le faux clic à gauche reste observé seulement en usage réel.
- **La main au repos de profil, au centre, est bien reproduite** (pouce réellement posé,
  pinch_ratio médian 0,16) : D laisse 1 faux glisser par session.
- **closing_speed au contact** : vrais pincements 3,36 (centre) / 1,01 (gauche) contre 0,09
  (repos de profil) ; J = 1,00, marge +0,54, seuil proposé 0,39. **Limite : n = 11 / 4
  seulement**, à confirmer en usage.
- palm_facing, palm_width et wrist_y refuseraient de vrais clics à gauche ou en bas :
  **écartés**.

**Décision : règle F à l'essai** (`rule: F`, `min_closing_speed: 0.4`), repli documenté
`rule: D`.

**Problème trouvé avant activation : le double-clic.** Rejoué sur les logs réels, F à 0,4
aurait gêné 14 contacts (19-12-46 : 4, 19-28-35 : 6, 17-10-10 : 4). **Tous sont des 2es
tapes**, 31 à 125 ms après un relâchement, dont les 4 doubles-clics aimantés validés le même
jour (vitesses -0,26 / -0,33 / -0,15 / 0,21). La vitesse est mesurée sur 200 ms : à la 2e
tape, elle remonte jusqu'au creux de la 1re, elle est donc faible ou négative. Rejoué dans la
machine, F sans exemption refuse la 2e tape (19 578 ms), ou ne l'accepte que 94 à 141 ms plus
tard, presque au relâchement (25 000, 29 735, 38 266 ms).
- **Exemption `closing_grace_ms: 300`** : pas de condition de fermeture pour un contact moins
  de 300 ms après la fin du pincement précédent. Le faux pincement visé (pouce posé, main de
  profil) ne suit pas un relâchement récent. 300 ms couvre les 14 cas (max 125 ms) et reste
  sous le délai de double-clic (500 ms). Rejoué : les 4 doubles-clics du 17-10-10 donnent 2
  Press chacun.
- **Marge réelle** (analyse_log.py, tous les logs avec closing_speed, 157 premiers contacts
  hors 2es tapes) : minimum 0,53, P5 0,79, médiane 1,65 ; aucun sous 0,5. Le seuil de 0,4
  garde donc au moins +0,13.
- **Cas limite** : log 16-35-12 à 9 484 ms, la main réapparaît déjà pincée après 170 ms de
  perte. closing_speed est inconnue (moins de 200 ms d'historique) et F refuse, alors que
  c'était le début d'un glisser. Accepté pour l'essai (sans historique, on ne sait pas si
  les doigts se ferment) ; à surveiller.

**Analyse corrigée** :
- `gesture_analysis.detects` ne passait pas closing_speed à la règle : F refusait toutes les
  images.
- Même corrigé, un pincement *maintenu* a une vitesse d'environ 0, et l'entrée a lieu avant
  la fenêtre mesurée (1re seconde ignorée). Le rappel image par image de F / F3D est donc
  affiché « non mesurable » ; leur rappel se lit dans les épisodes de `pincements_repetes`
  (F 8/10 comme D en entraînement ; 8/10 contre 9/10 en test).
- Faux pincements image par image en main de profil au centre : 21/240 avec F contre 40/240
  avec D (entraînement), 9/240 contre 24/240 (test).
- analyse_log.py affiche la vitesse de fermeture au contact de chaque pincement accepté, la
  vitesse max et la durée de chaque refus « fermeture », une synthèse (acceptés, refus,
  distribution, contacts exemptés). Sur un log enregistré en D, il compare aux réglages
  actuels.

## 2026-11-25 — Essai F (log 17-41-02) et folded_below 0,65

Essai réel de la règle F (log 17-41-02) : **0 refus « fermeture »**, 8 doubles-clics
aimantés, tremblement médian 1,57 px. Restent **7 refus « autres_doigts »** (19 327, 68 921,
102 531, 102 875, 103 984, 104 375, 107 875 ms), dont des doubles-clics à gauche refusés par
paires. Main tournée vers la gauche, les autres doigts paraissent raccourcis à l'image.

ext_autres_max (max de majeur, annulaire, auriculaire) sur ces refus, au contact / max :

| refus (ms) | 2D contact | 2D max | 3D contact | 3D max |
|---|---|---|---|---|
| 19 327 | 0,85 | 0,86 | 0,88 | 0,88 |
| 68 921 | 0,87 | 0,87 | 0,89 | 0,90 |
| 102 531 | 0,83 | 0,83 | 0,85 | 0,85 |
| 102 875 | 0,82 | 0,84 | 0,84 | 0,85 |
| 103 984 | 0,83 | 0,83 | 0,85 | 0,85 |
| 104 375 | 0,81 | 0,84 | 0,83 | 0,86 |
| 107 875 | 0,75 | 0,75 | 0,80 | 0,80 |

Tous juste sous `folded_below` 0,87. En règle F, la vitesse de fermeture écarte déjà la main
au repos de profil : ce seuil ne sert plus qu'à rejeter le poing.

Rejeu de F sur les sessions v4 (délai 66 ms, marges, fermeture 0,4) selon folded_below :
- poing (ext_autres_max 2D) : P95 0,40 / 0,49, max 0,56 en session 2 (0,90 sur une image
  isolée en session 1) ; **0 faux épisode de poing jusqu'à 0,55**, poing_ouvre_ferme en
  donne 1 à 0,50 ;
- pincements répétés à gauche (session 2) : 6/10 à 0,87, 7/10 à 0,80-0,75, **8/10 à
  0,70-0,65**, 9/10 à 0,60-0,55 ; au centre 10/10 partout ;
- coût, le même de 0,80 à 0,55 : parasites 3 → 5 (s1) et 5 → 7 (s2), main de profil au centre
  1 → 2 (s2).
- Les 7 refus réels rejoués en F : 6/7 acceptés à 0,80-0,75, **7/7 dès 0,70** (vitesses au
  contact 0,59 à 1,96).
- Refus « autres_doigts » de tous les logs réels : la plupart entre 0,75 et 0,87 (sans doute
  de vrais essais), quatre à 0,36-0,57 (sans doute des poings), un à 0,66.

**Décision : `folded_below: 0.65`** (au lieu de 0,87). Il tombe dans le creux entre les poings
probables (≤ 0,57) et les vrais essais (≥ 0,66), avec une marge de +0,09 sur le max du poing
v4. `folded_below_3d` reste à 0,91 (règles 3D, pas en service). **Revenir à `rule: D` impose
de remettre 0,87** : D compte sur ce seuil contre la main de profil.

Tests : le clic à gauche de 102 531 ms est refusé à 0,87 et accepté à 0,65 (règle F) ; un
poing qui se ferme vite (autres doigts à 0,45) reste refusé à 0,65 (et serait accepté à
0,40).

## 2026-11-25 — Exemption de fermeture réservée aux vraies 2es tapes

Défaut vu en réel lors d'un déplacement rapide de gauche à droite (log 17-54-53) :
l'exemption `closing_grace_ms` (2e tape d'un double-clic) laissait passer des contacts qui
n'en étaient pas, juste après un clic :
- 62 125 ms : glisser de 921 ms, fermeture 0,18, poignet 3,46, 48 ms après un relâchement ;
- 64 827 ms : glisser de 891 ms, fermeture 0,32, poignet 4,43, 31 ms après ;
- même schéma, plus bref, à 22 468 et 22 750 ms (ce dernier suit un glisser, pas un clic).

Contacts exemptés dans tous les logs (fermeture < 0,4, moins de 300 ms après un relâchement) :

| | contacts | distance au point du clic précédent | poignet au contact |
|---|---|---|---|
| 2es tapes de double-clic (19-12-46, 19-28-35, 17-10-10, 17-41-02, 17-54-53) | 26 | 1 à 22 px (≤ 0,04 taille de main) | 0,08 à 0,68 |
| traversée rapide (17-54-53) | 4 | 203 à 333 px (0,3 à 0,5) | 1,84 à 4,43 |

**Correction** : l'exemption exige un vrai candidat 2e tape, calculé par la machine
(`second_tap_candidate`) :
- le relâchement précédent est un clic sur place, pas un glisser ;
- la main est à moins de `double_click_snap` (0,08 taille de main) du point de ce clic ;
- la vitesse du poignet est connue et inférieure à **`closing_grace_max_speed: 1.0`**
  (marge +0,32 sur la 2e tape la plus rapide, -0,84 sous la traversée la plus lente).

Sinon, la condition normale de F (fermeture ≥ 0,4) s'applique. **Rejeu sur tous les logs :
26 / 26 2es tapes restent exemptées, 4 / 4 contacts exemptés à tort sont refusés.** Nouvelle
colonne du log `second_tap` ; analyse_log.py affiche, pour chaque contact sous le seuil, la
vitesse du poignet et la distance au clic précédent.

**Limite** : 23 921 et 26 625 ms (même traversée) n'étaient pas exemptés. Leur fermeture
(2,81 et 1,12) dépasse 0,4, donc F les accepte normalement. De même, dans le rejeu de
64 827 ms, un pic de fermeture à 2,61 en plein mouvement (65 014 ms, suivi bruité) fait entrer
un contact. Seule la vitesse du poignet les distingue : voir `max_contact_speed` (entrée
suivante).

Incident pendant la modification : en ajoutant `closing_grace_max_speed`, la ligne
`closing_grace_ms: 300` du yaml a été effacée. Repéré par l'analyse (aucun contact exempté),
avant tout commit. Un test vérifie maintenant que la configuration du projet garde
l'exemption en règle F.

## 2026-11-25 — max_contact_speed activé à 1,8

Suite de l'entrée précédente : pendant une traversée rapide de l'écran, des contacts se
ferment vraiment (fermeture 1,1 à 2,8, ou un pic du suivi bruité) et F les accepte : 23 921
et 26 625 ms (log 17-54-53), et dans le rejeu 65 014 ms. La vitesse du poignet au contact les
distingue. La condition existait depuis le 24/11, désactivée (marge jugée mince).

Vitesse du poignet au contact, 289 contacts acceptés dans tous les logs : médiane 0,33,
P95 1,46. **Refusés à 1,8 : 11** :
- 19-12-46 : 72 140 (3,06), 72 421 (1,87), déjà identifiés comme involontaires le 24/11 ;
- 17-05-40 : 93 188 (3,04, « clic » de 93 ms) ;
- 17-54-53 : 22 155 (2,15), 22 468 (3,75), 22 750 (1,84), 23 921 (2,64), 26 625 (2,14),
  62 125 (3,46), 64 827 (4,43), 99 375 (4,88, clic de 1 046 ms).

Deux étaient peut-être volontaires (93 188 et 99 375 ms), mais ne visaient sans doute rien de
précis. Le contact accepté le plus rapide est alors à 1,65 (18-43-22, clic de 328 ms). Les
2es tapes de double-clic (poignet 0,08 à 0,68) restent loin du seuil.

**Décision : `max_contact_speed: 1.8`.** Raison : un vrai clic refusé pendant un mouvement
rapide coûte peu (on reclique) ; un faux glisser pendant une traversée peut déplacer ou
déposer quelque chose.

Tests : la traversée réelle de 64 827 ms ne produit plus que le clic sur place qui la
précède (le pic de 65 014 ms, poignet 5,54, n'entre plus) ; les 4 doubles-clics réels du
17-10-10 donnent toujours 2 clics chacun.

## 2026-12-22 — Vocabulaire souris à trois pincements

Retour d'usage : le gel du curseur bouton enfoncé (mode press, puis rattrapage
`drag_catchup_ms`) se ressent comme du lag. Nouveau vocabulaire, **reconnu au contact** par
les doigts qui touchent le pouce, et non plus par la durée ou le déplacement :

| Geste | Pincement | Effet |
|---|---|---|
| Clic gauche | pouce-index bref | `ClickAt` complet au contact, au point du contact |
| Double-clic | pouce-index tenu `long_press_ms` | `ClickAt(count=2)` au même point, une fois |
| Clic droit | pouce-majeur | `ClickAt(button=right)` au contact |
| Glisser | pouce + index + majeur | `PressAt` au contact, le curseur suit, `Release` à l'ouverture |

**Le curseur n'est plus jamais gelé.** Les clics sont complets et épinglés : l'actionneur
place le curseur au point du contact, clique, puis le `MoveTo` émis dans la même image le
ramène sur la main. Supprimés : `click_mode` (modes press / release), `drag_threshold`,
`drag_catchup_ms` et le rattrapage. Dans un ancien `local.yaml`, ils sont ignorés avec un
avertissement. `click_max_ms` ne sert plus qu'à l'analyse des jeux de données.

### long_press_ms = 700

Durée Press → Release des appuis sur place, 8 logs en mode press (262 clics) : médiane 172 ms,
P90 421, P95 579, P99 1 406, **aucun clic entre 700 et 800 ms**.

| long_press_ms | clics qui seraient devenus des doubles-clics |
|---|---|
| 500 | 19 (7,3 %) |
| 600 | 12 (4,6 %) |
| **700** | **11 (4,2 %)** |
| 1000 | 6 (2,3 %) |

Ces clics longs datent de l'ancien vocabulaire, où tenir ne coûtait rien. Plusieurs sont des
tapes fusionnées d'avant `release_rise`. Contrainte : `long_press_ms` doit dépasser le délai
de double-clic du système (500 ms). Sinon le clic du contact et le double-clic forment un
triple-clic. `app.py` prévient au lancement si ce n'est pas le cas.

### Discrimination index / majeur / trois doigts

- Nouveaux descripteurs `pinch_middle` (bout du pouce → bout du majeur, même calcul que
  `pinch_ratio`) et `pinch_middle_3d`. La mesure est configurable (`middle_measure`).
- `classify_contact` et `decide_gesture` (logique pure, `pinch_rules.py`) :
  - deux doigts en contact → trois doigts ;
  - un doigt en contact et l'autre « nettement loin » → ce doigt ;
  - sinon, attente d'au plus `decide_frames` images ;
  - **en cas de doute : l'index, jamais trois doigts**.
- Deux détecteurs `PinchHysteresis` : un sur l'index, un sur le majeur. Le glisser se
  termine à l'ouverture du pouce-index : le majeur ne sert qu'au démarrage.
- **Point de vigilance** : dans les sessions v4 (main droite), main tournée vers la gauche,
  le bout du majeur paraît collé au pouce. `pinch_middle` 2D vaut alors 0,05-0,09 (P5),
  0,13-0,17 (médiane) et 0,16-0,34 (P95) ; 0,24 en 3D. Main au repos de profil : médiane
  0,15-0,27. Avec un seuil à 0,25, un clic gauche visé à gauche deviendrait un glisser.
- **Seuils provisoires prudents** (validés le 2026-12-22, en attendant v5) :
  - `middle_enter` 0,10 ;
  - `middle_far` 0,20 ;
  - `index_far` 0,20 ;
  - `min_middle_closing_speed` 0,4. Le majeur doit se rapprocher du pouce au contact, comme
    la règle F. Cette condition s'applique **avant** d'accepter le contact du majeur. Sinon,
    un majeur immobile collé au pouce (profil) bloquerait les clics de l'index.
- **Rejeu des sessions v4** (`scripts/analyse_vocabulaire.py`, index seul) :
  - mesure 2D : 2 clics gauches deviennent des glisser (1 au centre, 1 à gauche), avec ou
    sans la condition de fermeture ;
  - mesure 3D : 0.
  C'est un indice pour `middle_measure: ratio3d`, mais il ne repose que sur 2 cas : à
  confirmer sur v5.
- Limites connues, à mesurer sur v5 :
  - `index_far` 0,20 est **sous** `enter` (0,25), donc cette marge n'a pas d'effet. Un
    pincement à trois doigts dont le majeur touche le premier donne un clic droit, sauf si
    l'index arrive dans les 2 images ;
  - le passage main ouverte → profil peut « fermer » le majeur à l'image (vitesse de
    fermeture élevée sans vrai geste) : séquence `main_repos_profil_gauche`.

### Anti-poing : règle des doigts libres

La règle « un autre doigt ouvert » devient « au moins un doigt **libre** non replié ». Les
doigts libres sont ceux qui ne pincent pas :

- index : majeur, annulaire, auriculaire ;
- majeur : index, annulaire, auriculaire ;
- trois doigts : annulaire, auriculaire.

Sur les images v4 (pinch_ratio < 0,25) :

| variante | pincements acceptés | poings acceptés |
|---|---|---|
| doigts libres (= règle d'origine pour l'index) | 98,9 % | 1,6 % |
| doigts qui pincent non repliés (index ≥ 0,55) | 93,2 % | 5,5 % |
| les deux | 92,1 % | 1,2 % |

« Doigts qui pincent non repliés » seul est moins bon. Pour les trois doigts, beaucoup de
gens replient annulaire et auriculaire en pinçant : la variante `three_finger_guard:
pinching` (index et majeur non repliés, extension ≥ `pinching_min_extension` 0,55) est
implémentée. `free` reste le défaut en attendant v5, qui comparera les deux.

Les garde-fous restent tous pertinents, et plus encore : tout contact accepté émet
maintenant un clic immédiat, alors qu'avant un pincement bref sans Press ne faisait rien.

- **Règle F** (fermeture) : calculée sur le doigt en contact. L'exemption de la 2e tape ne
  vaut que pour l'index.
- **`max_contact_speed`** 1,8 : conservé.
- **`release_rise`** : conservé pour l'index tenu. Sans lui, des tapes fusionnées de plus de
  700 ms feraient un double-clic fantôme. Jamais pendant un glisser.
- **`release_fast_margin`**, **`release_grace_ms`**, **`release_cancel_margin`** :
  conservés.

### Deux mains

- La main dominante (`--hand right|left` > `local.yaml` > `gestures.yaml`) pilote dès
  qu'elle est visible.
- L'autre main ne pilote que si la dominante est absente, après son propre geste
  d'activation.
- Si la dominante revient, elle reprend la main **après son geste d'activation** (ouverte
  dans la zone pendant `hold_ms`). Une dominante posée au repos ne coupe pas l'autre main
  (choix de l'utilisateur).
- Tant que l'autre main pilote : 2 mains par image (≈ 10 ms de plus).
- Main gauche :
  - `user_side` corrige déjà le miroir ;
  - les descripteurs ne sont que des distances, donc invariants par symétrie (test : une
    main miroir donne les mêmes valeurs) ;
  - pouce, index et majeur gardent les mêmes indices MediaPipe.

### Outils

- Log : colonnes `pinch_middle`, `pinch_middle_3d`, `closing_speed_middle`, `gesture`,
  `decision_ms`, `ambiguous`, `pilot_side`, `takeover`.
- `analyse_log.py` : nombre de chaque geste, latence par geste, cas ambigus et leur issue,
  durée des pincements index (anciens logs compris) avec le compromis de `long_press_ms`.
- Protocole v5 (`record_gestures.py --protocol 5`) : main droite puis gauche ; pouce-index,
  pouce-majeur et trois doigts répétés, au centre et à gauche ; trois doigts maintenus en
  déplaçant la main ; poing ; repos à gauche.
- Analyse v5 : nouveau module `vocabulary_analysis.py` et script `analyse_vocabulaire.py`,
  à part de `analyse_gestures.py` (déjà long) pour rester lisibles. Le script donne :
  - la matrice de confusion par rejeu de la **vraie** machine à états ;
  - les seuils au contact (marge et Youden, 2D et 3D) ;
  - la fermeture du majeur comparée aux seuils statiques ;
  - le taux de refus des trois doigts par chaque garde.

**Ordre convenu** : enregistrement v5, puis analyse et seuils, et seulement ensuite le test
de la souris.

## 2026-12-22 (suite) — index_far corrigé, séquences miroir pour la main gauche

- **`index_far` : 0,20 → 0,45.** À 0,20, sous `enter` (0,25), un index EN CONTACT comptait
  comme « nettement loin ». Résultat : le début d'un pincement à trois doigts où le majeur
  touche le premier devenait un clic droit. `index_far` doit dépasser `enter`. Entre les
  deux (0,25-0,45), la décision attend `decide_frames` images que l'index arrive. Tests :
  majeur en contact et index à 0,22 → trois doigts, jamais un clic droit ; index à 0,35
  puis 0,30 puis 0,12 → glisser, aucun clic.
- **Protocole v5, main gauche** : la main gauche passe de profil en visant la **DROITE** de
  l'écran (miroir de la main droite qui vise la gauche). Pour la main gauche seulement, on
  ajoute : `index_repetes_droite`, `majeur_repetes_droite`, `trois_doigts_repetes_droite`,
  `main_repos_profil_droite`. Les séquences au centre (et à gauche) sont gardées. Cela fait
  13 séquences pour la main gauche, 9 pour la droite. L'analyse reconnaît la position
  « droite », et le groupe « de profil » (fermeture du majeur contre les index de profil)
  prend, pour chaque main, son côté intérieur.

## 2026-12-22 (suite) — record_gestures.py plantait au protocole 5

Symptôme : `AttributeError: 'ClosingSpeed' object has no attribute 'detect'` dès le début
du protocole 5. Cause : dans `run_phase`, la remise à zéro des vitesses de fermeture, ajoutée
pour v5, s'écrivait `for tracker in trackers: tracker.reset()`. Cette boucle **écrasait la
variable `tracker`** (le suivi de main) : à la première image sans main, `tracker` devenait
un `ClosingSpeed`, et l'image suivante plantait. Ce n'était pas un décalage d'arguments.

Corrections :

- variable renommée (`speed_tracker`, liste `closing_speeds`) ;
- `run_phase` n'accepte plus que des arguments par mot-clé (`*`) ;
- la session d'enregistrement est sortie de `main()` dans `record_session()`, testable ;
- `--seconds` et `--countdown` acceptent des décimales.

Le test qui manquait, `tests/test_record_gestures.py`, exécute la vraie boucle du protocole
5 (22 séquences) avec une fausse caméra et un faux suivi de main. Une image sur trois est
sans main. Il vérifie :

- le CSV : toutes les colonnes, sur chaque ligne ;
- le JSON : les séquences terminées ;
- la relecture du fichier par l'analyse.

Remis volontairement, l'ancien bug fait échouer ce test.

Leçon : chaque script d'acquisition doit avoir un test de fumée qui exécute sa boucle. Les
tests unitaires de la logique ne couvrent pas le câblage du script.

## 2026-12-22 (suite) — Seuils v5 et fin de glisser robuste

**Données** : protocole v5, P01, main droite puis gauche (22 séquences),
`data/datasets/2026-12-22_15-26-00.csv`, `scripts/analyse_vocabulaire.py`.

**Seuils retenus** (`config/gestures.yaml`) :

| réglage | valeur | justification v5 |
|---|---|---|
| `middle_measure` | ratio | 3D pas meilleur au rejeu (125 contre 126 bons gestes sur 152) |
| `middle_enter` | 0,24 | majeur au contact : clics droits P95 0,23 ; trois doigts P95 0,19 |
| `middle_exit` | 0,30 | main gauche : le majeur ne se rouvre qu'à 0,32-0,44 entre deux tapes |
| `middle_far` | 0,45 | pendant un clic gauche, majeur ≥ 0,58 (P5) ; trois doigts ≤ 0,19 (P95), J = 1,00 |
| `index_far` | 0,30 | au-dessus de `enter` (0,25), comme corrigé plus tôt |
| `min_middle_closing_speed` | 0 | sans effet au rejeu (variantes identiques), désactivé, code gardé |
| `three_finger_guard` | pinching | trois doigts acceptés 97 % contre 3 % avec free ; poings 0 % dans les deux cas |
| `pinching_min_extension` | 0,45 | trois doigts P5 0,59, poing P95 0,31 : milieu de la marge (+0,28) |

La fermeture du majeur ne sépare pas les gestes : majeur et trois doigts P5 0,27, contre
index P95 1,93 (J = 0,45). Quand la main bouge, la mesure du majeur varie aussi pendant
un clic gauche.

**Bug du glisser corrigé** (`trois_doigts_maintenu_main_gauche`) : pendant un déplacement
rapide, une seule image bruitée au-dessus de `exit + release_fast_margin` relâchait le
glisser. Le pincement restant donnait ensuite un clic puis un double-clic (rejeu sans
correctif : glisser, clic, clic, double-clic). Désormais, pendant un glisser :

- pas de relâchement rapide ;
- pas de `release_rise` ;
- relâchement seulement après `drag_release_grace_ms` (150 ms) d'ouverture continue (mesure
  ≥ `exit` à chaque image ; une image en dessous fait repartir la confirmation).

Rejeu : un seul glisser. Les clics gardent `release_grace_ms`, `release_fast_margin` et
`release_rise`.

**Rejeu de la configuration finale** (nombre de gestes émis / essais) :

- index : 45 clics sur 50, 0 glisser ;
- majeur : 32 clics droits sur 50 ;
- trois doigts : 49 glisser sur 52 ;
- négatifs : 0 geste.

Erreurs restantes :

- majeur → clic gauche avec la main droite tournée vers la gauche : 8 sur 10. C'est un
  défaut de MediaPipe : le majeur est caché par l'index, qui paraît contre le pouce. Non
  corrigé, par décision.
- main gauche tournée vers la gauche : 4 sur 10 ;
- majeur → glisser, main gauche : 3 (1 à gauche, 2 à droite) ;
- `trois_doigts_maintenu_main_droite` : 3 glisser. Ce sont de vraies ouvertures dans les
  données (611 ms jusqu'à 0,84, puis 406 ms jusqu'à 0,60), pas du bruit ; la pointe de
  95 ms à 0,42 ne coupe plus.

Limite : un seul participant et une seule session. Il faut valider à l'usage (`--log`)
avant de figer ces seuils.

## 2026-12-22 (suite) — airdesk --log plantait à la première image

Symptôme : `AttributeError: 'GestureStateMachine' object has no attribute
'anchor_distance'` dans `app.py`, avec `--log`. Le test de fumée le confirme : sans
`--log`, la boucle tournait. Cause : en réécrivant la machine, j'ai retiré
`anchor_distance` (distance au point de contact, qui servait à l'ancien glisser par
déplacement, `drag_threshold`), mais `app.py` le lisait encore pour l'écrire dans le log.

Corrections :

- `app.py` ne lit plus `anchor_distance` ; il n'a pas d'équivalent utile dans la nouvelle
  machine, où le glisser est désigné par le geste et non par le déplacement ;
- la colonne `anchor_distance` est retirée des nouveaux logs (`session_log.py`).
  `log_analysis.py` sait encore la lire dans les anciens logs.

**Recherche des autres restes de l'ancienne machine** dans `src/` et `scripts/` :

- comparaison des attributs lus sur la machine et le sélecteur dans `app.py` avec ceux qui
  existent : `anchor_distance` était le seul manquant ;
- `drag_threshold`, `drag_catchup_ms`, `click_mode`, `ReleaseAt`, `State.PINCHING` : il n'en
  reste que dans la relecture des anciens logs (`log_analysis.py`, sections « mode press »
  de `analyse_log.py`) et dans la liste des réglages supprimés de `config.py`. Docstrings
  précisées (« anciens logs ») ;
- `click_max_ms` : toujours utilisé par l'analyse des jeux de données, volontairement.

Nouveau test `tests/test_app.py`, qui exécute la vraie boucle `app.run` :

- caméra et détecteur simulés, actionneur en `--dry-run` ;
- fenêtre et API système neutralisées ;
- avec et sans `--log`, main droite et `--hand left` ;
- scénario : activation, pincements pouce-index, pouce-majeur et à trois doigts ;
- il vérifie les actions simulées et les gestes du log, puis relance `analyse_log.py` sur ce
  log.

Il échouait sur l'ancien code (les deux cas avec `--log`).

Leçon, comme pour `record_gestures.py` : après une réécriture de la machine, chaque
programme qui la relie aux autres couches (app, scripts) doit avoir un test qui exécute sa
boucle.

## 2026-12-22 (suite) — Reprise par la main dominante sans clignotement ; appui long à 450 ms

Test `--dry-run` (log `2026-12-22_16-07-43`) : les quatre gestes marchent avec les deux
mains. Deux problèmes.

### 1. Clignotement après la reprise par la main droite

Constaté à 47 125 et 63 016 ms (takeover = 1) : les deux mains restaient dans le champ, mais
`TrackerModePolicy` repassait en mode 1 main dès que la main pilote était trouvée. En mode
1 main, MediaPipe ne renvoie qu'une main, celle qu'il suivait : la gauche, refusée
(`hand_present` = 0). Trois images plus tard (`search_after_lost_frames`), retour en mode
2 mains, la droite retrouvée, puis mode 1 main… Le cycle était régulier pendant 10 s
(1 image avec la main, 3 sans) : à l'écran, ça clignote.

Nouvelles règles :

- mode 2 mains dès qu'une main non pilote a été vue à l'image précédente (en mode 1 main,
  c'est la mauvaise main ; en mode 2 mains, deux mains sont dans le champ), sans attendre
  `search_after_lost_frames` ;
- retour en mode 1 main seulement après `two_hands_hold_ms` sans deuxième main ;
- au plus une bascule par `two_hands_hold_ms`. Interprétation retenue : la montée en mode
  2 mains n'attend jamais (c'est le sens sûr, qui ne coûte que du calcul), seule la descente
  est limitée. Un aller-retour 1 → 2 → 1 dure donc au moins `two_hands_hold_ms` ;
- conséquence assumée : deux mains durablement dans le champ = mode 2 mains (≈ 10 ms de
  plus par image).

Tests :

- rejeu du scénario du log avec un faux MediaPipe qui, en mode 1 main, renvoie la main qu'il
  suivait : la droite pilote à chaque image après la reprise. L'ancienne politique y
  laissait des trous ;
- même scénario ajouté au test de fumée `test_app.py` : vraie boucle, log relu ;
- tests unitaires : deux mains visibles → 2 mains ; mauvaise main → 2 mains tout de suite ;
  pas d'oscillation plus rapide que `two_hands_hold_ms`.

Deux anciens tests (« la main pilote trouvée à côté de l'autre → 1 main », « retour en
1 main dès la main retrouvée ») contredisaient les nouvelles règles. Ils sont remplacés.

### 2. Double-clic par appui long : 700 → 450 ms

Log du test : clics brefs de 92 à 250 ms, pincements tenus de 1 000 ms ou plus. 700 ms
faisait attendre.

Défaut trouvé dans l'émission : l'appui long envoyait toujours DEUX clics
(`ClickAt(count=2)`), en plus du clic du contact. À 450 ms, Windows aurait vu trois clics en
moins de 500 ms : un triple-clic (une ligne sélectionnée dans un éditeur).

Désormais (`_update_long_press`) :

- moins de `system_double_click_ms` depuis le clic du contact → UN clic, au même point
  épinglé, qui complète le double-clic ;
- au-delà → deux clics ;
- si le clic du contact était déjà le 2e d'un double-clic par deux tapes (aimanté) → rien
  (sinon triple-clic).

Le délai système (`GetDoubleClickTime` sous Windows, 500 ms ailleurs) est lu une fois par
`app.py` au démarrage, passé à la machine, et affiché : « Double-clic par appui long : 450 ms
(délai de double-clic du système : 500 ms -> 1 clic de complément après celui du
contact) ».

Tests :

- 450 ms tenus avec un délai système de 500 ms → clic à 33 ms, puis 1 clic à 462 ms ;
- délai système de 300 ms → 2 clics ;
- après une double tape aimantée → rien de plus.

Les rejeux des logs de novembre désactivent l'appui long par défaut : ils testent la
séparation des tapes. Sans `release_rise`, des tapes fusionnées de plus de 450 ms y
ajouteraient un clic de complément ; en service, `release_rise` les sépare.

## 2026-12-22 — Souris validée en usage réel le 22/12/2026

Test réel de la souris avec le vocabulaire à trois pincements (logs `2026-12-22_16-28-17`
et `2026-12-22_16-29-36`) :

- 77 clics ;
- 13 glisser, tous relâchés ;
- reprise de main par la main dominante sans clignotement ;
- aucun double-clic involontaire.

Branche `vocabulaire-trois-pincements` fusionnée dans `main`. Étapes suivantes prévues :
défilement et vue des fenêtres.

## 2026-12-22 — Défilement à deux doigts (étape 1 : code et protocole v6)

Branche `defilement-deux-doigts`. Plan validé, avec ces réponses : sortie du curseur en mode
« absorb », molette haute résolution par SendInput avec repli pynput, seuils provisoires, et
deux séquences ajoutées au protocole v6.

**Posture** (`interpretation/scroll.py`, fonction pure) :

- index et majeur tendus (≥ 0,85) ;
- annulaire et auriculaire repliés (< 0,65) ;
- pouce loin de l'index ET du majeur (≥ 0,70), et qui ne s'en approche pas (fermeture
  ≤ 0,4) ;
- écart index-majeur ≤ 0,6 (nouveau descripteur `index_middle_gap`).

C'est la posture du glisser à trois doigts, pouce écarté : **seul le pouce distingue les deux
gestes**. Données v4 + v5 : trois doigts, annulaire et auriculaire médiane 0,27 ; main
ouverte P5 0,99. Recouvrement sur le pouce : jusqu'à 0,77 (P95) entre deux tapes à trois
doigts.

**Machine** : nouvel état `SCROLLING`.

- Entrée depuis ACTIF seulement : `enter_frames` images de posture, aucun pincement en cours.
- Sortie après `exit_grace_ms` hors posture (rien n'est émis pendant ce délai ; si la
  posture revient, nouvel ancrage), ou tout de suite au contact du pouce.
- Le curseur est figé pendant le défilement.
- `ScrollTracker` : bande morte sur la position (garde les mouvements lents), axe verrouillé
  à `axis_lock_distance` et compté à partir de ce point (pas de bond), crans = déplacement
  × gain, sens naturel.

**Sortie du curseur, mode absorb** (règles validées) :

- main immobile → curseur immobile ;
- seule la composante du mouvement de la main sur l'axe curseur-main résorbe l'écart
  (`absorb_ratio` 0,5). Interprétation retenue de « la composante dirigée vers la main » :
  le mouvement projeté sur cet axe, dans les deux sens ;
- jamais à l'opposé de la main (démontré : produit scalaire ≥ 0 si ratio ≤ 1 ; test
  paramétré) ;
- la cible reste dans l'écran ;
- les clics épinglés partent de la position affichée ;
- l'écart est remis à zéro en veille, à chaque nouvelle entrée en défilement, et à la reprise
  par une autre main (choix : la nouvelle main repart de sa position).

**Actionneur** :

- `Scroll(dx, dy)` en crans réels, avec un accumulateur des fractions ;
- Windows : `SendInput` (`MOUSEEVENTF_WHEEL` / `HWHEEL`, unités de 1/120) dans
  `actuator/wheel_windows.py` ;
- ailleurs : pynput par crans ;
- simulation : « défilement vertical : 1 cran(s) vers le bas ».

Un test a trouvé un défaut d'arrondi : 10 × 0,3 = 2,9999… donnait 2 crans au lieu de 3. Une
tolérance de 1e-9 est ajoutée dans `whole_units`.

**Vérification sur les données v5** : rejeu des 22 séquences avec le défilement actif →
**0 défilement parasite**, et des gestes de pincement identiques à la matrice validée.

**Protocole v6** (`record_gestures.py --protocol 6`) : 11 séquences par main, environ
5 min pour les deux mains.

- défilements vertical et horizontal, au centre et de profil, au métronome ;
- `defil_lent` (vérifie que la bande morte ne mange pas les mouvements lents) ;
- `debrayages` ;
- `ouverte_deux_doigts` ;
- négatifs : `main_ouverte_rapide`, `trois_doigts_glisser`, `poing`, `main_repos_profil`.

Le métronome (`scroll_cue`) est une seule fonction, partagée entre l'affichage et
l'analyse.

**Analyse** (`scroll_analysis.py`, `analyse_defilement.py`) :

- séparation de la posture par descripteur et par négatif (marge et Youden) ;
- rejeu de la vraie machine : épisodes, bon axe, bon sens, crans inattendus (débrayages,
  négatifs), faux gestes ;
- délai entre l'entrée en posture et le premier cran (on descendra `axis_lock_distance` à
  0,10 si c'est trop lent).

Limites :

- le point suivi est reconstitué à partir du poignet et des points normalisés (la taille de
  main enregistrée est en unités de l'image) ;
- seuils provisoires, à fixer sur les données v6 avant le test réel.

## 2026-12-22 (suite) — Défilement : seuils v6, vitesse d'entrée, changement d'axe

Données : protocole v6, P01, main droite puis gauche (`data/datasets/2026-12-22_16-59-41.csv`).
Changements prototypés par l'utilisateur sur ce fichier, puis implémentés et testés.

**Seuils** (`scroll`) :

| réglage | avant | après | raison (v6) |
|---|---|---|---|
| `min_thumb_distance` | 0,70 | 0,45 | main gauche de profil : pouce-index médiane 0,63, posture refusée 243 images sur 294 |
| `max_folded_extension` | 0,65 | 0,75 | défilement lent main droite : annulaire et auriculaire médiane 0,70, refusé 70 % du temps ; repos de profil P5 0,90 |
| `max_thumb_closing_speed` | 0,4 | 1,0 | bruit : 20 à 30 images refusées par séquence |
| `axis_lock_distance` | 0,15 | 0,10 | premier cran plus tôt |

**Vitesse d'entrée** (`max_entry_speed` 1,2 tailles de main/s, `clutch_window_ms` 1 500) :

- en pointage rapide main ouverte, annulaire et auriculaire se replient à moitié (médiane
  0,6) et la posture passe ; le poignet y va à 3,7-3,9, contre 0,4-0,8 en défilement lent ;
- on n'entre que si `wrist_speed` ≤ 1,2 à chaque image comptée, sauf dans la fenêtre de
  débrayage après une sortie. Si la posture est vue mais le poignet trop rapide, le log
  indique `mouvement`.

**Changement d'axe** (`relock_ratio` 3, 0 = désactivé) :

- axe verrouillé : fenêtre glissante des derniers déplacements sur un parcours de
  `axis_lock_distance` ;
- si l'autre axe dépasse 3 fois l'axe verrouillé, on bascule, sans cran pour cette image ;
- tests : basculement net ; pas de basculement sur un arc de 60°, sur du bruit, ni sur des
  allers-retours dans le même axe.

**Analyse** :

- le point suivi passe par le même filtre 1€ que `app.py` ;
- le « sens » est comparé au déplacement réel de la main sur la même image. La comparaison
  au métronome est gardée à part, décalée de 300 ms (temps de réaction) ;
- le délai du premier cran sépare la 1re entrée de chaque séquence des entrées suivantes.

**Rejeu de la configuration finale** :

- négatifs : **0 cran** ;
- séquences vertical et horizontal, centre et profil : **1 968 crans sur 2 002 (98 %)** sur
  le bon axe :
  - centre : 100 % ;
  - profil : 99 %, 92 % (horizontal profil, main droite, 243/264), 100 %, 96 % ;
- `defil_lent` : 81 % (main droite) et 94 % (main gauche) sur le bon axe, dans les deux
  axes ;
- sens par rapport à la main : **100 %** partout. Par rapport au métronome : 36 à 99 % selon
  les séquences. C'est le rythme suivi par l'utilisateur, pas le défilement ;
- posture → premier cran : 1re entrée de séquence 714 ms en moyenne (P95 1 562), entrées
  suivantes 248 ms (P95 468).

**Points ouverts** (non corrigés, à décider) :

- `debrayages_main_gauche` : **aucun défilement**. La posture est vue (160 images), mais le
  poignet y va à 2,7 en médiane (traits de 0,6 s du métronome) : la condition de vitesse
  bloque la PREMIÈRE entrée, et la fenêtre de débrayage ne s'ouvre qu'après une sortie. Les
  2 glisser de cette séquence (et ceux de `debrayages_main_droite` et de
  `ouverte_deux_doigts_main_gauche`) viennent d'un pouce rapproché pendant le débrayage.
  D'où la consigne du README : débrayer main OUVERTE ;
- `main_ouverte_rapide_main_droite` : 1 **clic** pendant le pointage rapide (pincement), ce
  qui relève de la souris, pas du défilement.

## 2026-12-22 (suite) — Défilement : curseur qui suit la main, mode joystick

Test réel du défilement (logs `2026-12-22_17-18-50` et `17-20-03`) :

- **Curseur** : figé pendant le défilement puis absorbé, il restait à 500-1000 px de la
  main pendant plus d'une seconde et dérivait (collé en haut de l'écran en enchaînant). Il
  suit maintenant TOUJOURS la main, y compris pendant le défilement. Le code figé /
  absorb / jump est gardé derrière `freeze_cursor: true`, avec ses tests. Avec la valeur par
  défaut (false), aucun écart n'est jamais créé.
- **Débrayage** : l'utilisateur garde la posture pendant le retour (débrayer main ouverte ou
  en poing est fatigant et mal détecté). En pavé tactile, le retour défile donc à l'envers :
  la plupart des épisodes mélangent les deux sens (par exemple y+ 23,6 / y- 22,4).

**Mode joystick** (`scroll.mode: joystick`, défaut ; `--scroll-mode` pour comparer) :

- à l'entrée, l'ancre est posée au point suivi ;
- vitesse = `joystick_gain` × (décalage − zone morte)^`joystick_exponent` crans/s, plafonnée
  à `joystick_max_rate`. Valeurs de départ : 40, 1,5, 30 crans/s, zone morte 0,06 taille de
  main ; 0,3 taille de main donne 4,7 crans/s, 0,6 donne 15,9 ;
- les crans sont calculés avec le temps réel entre deux images (testé à 24, 30 et 60 i/s) ;
- verrouillage et changement d'axe sur le décalage ; sens naturel ;
- retour dans la zone morte = arrêt ; posture quittée = arrêt immédiat ;
- reprise après un court trou de posture : même ancre (le décalage tenu garde sa vitesse).
  Nouvel ancrage à chaque entrée.

Le mode pavé tactile est inchangé : son rejeu v6 donne exactement les mêmes chiffres
qu'avant.

**Rejeu v6 en joystick** (séquences enregistrées en pavé tactile, donc à lire avec
prudence) :

- **0 cran sur les négatifs** ;
- faux gestes identiques au pavé tactile (1 clic en pointage rapide, des glisser par pouce
  rapproché pendant les débrayages) : ils viennent des pincements, pas du mode ;
- bon axe et sens sont peu significatifs : les allers-retours de pavé tactile autour du
  point d'entrée changent le signe du décalage. Le script le signale.

Un enregistrement dédié au joystick (tenir un décalage, le faire varier) sera nécessaire
pour régler le gain et l'exposant.

## 2026-12-22 (suite) — Mode joystick retiré : défilement façon pavé tactile seul

**Décision de l'utilisateur** : le mode joystick (entrée précédente), essayé puis abandonné,
est retiré complètement. On garde le mode pavé tactile.

Retirés :

- `joystick_rate` et la branche joystick de `ScrollTracker` (`resume()` ne sert plus qu'au
  nouvel ancrage du pavé tactile) ;
- les réglages `mode`, `joystick_dead_zone`, `joystick_gain`, `joystick_exponent` et
  `joystick_max_rate`. Ils rejoignent la liste des réglages supprimés de `config.py` : un
  ancien `local.yaml` qui les contient affiche un avertissement au lieu de planter ;
- l'option `--scroll-mode` (`app.py`, `__main__.py`, `analyse_defilement.py`) et
  `apply_scroll_mode_override` ;
- les tests du joystick et son scénario dans `tests/test_app.py`.

`REMOVED_SETTINGS` devient propre à chaque section : `mode` n'est supprimé que dans
`scroll`, `pointer.mode` reste un vrai réglage (test).

Gardés :

- le curseur qui suit toujours la main (`freeze_cursor: false`), avec le scénario pavé
  tactile de `tests/test_app.py` qui le vérifie ;
- le code figé / absorb / jump derrière `freeze_cursor: true`.

**Usage** : pour enchaîner des traits dans le même sens, ouvrir la main pour revenir, puis
reprendre la posture. Garder la posture en revenant fait défiler en arrière (c'est ce que le
test réel montrait : épisodes mélangeant les deux sens).

**Vérification** : `analyse_defilement.py` sur `2026-12-22_16-59-41.csv` redonne exactement
le rejeu pavé tactile précédent (0 cran sur les négatifs, mêmes chiffres ligne par ligne).

## 2026-12-22 (suite) — Défilement dans un tableur : glisser parasites, veille, gain horizontal

Test réel dans un tableur (log `2026-12-22_17-46-38`). Le défilement marche ; trois
problèmes.

**1. Glisser parasites juste après un défilement.** 4 des 5 glisser de la séance démarraient
77, 93, 109 et 266 ms après la sortie du défilement. La main était basse (wrist_y 0,77-0,88)
et la distance pouce-majeur valait 0,11-0,26 : en relâchant la posture après un trait vers
le bas, les doigts se replient vers le pouce, et la machine y voit un pincement à trois
doigts.

- Nouveau réglage `scroll.post_exit_block_ms: 400`. Pendant ce délai après une sortie,
  aucun nouveau pincement n'est accepté (ni clic, ni clic droit, ni glisser), et le log
  indique `entry_block = apres_defilement`.
- Un pincement commencé pendant le délai et encore tenu après ne déclenche rien tant qu'il
  n'a pas été relâché (doigts au-dessus des seuils de sortie) : pas de glisser différé.
- Tests : les 4 épisodes sont extraits du log (`tests/real_sequences_scroll.py`) et rejoués
  avec les réglages du projet. La machine sort du défilement au même instant que le log
  (à 70 ms près). Sans le délai, elle **reproduit les glisser aux instants exacts du log**
  (59 234, 91 561, 92 984 ms…) ; avec le délai, plus rien. S'y ajoutent un contact à
  495 ms qui donne un clic normal, un contact pendant le délai refusé (et la raison
  journalisée), et un pincement tenu au-delà du délai qui ne déclenche rien avant d'être
  relâché.

**2. Veille déclenchée par un trait vers le bas.** La main finissait en bas de l'image
(wrist_y 0,93-0,97). Le délai `rest_ms` (500 ms) avait couru pendant le défilement, et la
machine passait en veille 60 ms après la sortie (81 968 → 82 031 et 85 452 → 85 514 ms).

- Pendant l'état DÉFILEMENT, le compteur « main baissée » ne tourne pas, et il repart de
  zéro à la sortie : la veille ne peut arriver qu'après `rest_ms` entiers hors défilement.
- Tests : les deux séquences du log (même sortie qu'enregistrée), plus un scénario main
  baissée pendant tout le défilement puis veille au moins 500 ms après la sortie.

**3. L'horizontal défilait moins vite que le vertical.** À trait égal, il y avait autant de
crans (environ 20), mais dans un tableur un cran horizontal déplace moins de colonnes qu'un
cran vertical de lignes.

- Nouveau réglage `scroll.gain_horizontal: 9` (1,5 fois `gain`), validé ; `gain` reste celui
  du vertical. Un test vérifie le rapport 1,5 à trait égal.

Le rejeu v6 (`analyse_defilement.py`) est identique au précédent : aucun geste de cet
enregistrement ne tombait dans les 400 ms suivant une sortie.

## 2026-12-22 — Défilement validé en usage réel le 22/12/2026

Test réel dans un tableur avec le correctif 81f9e44 (log `2026-12-22_17-58-59`, enregistré
sur ce commit sans modification locale). Le défilement à deux doigts, façon pavé tactile,
est validé :

- pas de sélection parasite après un défilement ;
- pas de veille anticipée ;
- défilement horizontal au bon rythme (`gain_horizontal` 9).

Branche `defilement-deux-doigts` fusionnée dans `main`. Étape suivante prévue : la vue des
fenêtres.

## 2026-12-22 — Défilement horizontal par flèches du clavier

Branche `defilement-fleches`. Constat lors d'un test réel : dans **PowerPoint en diaporama**
et dans **Canva**, le défilement à deux doigts ne faisait rien (molette ignorée), alors que
les flèches du clavier fonctionnent.

**Décision** : vertical à la molette (inchangé), horizontal aux flèches, par défaut.

- Réglages par axe `scroll.vertical_output` et `scroll.horizontal_output` (`wheel` ou
  `arrows`), validés ; défaut wheel / arrows.
- En flèches, la posture et le suivi sont les mêmes (ancrage, bande morte, verrouillage et
  changement d'axe, débrayage main ouverte, blocage après sortie). Une pression de flèche
  est envoyée chaque fois que le parcours sur l'axe verrouillé atteint `arrow_step`
  (0,25 taille de main).
- Accumulateur : le reste est gardé entre les images, et remis à zéro à chaque entrée en
  défilement et à chaque changement d'axe. Il est gardé lors d'un court trou de posture, qui
  n'est pas une nouvelle entrée. Une tolérance d'arrondi est ajoutée : 5 × 0,05 doit faire
  une flèche.
- Sens naturel : main vers la gauche → Right (diapositive suivante), vers la droite → Left ;
  en vertical, main vers le haut → Down, vers le bas → Up. Inversé si `natural: false`.
  `gain_horizontal` ne sert qu'en molette.
- Touches envoyées par pynput (`Key.left`, …). Simulation : « [simulation] flèche droite ».
  Nouvel événement `KeyPress` et nouvelle colonne de log `scroll_key`. `analyse_log.py`
  liste les flèches de chaque épisode.

**Effets de bord des flèches** : dans un tableur, elles déplacent la cellule active ; dans
un champ de texte, le curseur de saisie. Pour revenir à la molette horizontale :
`horizontal_output: wheel`.

**Rejeu v6** (`analyse_defilement.py`, nouvelle colonne « flèches ») :

- vertical inchangé : mêmes crans, sens par rapport à la main 100 %, même sens par rapport
  au métronome. Seul `defil_vertical_profil_main_droite` passe de 199/201 à 199/199 sur le
  bon axe : ses 2 crans horizontaux parasites ne sont plus de la molette, et restent sous
  `arrow_step` ;
- flèches par séquence horizontale, toutes dans le sens de la main (100 %) :

| séquence | main droite | main gauche |
|---|---|---|
| `defil_horizontal` | D39 G43 | D70 G63 |
| `defil_horizontal_profil` | D54 G61 | D47 G47 |
| `defil_lent` (moitié horizontale) | D2 G2 | D8 G11 |

- négatifs : 0 cran, 0 flèche.

Le délai « premier cran » ne compte que la molette : les séquences horizontales n'y
figurent plus (n = 11 au lieu de 13).

## 2026-12-22 (suite) — Flèches : une diapositive par trait

Test réel (PowerPoint, Canva) : les flèches fonctionnent, mais elles sont trop sensibles.
Avec `arrow_step` 0,25, un trait normal (environ 0,5 taille de main) envoyait 2 flèches,
donc 2 diapositives.

**Changement** : nouveau réglage `scroll.arrows_per_stroke: true` (défaut).

- En sortie flèches, **une seule flèche par entrée en défilement**. Elle part quand le
  parcours sur l'axe verrouillé atteint `arrow_trigger` (nouveau réglage, 0,2 taille de
  main), dans le sens du trait (sens naturel inchangé).
- Ensuite, plus aucune flèche jusqu'à la sortie du défilement, y compris pour un retour dans
  l'autre sens. Un court trou de posture (reprise sans nouvelle entrée) ne compte pas comme
  un nouveau trait.
- Si l'axe bascule vers un axe à la molette en cours d'épisode, la molette fonctionne
  normalement.
- Pour la diapositive suivante : ouvrir la main (débrayage), revenir, refaire le trait.
- `arrows_per_stroke: false` garde l'ancien comportement (une flèche par `arrow_step`).

Tests :

- un trait court au-dessus du seuil, ou un trait long, donne 1 flèche ; sous le seuil, rien ;
- un aller-retour sans sortie donne 1 flèche ;
- deux traits séparés par une nouvelle entrée donnent 2 flèches ;
- un trou de posture court ne donne pas de 2e flèche ;
- `natural: false` inverse le sens, et la molette marche toujours après une bascule d'axe ;
- l'ancien mode est inchangé (tests réglés en `arrows_per_stroke: false`) ;
- dans la vraie boucle `app.run` : deux traits horizontaux longs séparés par une main ouverte
  donnent exactement 2 flèches droite.

**Rejeu v6** : une flèche par séquence horizontale (G1 ou D1, toutes dans le sens de la main),
puisque chacune est un seul épisode où la posture est tenue pendant tous les allers-retours ;
`defil_lent` donne D1 G1 (main droite, 2 épisodes) et D1 (main gauche). 0 flèche et 0 cran
sur les négatifs. Le vertical est inchangé.

Dans `defil_horizontal_profil`, la colonne « bon axe » vaut 1/22 (main droite) et 1/12 (main
gauche) : après la flèche, la main dérive, l'axe bascule vers le vertical, et ce sont des
crans de molette verticaux qui sont comptés à tort sur la consigne horizontale.

## 2026-12-22 (suite) — Flèches : axe figé après la flèche du trait

Effet de bord relevé au rejeu (`defil_horizontal_profil`) : après la flèche d'un trait, la
main dérive, l'axe bascule vers le vertical (relock) et des crans de molette partent.

**Correction** : en mode `arrows_per_stroke`, une fois la flèche de l'épisode envoyée, l'axe
est figé jusqu'à la sortie du défilement. Il n'y a plus de changement d'axe ni de cran de
molette. Le changement d'axe reste possible AVANT la flèche (trait qui commence de travers).

Tests :

- flèche puis dérive verticale : aucun cran, l'axe reste horizontal ;
- trait qui commence vertical puis bascule horizontal avant le seuil : 1 flèche, puis plus
  rien (ni cran, ni flèche) ;
- trait vertical seul : identique en mode « une flèche par trait » et en mode
  `arrow_step`.

Le test qui attendait la molette après une bascule postérieure à la flèche est remplacé :
c'est le comportement corrigé.

**Rejeu v6** : après la flèche, plus rien ne part (main gauche : 1/12 → 1/10, 2 crans
postérieurs supprimés). La colonne « bon axe » de `defil_horizontal_profil` reste à 1/22
(main droite) et 1/10 (main gauche), mais l'ordre des événements montre que **tous les crans
restants partent AVANT la flèche** :

- main droite : 21 crans verticaux de 344 à environ 1 550 ms, puis la flèche à 1 577 ms ;
- main gauche : 9 crans avant la flèche à 689 ms.

La main de profil commence le trait de travers : l'axe se verrouille d'abord en vertical,
puis bascule. C'est le cas « relock avant la flèche », gardé volontairement. Le supprimer
(par exemple, aucune molette avant que le trait ait choisi entre flèche et molette) serait
une autre décision.

## 2026-12-22 — Flèches horizontales validées en usage réel le 22/12/2026

Test réel dans PowerPoint (diaporama) et Canva (logs `2026-12-22_18-38-35` et
`2026-12-22_18-43-34`) :

- 92 flèches, toujours une par trait ;
- vertical à la molette inchangé.

Branche `defilement-fleches` fusionnée dans `main`.
