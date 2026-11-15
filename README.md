# seti : recherche de signaux à bande étroite dans des fichiers filterbank

Outil en ligne de commande (Rust) qui lit un fichier **filterbank SIGPROC (`.fil`)** et cherche des
signaux à bande étroite avec **dérive de fréquence** (de-doppler), comme
[turboSETI](https://github.com/UCBerkeleySETI/turbo_seti). Le résultat est un fichier `.dat` au
format texte de turboSETI.

État : prototype validé sur un fichier réel (Voyager 1) et des données synthétiques. Ce n'est pas
un remplacement éprouvé de turboSETI (voir « Limites »).

## Utilisation

```
cargo build --release
target/release/seti <fichier.fil> [fscrunch=1] [snr=25] [max_drift_hz_s=1.0] [sortie.dat] [options]
```

- `fscrunch` : nombre de canaux adjacents sommés avant la recherche (1 = résolution complète).
- `snr` : seuil de détection, en écarts-types robustes (médiane/MAD).
- `max_drift_hz_s` : dérive maximale recherchée, dans les deux sens.
- `--gpu` : calcul sur GPU NVIDIA (voir « GPU » ci-dessous).
- `--compat-turboseti` : mode compatible turboSETI (voir « Comparaison avec turboSETI »).
- `--pol=N` : polarisation analysée pour un fichier à plusieurs polarisations (0 par défaut).
- `--tronquer` : si le nombre de pas de temps n'est pas une puissance de 2, ne garder que les `2^k` premiers
  (avec un avertissement) au lieu de refuser le fichier.
- Sortie par défaut : `<fichier>.dat`.

Fichiers HDF5 (`.h5`, format Breakthrough Listen / blimpy : jeu de données `data` en
temps × polarisations × canaux, filtre bitshuffle + LZ4) : compiler avec `--features hdf5`
(bibliothèque Rust pure `rust-hdf5`, aucune bibliothèque C à installer), puis
`seti fichier.h5`. L'extension `.h5`/`.hdf5` choisit le lecteur. Sans cette option, un `.h5` est
refusé avec un message clair.

Formats de valeurs : 32 bits (`float32`), 8 et 16 bits (entiers non signés, convertis en flottants), pour
les `.fil` comme pour les `.h5`. Le nombre de pas de temps doit être une puissance de 2 (sinon : erreur,
ou `--tronquer`). Une seule polarisation est analysée à la fois (`--pol`).

## Méthode

1. Lecture en mémoire mappée (`memmap2`) ; l'en-tête SIGPROC est lu d'après l'implémentation de
   référence de `blimpy`. Les données ne sont pas alignées sur 4 octets (début à l'octet 382 pour
   Voyager) : elles sont décodées valeur par valeur.
2. **Arbre de Taylor** : pour chaque dérive entière `j` et chaque canal de départ, somme des valeurs
   le long de la droite correspondante, en `O(nt · log nt · n)`. Ne couvre que 1 canal de dérive
   par pas de temps.
3. **Blocs de dérive** (comme turboSETI, `populate_tree`) : pour aller au-delà, les lignes sont
   décalées de `b·t` canaux (« cisaillement ») avant l'arbre, un bloc par tranche de `nt−1` canaux.
   Pas de dérive : `Δf / ((nt−1)·Δt)`, identique à turboSETI.
4. Dérives négatives : même calcul sur l'axe des canaux inversé.
5. **Calcul par tuiles** de 2 048 canaux qui tiennent dans le cache : cisaillement, arbre et
   seuillage sont fusionnés, la matrice n'est lue qu'une fois. Parallélisation avec `rayon`.
6. Bruit : médiane et MAD communs à toutes les dérives, estimés sur ~32 tuiles **par canal grossier**
   (la réponse de l'instrument varie beaucoup sur une bande large ; une seule estimation globale donnait
   des millions de faux candidats sur un fichier GBT de 66 M canaux). La largeur d'un canal grossier est
   **déduite de l'en-tête** : `nchans / round(bande / 2,9296875 MHz)` (2^20 canaux pour la plupart des fichiers
   GBT à 2,79 Hz, mais 1 032 192 ou 1 033 216 pour d'autres produits ; sans structure exploitable, le fichier
   entier est un seul canal). Le pic DC de chaque canal grossier est remplacé par la médiane de ses 64 voisins.
7. Élagage comme le `tophitsearch` de turboSETI : une détection est écartée si, à moins de 2 × (dérive max en
   canaux), une autre a un SNR strictement supérieur.

## Résultats mesurés (Windows, CPU, 3 exécutions, processus entier)

| Fichier | seti | turboSETI 2.3.2 |
|---|---|---|
| Voyager 1, 64 Mio (16 pas × 1 048 576 canaux), ±1 Hz/s | 0,24 s | 5,4 s (dont 2,6 s de démarrage Python) |
| Synthétique, 256 Mio (64 pas × 1 048 576 canaux), ±1 Hz/s | 1,3 s | 11,7 s (idem) |

Fichier GBT réel plus gros (`voyager_f1032192_t300_v2.fil`, 504 Mio, 66 060 288 canaux × 2 pas de
temps, VOYAGER1, 2016) : analyse complète en 3,5 s, 22 candidats, dont la porteuse de Voyager
(8420,2164 MHz, −0,107 Hz/s) et ses deux bandes latérales à ±22,6 kHz ; la plupart des autres sont
à dérive nulle (raies fixes ou RFI), non vérifiés un par un. turboSETI **n'a pas pu être comparé**
sur ce fichier : blimpy le rejette (« HDF5 Time-dimension data corruption », il lit le 3e pas de
temps et le fichier n'en a que 2).

Sur Voyager (16 pas), les 3 candidats (porteuse à 8419,297028 MHz, −0,3776 Hz/s, canal 747 929, et deux
bandes latérales à ±22,66 kHz, −0,398 Hz/s) sont **identiques à ceux de turboSETI** en fréquence,
canal et dérive. Sur le fichier synthétique, les 2 signaux injectés sont retrouvés aux bons canaux,
avec les mêmes dérives que turboSETI.

## Mémoire et gros fichiers

Sur le CPU, un fichier à structure en canaux grossiers (voir ci-dessus) est traité par fenêtres d'environ 1 Gio de données (au moins 1 canal grossier, + recouvrement
pour le cisaillement et l'arbre), puis les candidats bruts sont regroupés et élagués globalement : **résultats identiques** à un
traitement en une seule fois (test `fenetres_identiques_a_un_seul_bloc`, avec des signaux qui traversent
les frontières, et comparaison sur le fichier de 4 Gio). `SETI_CANAUX_GROSSIERS=<n>` change la taille des
fenêtres. Sans cette structure, le fichier est traité en une
fois : la mémoire est alors proportionnelle à la taille du fichier. Le GPU lit la matrice par
fenêtres directement depuis le fichier et l'envoie sur la carte (pas de copie complète sur le CPU).
Les fichiers HDF5 sont lus ligne par ligne (la décompression est parallélisée par la bibliothèque) :
une lecture parallèle imbriquée avait provoqué un blocage avec le GPU sur le fichier de 4 Gio.

Mesures (une exécution chacune) sur un vrai fichier GBT de 4 Gio (67 M canaux × 16 pas ; Windows, 64 Go de RAM) :

| | temps | mémoire privée (pic) | working set (pic) |
|---|---|---|---|
| seti CPU (fenêtres ~1 Gio, défaut) | 7,4 s | 2,1 Gio | 6,1 Gio (dont ~4 Gio de pages du fichier mappé en mémoire) |
| seti CPU (fenêtres de 4 canaux grossiers, `SETI_CANAUX_GROSSIERS=4`) | 7,7 s | 0,5 Gio | 4,5 Gio |
| seti GPU (matrice envoyée par fenêtres, sans copie complète sur le CPU) | 3,2 s | 4,8 Gio (la mémoire du GPU y est comptée) | 4,5 Gio |
| seti CPU, fichier `.h5` | 11,6 s | 1,2 Gio | 1,2 Gio |
| seti GPU, fichier `.h5` | 5,6 s | 4,6 Gio | 0,4 Gio |
| turboSETI 2.3.2 CPU (64 canaux grossiers, sur le `.h5` converti) | 73 s | 3,0 Gio | 1,7 Gio |
| turboSETI GPU (CuPy) | 61 s | non remesuré | 1,8 Gio |

(Le « working set » inclut les pages du fichier mappé en mémoire, récupérables par le système ; la
« mémoire privée » est la mémoire réellement allouée par le processus.)
Une mesure antérieure à 12,3 Gio pour le CPU venait de la version qui chargeait toute la matrice.
Compromis : des fenêtres plus petites réduisent la mémoire mais ajoutent un coût fixe par fenêtre et par
bloc de dérive (fichier de 504 Mio à 2 pas de temps : 3,5 s avec une seule fenêtre, 6,7 s avec des fenêtres
de 4 canaux grossiers, 12,7 s avec des fenêtres de 1 canal grossier).

## GPU (optionnel)

```
cargo build --release --features gpu
target/release/seti <fichier.fil> --gpu
```

Moteur CUDA (crate `cudarc`, noyaux compilés à l'exécution avec NVRTC et mis en cache dans le dossier
temporaire ; testé avec CUDA Toolkit 13.3 et une RTX 4070 Ti). **Résultats identiques** au CPU (mêmes
candidats, canaux, dérives et SNR) sur les 3 fichiers de test, et un test automatique
(`gpu_identique_au_cpu`).

Deux chemins :
- **fusionné** (jusqu'à 64 pas de temps) : un seul noyau charge une tuile de colonnes en mémoire
  partagée, y fait cisaillement + tous les étages de l'arbre, puis échantillonne le bruit (phase 1) ou
  seuille (phase 2). Aucune matrice intermédiaire : seule la matrice d'entrée occupe la mémoire GPU.
- **étagé** (plus de 64 pas de temps) : un noyau par étage en mémoire globale, 3 matrices en mémoire GPU.

Mesures (analyse complète, initialisation GPU de 0,12 à 0,19 s comprise, 3 exécutions) :

| Fichier | CPU | GPU |
|---|---|---|
| Voyager, 64 Mio (16 pas) | 0,20 s | 0,19 s |
| Synthétique, 256 Mio (64 pas) | 1,15 s | 0,35 s |
| Réel GBT, 504 Mio (66 M canaux, 2 pas) | 3,45 s | 1,45 s |

Le temps GPU est maintenant dominé par l'initialisation (contexte CUDA) et par l'estimation du bruit
côté CPU (~7 ms par passe sur le fichier de 504 Mio). Limite : au plus 8 Mi candidats par bloc.
**Matrices plus grandes que la mémoire du GPU** : si la matrice (ou, au-delà de 64 pas, 3 matrices) ne
tient pas, le GPU passe automatiquement en mode « par morceaux » : la matrice reste sur le CPU et on
traite des morceaux de colonnes avec le recouvrement nécessaire (cisaillement + arbre) ; chaque morceau
est envoyé deux fois par passe (bruit, puis seuillage). Résultats identiques au mode résident et au CPU
(vérifié avec des morceaux forcés de 100 000 colonnes sur les 3 fichiers, et par un test automatique pour
les deux chemins). Plus lent car limité par le bus PCIe : 14 s au lieu de 1,4 s sur le fichier de 504 Mio
avec ces petits morceaux. Le mode automatique à grande échelle (matrice réellement > mémoire GPU) n'a pas
pu être testé sur de vraies données de cette taille ; `SETI_GPU_MORCEAU=<colonnes>` force le mode.

Les deux chemins ont un test automatique GPU = CPU (`gpu_identique_au_cpu` : 16 pas, fusionné ;
`gpu_etage_identique_au_cpu` : 128 pas, étagé). Le chemin étagé n'a pas été chronométré sur de gros fichiers.

## Comparaison avec turboSETI

Par défaut, le SNR est calculé avec la médiane et le MAD d'un échantillon de tuiles (plus robuste, plus
sensible). Avec `--compat-turboseti`, le programme reproduit les choix de turboSETI 2.3.2 :
bruit = médiane et écart-type (valeurs entre les percentiles 5 et 95) du spectre sommé sur le temps, par canal
grossier ; dérive nulle exclue ; pic DC remplacé par la moyenne des deux canaux voisins ; élagage par canal
grossier, une détection n'étant écartée que si un voisin de la fenêtre a un SNR strictement supérieur ; départage
des égalités comme lui. Résultats (même `.h5`/`.fil`, `-M 1 -s 25`) : Voyager 3/3 et faux fichier 2/2
candidats identiques (fréquence, dérive, SNR à 0,1 %) ; fichier GBT de 4 Gio : 31 candidats sur 32 identiques,
le dernier ne diffère que d'un pas de dérive sur une égalité exacte de SNR au pic DC. Le mode par défaut utilise
le même élagage (détection écartée si un voisin plus fort existe) : sur le fichier de 4 Gio il garde 45
candidats, tous inclus dans les 64 de l'ancien élagage glouton.

Le mode compatible utilise aussi le même nombre de blocs de dérive que turboSETI : `floor(dérive / (résolution ×
pas de temps)) + 1` par sens, donc un peu moins que la dérive demandée (0,946 Hz/s pour `-M 1` sur HIP56445,
contre 1,10 Hz/s avec l'arrondi vers le haut du mode normal). C'était la cause principale d'écarts de nombre
de candidats avec turboSETI.

### Vraie étoile : HIP56445 (Breakthrough Listen, GBT, bande L, 14,2 Gio en HDF5)

16 pas de temps × 318 230 528 canaux (308 canaux grossiers de 1 033 216 canaux), `-M 1 -s 25`, une exécution
de chaque, temps du processus entier (démarrage de Python compris pour turboSETI) :

| ms | Rust (mode compatible) | Python (turboSETI 2.3.2) | Différence |
|---|---|---|---|
| CPU | 69 179 | 1 291 500 | 1 222 321 |
| GPU | 58 669 | 1 187 100 | 1 128 431 |

En mode normal : CPU 57 011 ms, GPU 39 319 ms, 23 721 candidats (identiques CPU/GPU). En mode compatible :
12 285 candidats (CPU = GPU) contre 12 281 pour turboSETI (CPU = GPU) ; **les 12 281 de turboSETI sont tous
retrouvés** à l'identique (fréquence, dérive, SNR à 0,2 %), nous en avons 4 de plus (cause probable, non
vérifiée : les bords des canaux grossiers). La grande majorité de ces candidats sont des interférences
(raies fixes, bande L) : aucune interprétation astronomique n'est faite ici.

## Écarts avec turboSETI et limites

- En mode par défaut, les valeurs de **SNR** ne sont pas comparables à celles de turboSETI (estimation du bruit
  différente) ; elles le sont avec `--compat-turboseti`. Sous bruit seul, un seuil trop bas (≈ 15) donne des
  faux positifs (queue de la loi du bruit) : rester vers 25 ou plus.
- RA, DEC, SEFD et numéro de canal grossier ne sont pas lus : écrits `N/A` / 0 dans le `.dat`.
- Nombre de pas de temps en puissance de 2 (ou `--tronquer`, qui ignore les pas en trop) ; une seule
  polarisation à la fois ; les entiers 8/16 bits sont lus comme non signés. Les produits 8 bits du GBT ont
  souvent des canaux très larges (ex. 366 kHz pour les fichiers FRB 121102) : ils ne conviennent pas à une
  recherche de signaux étroits. Validation 8 bits : un extrait réel de 116 Mio (8192 pas × 14 848 canaux) donne les
  mêmes candidats que les mêmes valeurs en float32, en `.fil` et en `.h5`.
- HDF5 : validé sur 5 fichiers dont le `.h5` d'origine Breakthrough Listen de Voyager et celui de l'étoile
  HIP56445 (14,2 Gio) ; résultats identiques au `.fil` sur les fichiers convertis ; chaque ligne temporelle est lue puis
  décompressée, le fichier n'est pas utilisé « en place ». Non testé : autres filtres, fichiers
  HDF5 corrompus, fichiers HDF5 à plusieurs polarisations.
- Gros volumes : testé sur des vrais fichiers GBT de 504 Mio, 4 Gio et 14,2 Gio (HDF5, 20 Go une fois
  décompressé) ; les fichiers réels testés ont 2 ou 16 pas de temps (aucun avec beaucoup de pas de temps ET
  beaucoup de canaux).
- La structure en canaux grossiers suppose des canaux de 2,9296875 MHz (convention GBT/Breakthrough Listen) ;
  pour d'autres instruments le fichier est traité comme un seul canal grossier.
- Les effets de bord (les `nt` derniers canaux) sont ignorés.

## Tests

```
cargo test --release
```

- Unitaires : parseur d'en-tête, arbre de Taylor comparé à la somme directe pour toutes les dérives
  et tous les canaux, équivalence recherche par tuiles / recherche globale, format `.dat`.
- Intégration (`tests/integration.rs`) : fichiers `.fil` fabriqués avec signaux injectés (dérives
  opposées, dérive > 1 canal/pas, bruit seul sans faux positif, signaux proches fusionnés, fichiers
  invalides refusés, 8 et 16 bits, polarisations, troncature du nombre de pas de temps, GPU = CPU pour
  les chemins fusionné, étagé et par morceaux, fenêtres CPU = un seul bloc), élagage par domination, largeur
  d'un canal grossier d'après les en-têtes réels, et, si les fichiers sont présents dans `data/` (non versionnés),
  Voyager (identique à turboSETI, SNR compris), l'extrait réel 8 bits et le `.h5` d'origine.
  Avec `--features "gpu hdf5"` : 36 tests ; sans option : 33.
