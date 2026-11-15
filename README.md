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
target/release/seti <fichier.fil> [fscrunch=1] [snr=25] [max_drift_hz_s=1.0] [sortie.dat]
```

- `fscrunch` : nombre de canaux adjacents sommés avant la recherche (1 = résolution complète).
- `snr` : seuil de détection, en écarts-types robustes (médiane/MAD).
- `max_drift_hz_s` : dérive maximale recherchée, dans les deux sens.
- Sortie par défaut : `<fichier>.dat`.

Le fichier doit être en `float32` (`nbits = 32`), avec un nombre de pas de temps qui est une
puissance de 2. Les autres cas sont refusés avec un message d'erreur (pas gérés pour l'instant).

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
   (2^20 canaux fins : la réponse de l'instrument varie beaucoup sur une bande large ; une seule
   estimation globale donnait des millions de faux candidats sur un fichier GBT de 66 M canaux).
   Un pic DC est supprimé au centre de chaque canal grossier. Élagage : on ne
   garde que le candidat le plus fort dans une fenêtre de 2 × (dérive max en canaux), comme le
   `tophitsearch` de turboSETI. Le canal central (pic DC de la FFT) est remplacé par la médiane de
   ses voisins.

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

## Écarts avec turboSETI et limites

- Les valeurs de **SNR** ne sont pas comparables (estimation du bruit différente).
- RA, DEC, SEFD et numéro de canal grossier ne sont pas lus : écrits `N/A` / 0 dans le `.dat`.
- Seuls `float32` et un nombre de pas de temps en puissance de 2 sont gérés ; une seule polarisation
  (la première) ; pas de HDF5 (`.h5`).
- Gros volumes : testé jusqu'à 504 Mio (un seul vrai fichier de cette taille, 2 pas de temps) et
  256 Mio synthétiques. Aucun test sur des fichiers Breakthrough Listen de plusieurs Gio ni sur des
  fichiers à beaucoup de pas de temps ET beaucoup de canaux.
- La taille de canal grossier (2^20) est codée en dur (convention GBT/GUPPI).
- Pas de GPU (turboSETI en propose un, non testé ici).
- Les effets de bord (les `nt` derniers canaux) sont ignorés.

## Tests

```
cargo test --release
```

- Unitaires : parseur d'en-tête, arbre de Taylor comparé à la somme directe pour toutes les dérives
  et tous les canaux, équivalence recherche par tuiles / recherche globale, format `.dat`.
- Intégration (`tests/integration.rs`) : fichiers `.fil` fabriqués avec signaux injectés (dérives
  opposées, dérive > 1 canal/pas, bruit seul sans faux positif, signaux proches fusionnés, fichiers
  invalides refusés) et le vrai fichier Voyager s'il est présent dans `data/voyager.fil`
  (non versionné ; ignoré sinon).
