//! De-doppler par arbre de Taylor.
//!
//! Pour une matrice D[t][f] (nt pas de temps, une puissance de 2, par n canaux), calcule
//! pour chaque dérive entière j in 0..nt et chaque canal de départ f la somme des valeurs le
//! long de la droite qui part de (t=0, f) et finit à (t=nt-1, f+j) : j canaux de dérive au total,
//! donc j/(nt-1) canaux par pas de temps. Coût : O(nt * log2(nt) * n) au lieu de O(nt² * n).
//!
//! Récurrence (blocs de h lignes -> 2h lignes), avec a = j>>1 et s = a + (j&1) :
//!   S2h[j][f] = A[a][f] + B[a][f + s]      (A = première moitié du temps, B = seconde)
//! Les sommes dont la droite sort de la matrice (f + décalage >= n) comptent 0 pour la partie
//! hors limites : les nt-1 derniers canaux sont donc à ignorer (effet de bord).
//!
//! Limite : la dérive maximale est de 1 canal par pas de temps. Pour chercher des dérives plus
//! fortes, on regroupe les canaux par `fscrunch` (somme de blocs de canaux adjacents).
//! Seules les dérives positives (en indice de canal) sont couvertes ; pour les négatives,
//! on inverse l'axe des canaux (`Matrix::reversed`).

use crate::filterbank::Filterbank;
use rayon::prelude::*;

/// Taille (en canaux fins) d'un canal grossier pour les produits GBT/GUPPI : 2^20.
pub const COARSE: usize = 1 << 20;

/// Traitement du pic central (DC) de chaque canal grossier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dc {
    /// Aucun traitement.
    Aucun,
    /// Remplacé par la médiane des 64 canaux voisins (défaut).
    Mediane,
    /// Remplacé par la moyenne des deux canaux voisins (comme turboSETI).
    Voisins,
}

pub struct Matrix {
    pub nt: usize,
    pub n: usize,
    pub data: Vec<f32>, // nt lignes de n valeurs
}

fn median_in_place(v: &mut [f32]) -> f32 {
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

impl Matrix {
    /// Charge tout le fichier en regroupant `fscrunch` canaux adjacents (somme).
    /// Si `fix_dc`, le canal central (pic DC de la FFT) est remplacé par la médiane de ses voisins.
    pub fn load(fb: &Filterbank, fscrunch: usize, fix_dc: bool) -> Matrix {
        Self::load_range(fb, fscrunch, if fix_dc { Dc::Mediane } else { Dc::Aucun }, 0, fb.nchans() / fscrunch, false)
    }

    /// Charge une fenêtre de `ncols` colonnes regroupées à partir de `col0` dans le domaine de recherche.
    /// Si `reverse`, le domaine est celui de l'axe des canaux inversé (dérives de sens opposé) :
    /// la colonne j du domaine est la colonne `n_total - 1 - j` du fichier, et la fenêtre est renvoyée
    /// déjà inversée. Les pics DC (au centre de chaque canal grossier) sont corrigés avant l'inversion.
    pub fn load_range(fb: &Filterbank, fscrunch: usize, dc_mode: Dc, col0: usize, ncols: usize, reverse: bool) -> Matrix {
        let nt = fb.ntimes();
        let nch = fb.nchans();
        let n_total = nch / fscrunch;
        assert!(col0 + ncols <= n_total);
        // fenêtre dans les colonnes d'origine (regroupées) du fichier
        let o0 = if reverse { n_total - col0 - ncols } else { col0 };
        let (f0, nf) = (o0 * fscrunch, ncols * fscrunch); // canaux fins lus
        let mut data = vec![0f32; nt * ncols];
        // `row` : canaux fins déjà lus de la ligne `t` ; `out` : la ligne de la matrice (canaux regroupés)
        let finit = |t: usize, row: &mut [f32], out: &mut [f32]| {
            if dc_mode != Dc::Aucun {
                // Un pic DC au centre de chaque canal grossier (2^20 canaux fins pour les produits
                // GBT/GUPPI ; un seul pic au milieu si la taille n'est pas un multiple).
                let coarse = if nch % COARSE == 0 { COARSE } else { nch };
                for dc in (coarse / 2..nch).step_by(coarse) {
                    if dc < f0 || dc >= f0 + nf {
                        continue;
                    }
                    if dc_mode == Dc::Voisins {
                        // moyenne des deux canaux voisins (turboSETI), lus dans le fichier si hors fenêtre
                        let lire = |c: usize| -> f32 {
                            if c >= f0 && c < f0 + nf {
                                row[c - f0]
                            } else {
                                let mut v = [0f32; 1];
                                fb.read_range(t, c, &mut v);
                                v[0]
                            }
                        };
                        let (g, d) = (lire(dc - 1), lire((dc + 1).min(nch - 1)));
                        row[dc - f0] = (g + d) / 2.0;
                        continue;
                    }
                    // médiane des voisins lue dans le fichier (et non dans la fenêtre) : le résultat ne
                    // dépend pas de l'endroit où la fenêtre coupe le voisinage du pic
                    let lo = dc.saturating_sub(32);
                    let hi = (dc + 32).min(nch);
                    let voisins: Vec<f32> = if lo >= f0 && hi <= f0 + nf {
                        row[lo - f0..hi - f0].to_vec() // voisinage entièrement dans la fenêtre (cas courant)
                    } else {
                        let mut v = vec![0f32; hi - lo];
                        fb.read_range(t, lo, &mut v);
                        v
                    };
                    let mut nb: Vec<f32> = (lo..hi).zip(voisins).filter(|&(i, _)| i != dc).map(|(_, v)| v).collect();
                    row[dc - f0] = median_in_place(&mut nb);
                }
            }
            for (o, g) in out.iter_mut().zip(row.chunks_exact(fscrunch)) {
                *o = g.iter().sum();
            }
            if reverse {
                out.reverse();
            }
        };
        if fb.lectures_paralleles() {
            data.par_chunks_mut(ncols).enumerate().for_each(|(t, out)| {
                let mut row = vec![0f32; nf];
                fb.read_range(t, f0, &mut row);
                finit(t, &mut row, out);
            });
        } else {
            // HDF5 : lectures par groupes de lignes, l'un après l'autre (la bibliothèque parallélise elle-même la
            // décompression ; un appel par groupe évite le coût fixe d'un appel par ligne quand il y a beaucoup de lignes)
            let g = ((64usize << 20) / nf).clamp(1, nt);
            let mut tampon = vec![0f32; g * nf];
            let mut t0 = 0;
            while t0 < nt {
                let k = g.min(nt - t0);
                fb.read_rows(t0, k, f0, &mut tampon[..k * nf]);
                for r in 0..k {
                    let t = t0 + r;
                    finit(t, &mut tampon[r * nf..(r + 1) * nf], &mut data[t * ncols..(t + 1) * ncols]);
                }
                t0 += k;
            }
        }
        Matrix { nt, n: ncols, data }
    }

    /// Matrice « cisaillée » : la ligne t est décalée de `b*t` canaux vers les basses
    /// positions (out[t][f] = in[t][f + b*t], 0 hors limites). Une droite de dérive totale
    /// `j + b*(nt-1)` dans la matrice d'origine devient une droite de dérive `j` : l'arbre peut
    /// ainsi couvrir le bloc de dérives [b*(nt-1), (b+1)*(nt-1)] (méthode des « drift blocks »
    /// de turboSETI : populate_tree avec roll=drift_block).
    pub fn sheared(&self, b: usize) -> Matrix {
        let mut data = vec![0f32; self.nt * self.n];
        self.shear_into(b, &mut data);
        Matrix { nt: self.nt, n: self.n, data }
    }

    /// Comme `sheared`, mais écrit dans un tampon existant (taille nt*n), sans allocation.
    pub fn shear_into(&self, b: usize, out: &mut [f32]) {
        let n = self.n;
        out.par_chunks_mut(n).enumerate().for_each(|(t, row)| {
            let s = (b * t).min(n);
            row[..n - s].copy_from_slice(&self.data[t * n + s..(t + 1) * n]);
            row[n - s..].fill(0.0);
        });
    }

    /// Même matrice avec l'axe des canaux inversé (pour les dérives négatives).
    pub fn reversed(&self) -> Matrix {
        let mut data = self.data.clone();
        data.par_chunks_mut(self.n).for_each(|r| r.reverse());
        Matrix { nt: self.nt, n: self.n, data }
    }
}

/// Médiane et écart-type robuste (MAD x 1,4826) estimés sur un sous-échantillon régulier
/// (au plus ~65 536 valeurs) : suffisant pour des lignes de ~10^6 canaux et ~16x plus rapide.
fn bruit(valid: &[f32]) -> (f32, f64) {
    let pas = (valid.len() / 65536).max(1);
    let mut tmp: Vec<f32> = valid.iter().step_by(pas).copied().collect();
    let med = median_in_place(&mut tmp);
    let mut dev: Vec<f32> = tmp.iter().map(|x| (x - med).abs()).collect();
    let mad = (median_in_place(&mut dev) as f64 * 1.4826).max(f64::MIN_POSITIVE);
    (med, mad)
}

/// Arbre de Taylor : renvoie nt lignes de n valeurs ; ligne j = somme le long de la dérive j.
pub fn taylor(m: &Matrix) -> Vec<f32> {
    let mut cur = m.data.clone();
    let mut next = vec![0f32; m.nt * m.n];
    taylor_inplace(&mut cur, &mut next, m.nt, m.n);
    cur
}

/// Même calcul sans allocation : `cur` contient les données en entrée et le résultat en sortie,
/// `next` est un tampon de travail de même taille (son contenu est écrasé).
pub fn taylor_inplace(cur: &mut Vec<f32>, next: &mut Vec<f32>, nt: usize, n: usize) {
    assert!(nt.is_power_of_two(), "nt doit être une puissance de 2 (ici {nt})");
    assert_eq!(cur.len(), nt * n);
    assert_eq!(next.len(), nt * n);
    let mut h = 1; // taille des blocs actuels
    while h < nt {
        let size = 2 * h;
        {
            let old = &*cur;
            next.par_chunks_mut(n).enumerate().for_each(|(r, out)| {
                let (nb, j) = (r / size, r % size);
                let a = j >> 1;
                let s = a + (j & 1);
                let ra = &old[(2 * nb * h + a) * n..][..n];
                let rb = &old[((2 * nb + 1) * h + a) * n..][..n];
                out.par_chunks_mut(65536).enumerate().for_each(|(ci, chunk)| {
                    let f0 = ci * 65536;
                    for (k, o) in chunk.iter_mut().enumerate() {
                        let f = f0 + k;
                        *o = ra[f] + if f + s < n { rb[f + s] } else { 0.0 };
                    }
                });
            });
        }
        std::mem::swap(cur, next);
        h = size;
    }
}

#[derive(Debug, Clone)]
pub struct Hit {
    pub drift: usize,   // dérive totale en canaux (regroupés) sur nt-1 pas
    pub channel: usize, // canal (regroupé) de départ, à t=0
    pub snr: f64,       // en écarts-types robustes (médiane / MAD) de la ligne de dérive
}

/// Meilleur candidat de chaque dérive, avec un bruit estimé par médiane/MAD sur la ligne.
pub fn best_per_drift(sums: &[f32], nt: usize, n: usize) -> Vec<Hit> {
    (0..nt)
        .into_par_iter()
        .map(|j| {
            let row = &sums[j * n..(j + 1) * n];
            let valid = &row[..n.saturating_sub(nt)]; // on ignore le bord
            let (med, mad) = bruit(valid);
            let (ch, &v) = valid.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            Hit { drift: j, channel: ch, snr: (v as f64 - med as f64) / mad }
        })
        .collect()
}

/// Tous les candidats au-dessus de `snr_min`, puis élagage (voir `elague`).
/// Le bruit (médiane/MAD) est commun à toutes les dérives : sous le bruit seul, les sommes de
/// toutes les dérives suivent la même loi, et le meilleur candidat est alors celui de plus grande
/// somme (comme turboSETI, qui n'utilise qu'une médiane et un écart-type globaux).
pub fn find_hits(sums: &[f32], nt: usize, n: usize, snr_min: f64, fenetre: usize) -> Vec<Hit> {
    let valid_n = n.saturating_sub(nt);
    let (med, mad) = bruit_commun((0..nt).map(|j| &sums[j * n..j * n + valid_n]));
    let seuil = med as f64 + snr_min * mad;
    let cands: Vec<Hit> = (0..nt)
        .into_par_iter()
        .flat_map_iter(|j| {
            sums[j * n..j * n + valid_n]
                .iter()
                .enumerate()
                .filter(move |&(_, &v)| v as f64 >= seuil)
                .map(move |(ch, &v)| Hit { drift: j, channel: ch, snr: (v as f64 - med as f64) / mad })
                .collect::<Vec<_>>()
        })
        .collect();
    elague(cands, fenetre)
}

/// Médiane et MAD x 1,4826 de l'ensemble des lignes, sur un sous-échantillon régulier (~65 536 valeurs).
pub(crate) fn bruit_commun<'a>(lignes: impl Iterator<Item = &'a [f32]>) -> (f32, f64) {
    let lignes: Vec<&[f32]> = lignes.collect();
    let total: usize = lignes.iter().map(|l| l.len()).sum();
    bruit_commun_pas(lignes.into_iter(), pas_echantillon(total))
}

/// Pas du sous-échantillonnage régulier pour `total` valeurs (cible : ~65 536 valeurs).
pub(crate) fn pas_echantillon(total: usize) -> usize {
    (total / 65536).max(1)
}

/// Comme `bruit_commun`, avec un pas de sous-échantillonnage imposé (1 = toutes les valeurs, pour
/// des lignes déjà sous-échantillonnées, par exemple par le GPU).
pub(crate) fn bruit_commun_pas<'a>(lignes: impl Iterator<Item = &'a [f32]>, pas: usize) -> (f32, f64) {
    let mut v: Vec<f32> = lignes.flat_map(|l| l.iter().step_by(pas).copied()).collect();
    let med = median_in_place(&mut v);
    let mut dev: Vec<f32> = v.iter().map(|x| (x - med).abs()).collect();
    let mad = (median_in_place(&mut dev) as f64 * 1.4826).max(f64::MIN_POSITIVE);
    (med, mad)
}

/// Garde le candidat le plus fort, écarte ceux à moins de `fenetre` canaux de lui, et ainsi de suite.
pub fn elague(mut cands: Vec<Hit>, fenetre: usize) -> Vec<Hit> {
    cands.sort_by(|a, b| b.snr.total_cmp(&a.snr));
    // canaux déjà gardés, triés : on teste le voisin le plus proche de chaque côté en O(log K)
    let mut canaux: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut gardes: Vec<Hit> = Vec::new();
    for c in cands {
        let ch = c.channel;
        let trop_proche = canaux.range(ch.saturating_sub(fenetre)..=ch.saturating_add(fenetre)).next().is_some();
        if !trop_proche {
            canaux.insert(ch);
            gardes.push(c);
        }
    }
    gardes
}

/// Largeur de tuile par défaut (canaux de sortie) : nt x (TUILE + nt) f32, x2 tampons, doit tenir en cache L2.
pub const TUILE: usize = 2048;

/// Étages de l'arbre sur une tuile (nt lignes de largeur w), résultat dans `cur`.
fn arbre_local(cur: &mut Vec<f32>, next: &mut Vec<f32>, nt: usize, w: usize) {
    let mut h = 1;
    while h < nt {
        let size = 2 * h;
        {
            let old = &*cur;
            for r in 0..nt {
                let (nb, j) = (r / size, r % size);
                let a = j >> 1;
                let sh = (a + (j & 1)).min(w);
                let ra = &old[(2 * nb * h + a) * w..][..w];
                let rb = &old[((2 * nb + 1) * h + a) * w..][..w];
                let out = &mut next[r * w..][..w];
                let (o1, o2) = out.split_at_mut(w - sh);
                for ((o, x), y) in o1.iter_mut().zip(&ra[..w - sh]).zip(&rb[sh..]) {
                    *o = x + y;
                }
                o2.copy_from_slice(&ra[w - sh..]);
            }
        }
        std::mem::swap(cur, next);
        h = size;
    }
}

/// Remplit la tuile commençant au canal `f0` : tuile[t][c] = m[t][f0 + b*t + c] (0 hors limites).
fn remplit_tuile(m: &Matrix, b: usize, f0: usize, w: usize, tuile: &mut [f32]) {
    for t in 0..m.nt {
        let dst = &mut tuile[t * w..(t + 1) * w];
        let debut = f0 + b * t;
        if debut >= m.n {
            dst.fill(0.0);
        } else {
            let dispo = (m.n - debut).min(w);
            dst[..dispo].copy_from_slice(&m.data[t * m.n + debut..t * m.n + debut + dispo]);
            dst[dispo..].fill(0.0);
        }
    }
}

/// Recherche complète d'un bloc de dérives `b`, par tuiles de canaux qui tiennent dans le cache :
/// cisaillement + arbre + seuillage sont fusionnés, on ne lit les données qu'une fois et on n'écrit
/// aucune matrice intermédiaire. Le bruit (médiane/MAD commune à toutes les dérives) est estimé en une première
/// passe sur ~32 tuiles régulièrement réparties (toutes si la matrice est petite).
/// Renvoie les candidats déjà élagués ; `drift` = j dans le bloc (ajouter b*(nt-1) pour le total).
pub fn search_block(m: &Matrix, b: usize, snr_min: f64, fenetre: usize, tuile: usize, segment: usize) -> Vec<Hit> {
    let cands = search_block_brut(m, b, snr_min, tuile, segment);
    let profil = std::env::var_os("SETI_PROFIL").is_some();
    let t_el = std::time::Instant::now();
    let r = elague(cands, fenetre);
    if profil { eprintln!("  [profil] élagage : {:?} -> {} gardés", t_el.elapsed(), r.len()); }
    r
}

/// Comme `search_block` mais renvoie tous les candidats au-dessus du seuil (un par canal, dans l'ordre
/// des canaux) sans élagage : permet de traiter un fichier par fenêtres puis d'élaguer globalement.
pub fn search_block_brut(m: &Matrix, b: usize, snr_min: f64, tuile: usize, segment: usize) -> Vec<Hit> {
    search_block_brut_bruit(m, b, snr_min, tuile, segment, None, 0)
}

/// Comme `search_block_brut`, avec éventuellement le bruit imposé : `ext[s]` = (médiane, écart-type) du
/// segment `s` de la fenêtre (même formule de SNR pour tous les segments : (valeur - médiane) / écart-type).
/// `jmin` : première dérive du bloc prise en compte (1 pour exclure la dérive nulle, comme turboSETI).
/// Sans `ext`, le bruit est estimé sur un échantillon de tuiles (médiane / MAD).
pub fn search_block_brut_bruit(
    m: &Matrix,
    b: usize,
    snr_min: f64,
    tuile: usize,
    segment: usize,
    ext: Option<&[(f32, f64)]>,
    jmin: usize,
) -> Vec<Hit> {
    let (nt, n) = (m.nt, m.n);
    assert!(nt.is_power_of_two());
    let valid_n = n.saturating_sub(nt);
    let w = tuile + nt;
    let ntuiles = valid_n.div_ceil(tuile);
    if ntuiles == 0 {
        return Vec::new();
    }
    // Le bruit est estimé séparément dans chaque « segment » de canaux (un canal grossier de
    // l'instrument), car la réponse de l'instrument varie beaucoup sur une bande large.
    let seg_tuiles = (segment / tuile).max(1);
    let nseg = ntuiles.div_ceil(seg_tuiles);
    let seg_de = |ti: usize| ti / seg_tuiles;
    let calcule = |ti: usize, cur: &mut Vec<f32>, next: &mut Vec<f32>| {
        remplit_tuile(m, b, ti * tuile, w, cur);
        arbre_local(cur, next, nt, w);
    };
    let nouveaux = || (vec![0f32; nt * w], vec![0f32; nt * w]);

    let profil = std::env::var_os("SETI_PROFIL").is_some();
    let t_ph1 = std::time::Instant::now();
    let stats: Vec<(f32, f64)> = if let Some(e) = ext {
        assert!(e.len() >= nseg, "bruit imposé : {} segments fournis, {} nécessaires", e.len(), nseg);
        e[..nseg].to_vec()
    } else {
        let mut echantillon: Vec<usize> = Vec::new();
        for s in 0..nseg {
            let (a, z) = (s * seg_tuiles, ((s + 1) * seg_tuiles).min(ntuiles));
            let pas = ((z - a) / 32).max(1);
            echantillon.extend((a..z).step_by(pas));
        }
        // phase 1 : bruit par dérive
        let parts: Vec<(usize, Vec<Vec<f32>>)> = echantillon
            .par_iter()
            .map_init(nouveaux, |(cur, next), &ti| {
                calcule(ti, cur, next);
                let largeur = tuile.min(valid_n - ti * tuile);
                (seg_de(ti), (0..nt).map(|j| cur[j * w..j * w + largeur].to_vec()).collect())
            })
            .collect();
        (0..nseg)
            .into_par_iter()
            .map(|s| bruit_commun(parts.iter().filter(|(sg, _)| *sg == s).flat_map(|(_, p)| p.iter().map(|l| l.as_slice()))))
            .collect()
    };
    let seuils: Vec<f32> = stats.iter().map(|&(med, mad)| (med as f64 + snr_min * mad) as f32).collect();

    if profil { eprintln!("  [profil] phase 1 (bruit) : {:?}", t_ph1.elapsed()); }
    let t_ph2 = std::time::Instant::now();
    // phase 2 : toutes les tuiles, seuillage
    let cands: Vec<Hit> = (0..ntuiles)
        .into_par_iter()
        .map_init(nouveaux, |(cur, next), ti| {
            calcule(ti, cur, next);
            let largeur = tuile.min(valid_n - ti * tuile);
            // Pour chaque canal, seule la meilleure dérive compte : toute autre dérive du même
            // canal serait de toute façon écartée par l'élagage (même canal = dans la fenêtre).
            // Cela borne le nombre de candidats à un par canal, même sur des données pleines de RFI.
            let mut meilleur = vec![f32::NEG_INFINITY; largeur];
            let mut derive = vec![0u16; largeur];
            for j in jmin..nt {
                let ligne = &cur[j * w..j * w + largeur];
                for ((m, d), &v) in meilleur.iter_mut().zip(derive.iter_mut()).zip(ligne) {
                    if v > *m {
                        *m = v;
                        *d = j as u16;
                    }
                }
            }
            let mut out = Vec::new();
            let (med, mad) = stats[seg_de(ti)];
            let seuil = seuils[seg_de(ti)];
            for (c, (&v, &d)) in meilleur.iter().zip(&derive).enumerate() {
                if v >= seuil {
                    out.push(Hit { drift: d as usize, channel: ti * tuile + c, snr: (v as f64 - med as f64) / mad });
                }
            }
            out
        })
        .flatten()
        .collect();
    if profil { eprintln!("  [profil] phase 2 (tuiles + seuil) : {:?}, {} candidats avant élagage", t_ph2.elapsed(), cands.len()); }
    cands
}

/// Statistiques de bruit de turboSETI (`comp_stats`) : médiane, puis écart-type (population) des valeurs
/// comprises entre les percentiles 5 et 95 (interpolation linéaire des percentiles, comme numpy).
pub fn stats_turboseti(vals: &mut [f32]) -> (f32, f64) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let pos = (vals.len() - 1) as f64 * p / 100.0;
        let (i, f) = (pos.floor() as usize, pos - pos.floor());
        let (a, b) = (vals[i] as f64, vals[(i + 1).min(vals.len() - 1)] as f64);
        a + (b - a) * f
    };
    let (bas, med, haut) = (pct(5.0), pct(50.0), pct(95.0));
    let (mut n, mut somme, mut somme2) = (0f64, 0f64, 0f64);
    for &v in vals.iter() {
        let v = v as f64;
        if v >= bas && v <= haut {
            n += 1.0;
            somme += v;
            somme2 += v * v;
        }
    }
    let moy = somme / n.max(1.0);
    let var = (somme2 / n.max(1.0) - moy * moy).max(0.0);
    (med as f32, var.sqrt().max(f64::MIN_POSITIVE))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    /// Décalage (en canaux) de la droite de dérive j à la ligne t, selon la récurrence de l'arbre.
    fn offset(t: usize, nt: usize, j: usize) -> usize {
        if nt == 1 {
            return 0;
        }
        let h = nt / 2;
        let a = j >> 1;
        let s = a + (j & 1);
        if t < h { offset(t, h, a) } else { s + offset(t - h, h, a) }
    }

    #[test]
    fn derive_totale_du_decalage() {
        // la dernière ligne doit être décalée de j canaux au total
        for nt in [2usize, 4, 8, 16] {
            for j in 0..nt {
                assert_eq!(offset(nt - 1, nt, j), j, "nt={nt} j={j}");
            }
        }
    }

    #[test]
    fn egal_a_la_somme_directe() {
        for nt in [2usize, 4, 8, 16] {
            let n = 200;
            let mut rng = Lcg(42);
            let data: Vec<f32> = (0..nt * n).map(|_| rng.next()).collect();
            let m = Matrix { nt, n, data: data.clone() };
            let out = taylor(&m);
            for j in 0..nt {
                for f in 0..n - nt {
                    let direct: f32 = (0..nt).map(|t| data[t * n + f + offset(t, nt, j)]).sum();
                    let got = out[j * n + f];
                    assert!((direct - got).abs() < 1e-3, "nt={nt} j={j} f={f}: {direct} vs {got}");
                }
            }
        }
    }

    fn injecte(nt: usize, n: usize, f0: usize, j: usize, amp: f32, reversed: bool) -> Matrix {
        let mut rng = Lcg(7);
        let mut data: Vec<f32> = (0..nt * n).map(|_| rng.next()).collect();
        for t in 0..nt {
            let f = f0 + offset(t, nt, j);
            let f = if reversed { n - 1 - f } else { f };
            data[t * n + f] += amp;
        }
        Matrix { nt, n, data }
    }

    #[test]
    fn retrouve_un_signal_injecte() {
        let (nt, n) = (16, 4096);
        for j in [0usize, 3, 7, 15] {
            let m = injecte(nt, n, 1000, j, 5.0, false);
            let hits = best_per_drift(&taylor(&m), nt, n);
            let best = hits.iter().max_by(|a, b| a.snr.total_cmp(&b.snr)).unwrap();
            assert_eq!((best.drift, best.channel), (j, 1000), "j={j}");
            assert!(best.snr > 10.0);
        }
    }

    #[test]
    fn retrouve_une_derive_superieure_a_un_canal_par_pas() {
        // 40 canaux de dérive totale sur 15 pas (> 1 canal/pas) : bloc b=2 (30..45), j=10 ou proche
        let (nt, n) = (16, 4096);
        let mut rng = Lcg(9);
        let mut data: Vec<f32> = (0..nt * n).map(|_| rng.next()).collect();
        let (f0, total) = (1000usize, 40usize);
        for t in 0..nt {
            data[t * n + f0 + (total * t + (nt - 1) / 2) / (nt - 1)] += 5.0; // droite arrondie
        }
        let m = Matrix { nt, n, data };
        let mut meilleur = (0.0f64, 0usize, 0usize);
        for b in 0..4 {
            let sums = taylor(&m.sheared(b));
            for h in best_per_drift(&sums, nt, n) {
                if h.snr > meilleur.0 {
                    meilleur = (h.snr, h.drift + b * (nt - 1), h.channel);
                }
            }
        }
        assert!((meilleur.1 as i64 - total as i64).abs() <= 1, "dérive trouvée {}", meilleur.1);
        assert!((meilleur.2 as i64 - f0 as i64).abs() <= 2, "canal {}", meilleur.2);
        assert!(meilleur.0 > 8.0);
    }

    #[test]
    fn recherche_par_tuiles_equivalente_a_la_recherche_globale() {
        let (nt, n) = (16, 5000);
        let mut m = injecte(nt, n, 1234, 9, 4.0, false);
        for t in 0..nt {
            m.data[t * n + 3000 + t / 2] += 3.0;
        }
        for b in [0usize, 2] {
            let ancien = find_hits(&taylor(&m.sheared(b)), nt, n, 8.0, 40);
            for tuile in [256usize, 1000, 4096] {
                let nouveau = search_block(&m, b, 8.0, 40, tuile, usize::MAX);
                let cle = |h: &Vec<Hit>| h.iter().map(|x| (x.drift, x.channel)).collect::<Vec<_>>();
                assert_eq!(cle(&ancien), cle(&nouveau), "b={b} tuile={tuile}");
                for (x, y) in ancien.iter().zip(&nouveau) {
                    assert!((x.snr - y.snr).abs() < 1e-3 * x.snr.abs().max(1.0), "snr {} vs {}", x.snr, y.snr);
                }
            }
        }
    }

    #[test]
    fn statistiques_turboseti_sur_0_a_100() {
        // numpy : percentile([5,50,95]) de 0..=100 = 5, 50, 95 ; écart-type de 5..=95 = sqrt((91^2 - 1) / 12)
        let mut v: Vec<f32> = (0..=100).map(|x| x as f32).collect();
        let (med, sd) = stats_turboseti(&mut v);
        assert!((med - 50.0).abs() < 1e-6);
        assert!((sd - ((91.0f64 * 91.0 - 1.0) / 12.0).sqrt()).abs() < 1e-6, "{sd}");
        // l'ordre des valeurs ne compte pas, et les valeurs aberrantes (hors 5-95 %) sont ignorées
        let mut w: Vec<f32> = (0..=100).rev().map(|x| x as f32).collect();
        w.push(1e9);
        let (med2, sd2) = stats_turboseti(&mut w);
        assert!(med2 > 49.0 && med2 < 52.0 && sd2 < 30.0, "{med2} {sd2}");
    }

    #[test]
    fn bruit_impose_donne_le_meme_resultat_que_le_bruit_estime_quand_il_est_identique() {
        let (nt, n) = (16, 5000);
        let m = injecte(nt, n, 1234, 9, 4.0, false);
        let estime = search_block_brut(&m, 0, 8.0, 256, usize::MAX);
        // on récupère les mêmes (médiane, MAD) via la fonction commune sur toutes les sommes valides
        let sums = taylor(&m);
        let valid = n - nt;
        let (med, mad) = bruit_commun((0..nt).map(|j| &sums[j * n..j * n + valid]));
        let impose = search_block_brut_bruit(&m, 0, 8.0, 256, usize::MAX, Some(&[(med, mad)]), 0);
        assert!(!estime.is_empty());
        assert_eq!(estime.len(), impose.len());
    }

    #[test]
    fn retrouve_une_derive_negative_par_inversion() {
        let (nt, n) = (16, 4096);
        let m = injecte(nt, n, 1000, 6, 5.0, true); // en réalité dérive négative
        let hits = best_per_drift(&taylor(&m.reversed()), nt, n);
        let best = hits.iter().max_by(|a, b| a.snr.total_cmp(&b.snr)).unwrap();
        assert_eq!((best.drift, best.channel), (6, 1000));
    }
}
