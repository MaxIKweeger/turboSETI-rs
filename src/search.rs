//! Recherche complète de signaux à bande étroite dans un fichier filterbank.

use crate::dat::Candidat;
use crate::dedoppler::{search_block_brut_bruit, stats_turboseti, Dc, Hit, Matrix, TUILE};
use std::collections::VecDeque;
use crate::filterbank::Filterbank;

/// Mode de calcul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Bruit : médiane et MAD (écart-type robuste) d'un échantillon de tuiles, communs à toutes les dérives ;
    /// la dérive nulle est cherchée (défaut).
    #[default]
    Robuste,
    /// Compatible turboSETI : bruit = médiane et écart-type (valeurs entre les percentiles 5 et 95) du spectre
    /// sommé sur le temps, par canal grossier ; dérive nulle exclue ; élagage par canal grossier. Les SNR
    /// sont directement comparables à ceux de turboSETI.
    TurboSeti,
}

/// Taille visée (octets) d'une fenêtre de données traitée à la fois sur le CPU.
const FENETRE_OCTETS: usize = 1 << 30;

#[derive(Debug, Clone)]
pub struct Params {
    /// Nombre de canaux adjacents sommés avant la recherche (1 = résolution complète).
    pub fscrunch: usize,
    /// Seuil de détection, en écarts-types robustes (médiane/MAD).
    pub snr_min: f64,
    /// Dérive maximale recherchée, en valeur absolue (Hz/s), dans les deux sens.
    pub max_drift_hz_s: f64,
    /// Utiliser le GPU (CUDA) ; nécessite la fonctionnalité `gpu` à la compilation.
    pub gpu: bool,
    /// Force le mode GPU « par morceaux » avec cette largeur de colonnes (tests ; sinon automatique).
    pub gpu_morceau: Option<usize>,
    /// Nombre de canaux grossiers (2^20 canaux) traités à la fois sur le CPU (par défaut : ~1 Gio de données) :
    /// borne la mémoire utilisée. Sans effet pour un fichier sans structure en canaux grossiers ni avec le GPU.
    pub chunk_segments: Option<usize>,
    /// Mode de calcul (définition du SNR, dérive nulle, élagage).
    pub mode: Mode,
}

impl Default for Params {
    fn default() -> Self {
        Self { fscrunch: 1, snr_min: 25.0, max_drift_hz_s: 1.0, gpu: false, gpu_morceau: None, chunk_segments: None, mode: Mode::Robuste }
    }
}

/// Informations de la recherche, pour affichage et en-tête du fichier .dat.
#[derive(Debug, Clone)]
pub struct Resume {
    pub df_hz: f64,
    pub pas_derive_hz_s: f64,
    pub blocs_par_sens: usize,
    pub duree_obs_s: f64,
}

pub fn resume(fb: &Filterbank, p: &Params) -> Resume {
    let nt = fb.ntimes();
    let df_hz = fb.header.foff.abs() * 1e6 * p.fscrunch as f64;
    let span = (nt - 1) as f64 * fb.header.tsamp;
    let max_ch = (p.max_drift_hz_s * span / df_hz).ceil() as usize;
    Resume {
        df_hz,
        pas_derive_hz_s: df_hz / span,
        // Nombre de blocs de dérive par sens. turboSETI : floor(dérive_max / (résolution x nt)) + 1 (il s'arrête donc
        // un peu en deçà de la dérive demandée) ; mode normal : on couvre au moins la dérive demandée.
        blocs_par_sens: if p.mode == Mode::TurboSeti {
            ((p.max_drift_hz_s * span / df_hz / nt as f64).floor() as usize + 1).max(1)
        } else {
            max_ch.div_ceil(nt - 1).max(1)
        },
        duree_obs_s: nt as f64 * fb.header.tsamp,
    }
}

/// Statistiques de bruit « turboSETI » de chaque segment (canal grossier) du fichier : une passe de lecture.
fn bruit_turbo_fichier(fb: &Filterbank, fscrunch: usize, segment: usize, n_total: usize) -> Vec<(f32, f64)> {
    let seg = segment.min(n_total);
    let nseg = n_total.div_ceil(seg);
    let par_fenetre = (FENETRE_OCTETS / (4 * fb.ntimes()) / seg).max(1); // segments par fenêtre
    let mut stats = Vec::with_capacity(nseg);
    let mut g = 0;
    while g < nseg {
        let k = par_fenetre.min(nseg - g);
        let (c0, c1) = (g * seg, ((g + k) * seg).min(n_total));
        let w = Matrix::load_range(fb, fscrunch, Dc::Aucun, c0, c1 - c0, false); // turboSETI calcule ses statistiques avant la correction du DC
        let somme: Vec<f32> = (0..w.n).map(|c| (0..w.nt).map(|t| w.data[t * w.n + c]).sum()).collect();
        let mut morceaux: Vec<Vec<f32>> = somme.chunks(seg).map(|c| c.to_vec()).collect();
        use rayon::prelude::*;
        stats.extend(morceaux.par_iter_mut().map(|v| stats_turboseti(v)).collect::<Vec<_>>());
        g += k;
    }
    stats
}

pub fn search(fb: &Filterbank, p: &Params) -> Result<Vec<Candidat>, String> {
    let nt = fb.ntimes();
    if nt < 2 || !nt.is_power_of_two() {
        return Err(format!("le nombre de pas de temps doit être une puissance de 2 (>= 2) ; ce fichier en a {nt} (option --tronquer : ne garder que les {} premiers)", if nt >= 2 { nt.next_power_of_two() / 2 } else { 2 }));
    }
    if p.fscrunch == 0 || fb.nchans() / p.fscrunch <= nt {
        return Err("fscrunch invalide : trop peu de canaux restent".into());
    }
    let h = &fb.header;
    let r = resume(fb, p);
    let n_total = fb.nchans() / p.fscrunch;
    let span = (nt - 1) as f64 * h.tsamp;
    // Indice de canal qui croît => fréquence qui baisse si foff < 0.
    let signe_freq = if h.foff < 0.0 { -1.0 } else { 1.0 };
    let max_ch = (p.max_drift_hz_s * span / r.df_hz).ceil() as usize;
    // Fenêtre d'élagage comme turboSETI (tophitsearch) : 2 x dérive max en canaux.
    let fenetre = 2 * max_ch;
    // Bruit estimé par canal grossier (2^20 canaux fins) si le fichier en contient plusieurs.
    let coarse = fb.canal_grossier();
    let segment = if coarse % p.fscrunch == 0 && coarse < fb.nchans() { coarse / p.fscrunch } else { usize::MAX };
    // Largeur de tuile : la plus grande puissance de 2 (<= 2048) qui divise exactement le segment, pour que les
    // tuiles ne chevauchent jamais deux canaux grossiers.
    let tuile = if segment == usize::MAX { TUILE } else { [2048usize, 1024, 512, 256, 128, 64].into_iter().find(|t| segment % t == 0).unwrap_or(64) };
    let blocs = r.blocs_par_sens;

    // Transforme un candidat brut (domaine de recherche) en candidat du fichier.
    let convertit = |hit: &Hit, b: usize, inverse: bool| -> Candidat {
        let drift = hit.drift + b * (nt - 1);
        let (canal, sens) = if inverse { (n_total - 1 - hit.channel, -1.0) } else { (hit.channel, 1.0) };
        let c_orig = canal * p.fscrunch;
        let f = |c: usize| h.fch1 + h.foff * c as f64;
        Candidat {
            drift_hz_s: sens * signe_freq * drift as f64 * r.df_hz / span,
            snr: hit.snr,
            freq_mhz: f(c_orig),
            index: c_orig,
            freq_start_mhz: f(c_orig),
            freq_end_mhz: f(c_orig + p.fscrunch - 1),
        }
    };

    // Bruit imposé (mode turboSETI) : statistiques par canal grossier, dans l'ordre du domaine de recherche
    // (inversé pour les dérives de sens opposé).
    let seg_effectif = if segment == usize::MAX { n_total } else { segment };
    let compat = p.mode == Mode::TurboSeti;
    // Ordre des deux sens : en mode turboSETI les dérives positives (Hz/s) sont traitées en premier, ce qui
    // départage les égalités exactes comme lui (la première rencontrée gagne).
    let sens_ordre = if compat && signe_freq < 0.0 { [true, false] } else { [false, true] };
    let dc_mode = if compat { Dc::Voisins } else { Dc::Mediane };
    let stats_fichier: Option<Vec<(f32, f64)>> =
        if compat { Some(bruit_turbo_fichier(fb, p.fscrunch, seg_effectif, n_total)) } else { None };
    let bruit_domaine = |inverse: bool| -> Option<Vec<(f32, f64)>> {
        stats_fichier.as_ref().map(|st| if inverse { st.iter().rev().copied().collect() } else { st.clone() })
    };

    let mut cands: Vec<Candidat> = Vec::new();

    if p.gpu {
        // GPU : la matrice est envoyée au GPU par fenêtres directement depuis le fichier (le GPU gère aussi ses morceaux)
        #[cfg(not(feature = "gpu"))]
        return Err("ce programme a été compilé sans GPU : recompiler avec --features gpu".into());
        #[cfg(feature = "gpu")]
        {
            let t_init = std::time::Instant::now();
            let mut gpu = crate::gpu::Gpu::new(fb, p.fscrunch, dc_mode, blocs, p.gpu_morceau)?;
            if std::env::var_os("SETI_PROFIL").is_some() {
                eprintln!("  [profil] initialisation GPU (contexte, NVRTC, transfert matrice) : {:?}", t_init.elapsed());
            }
            let valid_n = n_total.saturating_sub(nt);
            let aligne = segment != usize::MAX && gpu.morceau() >= segment;
            if !gpu.est_resident() && aligne {
                // Mode par morceaux (matrice plus grande que la mémoire du GPU). Les morceaux de colonnes du fichier
                // sont alignés sur des canaux grossiers ; chacun est lu et envoyé UNE fois, puis traité dans les deux
                // sens (colonnes q0..q1 : sorties q0..q1 dans un sens, n-q1..n-q0 dans l'axe inversé). Pendant ce
                // temps, un fil séparé lit le morceau suivant.
                let pas = gpu.morceau() / segment * segment;
                let morceaux: Vec<(usize, usize, usize, usize)> = (0..n_total)
                    .step_by(pas)
                    .map(|q0| {
                        let q1 = (q0 + pas).min(n_total);
                        let (lo, hi) = gpu.plage_physique(q0, q1);
                        (q0, q1, lo, hi)
                    })
                    .collect();
                let bruits: Vec<_> = sens_ordre.iter().map(|&inverse| bruit_domaine(inverse)).collect();
                let lit = |lo: usize, hi: usize| {
                    let t = std::time::Instant::now();
                    let w = Matrix::load_range(fb, p.fscrunch, dc_mode, lo, hi - lo, false);
                    if std::env::var_os("SETI_PROFIL").is_some() {
                        eprintln!("  [gpu] morceau, colonnes {lo}..{hi} : lecture {:?}", t.elapsed());
                    }
                    w
                };
                // candidats de chaque sens, rangés ensuite dans l'ordre de `sens_ordre` (départage des égalités)
                let mut par_sens: [Vec<Candidat>; 2] = [Vec::new(), Vec::new()];
                let mut traite = |&(q0, q1, lo, _): &(usize, usize, usize, usize), w: Matrix| -> Result<(), String> {
                    gpu.installe(lo, &w)?;
                    drop(w);
                    for (k, &inverse) in sens_ordre.iter().enumerate() {
                        let (r0, r1) = if inverse { (n_total - q1, (n_total - q0).min(valid_n)) } else { (q0, q1.min(valid_n)) };
                        if r0 >= r1 {
                            continue;
                        }
                        for b in 0..blocs {
                            for hit in gpu.search_block(b, inverse, p.snr_min, fenetre, tuile, segment, bruits[k].as_deref(), compat, Some((r0, r1)))? {
                                par_sens[k].push(convertit(&hit, b, inverse));
                            }
                        }
                    }
                    Ok(())
                };
                // SETI_GPU_PRECHARGE=0 : pas de lecture anticipée (un seul morceau à la fois en mémoire du CPU)
                if std::env::var("SETI_GPU_PRECHARGE").is_ok_and(|v| v == "0") {
                    for m in &morceaux {
                        traite(m, lit(m.2, m.3))?;
                    }
                } else {
                    std::thread::scope(|portee| -> Result<(), String> {
                        // canal sans tampon : au plus un morceau lu d'avance
                        let (envoi, reception) = std::sync::mpsc::sync_channel(0);
                        let (morceaux_lus, lit) = (&morceaux, &lit);
                        portee.spawn(move || {
                            for m in morceaux_lus {
                                if envoi.send(lit(m.2, m.3)).is_err() {
                                    break; // le traitement s'est arrêté sur une erreur
                                }
                            }
                        });
                        // `reception` est détruit à la sortie, même sur erreur : le fil de lecture s'arrête alors
                        for (m, w) in morceaux.iter().zip(reception) {
                            traite(m, w)?;
                        }
                        Ok(())
                    })?;
                }
                for v in par_sens {
                    cands.extend(v);
                }
            } else {
                for inverse in sens_ordre {
                    let ext = bruit_domaine(inverse);
                    for b in 0..blocs {
                        for hit in gpu.search_block(b, inverse, p.snr_min, fenetre, tuile, segment, ext.as_deref(), compat, None)? {
                            cands.push(convertit(&hit, b, inverse));
                        }
                    }
                }
            }
        }
    } else {
        // CPU : fenêtres de `chunk_segments` canaux grossiers (+ recouvrement pour le cisaillement et
        // l'arbre), pour borner la mémoire. Les candidats bruts sont élagués globalement à la fin :
        // résultats identiques à un traitement en une fois.
        let chunk_cols = match p.chunk_segments {
            Some(c) if segment != usize::MAX => c.max(1) * segment,
            // par défaut : fenêtre d'environ 1 Gio de données (au moins 1 canal grossier). Des fenêtres trop
            // petites ralentissent (coût fixe par fenêtre et par bloc de dérive), trop grandes coûtent de la mémoire.
            None if segment != usize::MAX => (FENETRE_OCTETS / (4 * nt) / segment).max(1) * segment,
            _ => n_total,
        }
        .min(n_total);
        let halo = nt + blocs.saturating_sub(1) * (nt - 1);
        for inverse in sens_ordre {
            let st_domaine = bruit_domaine(inverse);
            let mut c0 = 0;
            while c0 < n_total {
                let c1 = (c0 + chunk_cols).min(n_total);
                let fin = if c1 == n_total { n_total } else { (c1 + halo).min(n_total) };
                let w = Matrix::load_range(fb, p.fscrunch, dc_mode, c0, fin - c0, inverse);
                // statistiques des segments de cette fenêtre (complétées par des valeurs neutres si besoin)
                let ext: Option<Vec<(f32, f64)>> = st_domaine.as_ref().map(|st| {
                    let g0 = c0 / seg_effectif;
                    let besoin = (fin - c0).div_ceil(seg_effectif) + 1;
                    (0..besoin).map(|i| st.get(g0 + i).copied().unwrap_or((0.0, 1.0))).collect()
                });
                for b in 0..blocs {
                    let jmin = if compat && b == 0 { 1 } else { 0 }; // turboSETI exclut la dérive nulle
                    for mut hit in search_block_brut_bruit(&w, b, p.snr_min, tuile, segment, ext.as_deref(), jmin) {
                        if c1 < n_total && hit.channel >= c1 - c0 {
                            continue; // appartient à la fenêtre suivante
                        }
                        hit.channel += c0;
                        cands.push(convertit(&hit, b, inverse));
                    }
                }
                c0 = c1;
            }
        }
    }
    // Élagage final (voir `domination`) ; en mode turboSETI la fenêtre ne dépasse pas le canal grossier.
    let segment_fin = if compat && segment != usize::MAX { Some(coarse) } else { None };
    Ok(domination(cands, fenetre * p.fscrunch, segment_fin))
}

/// Élagage de turboSETI (`tophitsearch`) : on garde pour chaque canal la meilleure détection (à égalité la
/// première rencontrée), puis on écarte toute détection qui a, à moins de `fenetre` canaux, une détection de
/// SNR STRICTEMENT supérieur (à égalité, les deux sont gardées). Si `segment` est donné, la fenêtre ne
/// déborde pas du canal grossier. Résultat trié par SNR décroissant.
fn domination(cands: Vec<Candidat>, fenetre: usize, segment: Option<usize>) -> Vec<Candidat> {
    let mut ordre: Vec<usize> = (0..cands.len()).collect();
    ordre.sort_by_key(|&i| cands[i].index); // tri stable : l'ordre d'arrivée est conservé à égalité
    let mut uniq: Vec<usize> = Vec::new();
    for &i in &ordre {
        match uniq.last().copied() {
            Some(l) if cands[l].index == cands[i].index => {
                if cands[i].snr > cands[l].snr {
                    *uniq.last_mut().unwrap() = i;
                }
            }
            _ => uniq.push(i),
        }
    }
    let m = uniq.len();
    let groupe = |k: usize| segment.map(|s| cands[uniq[k]].index / s);
    let mut gardes = vec![false; m];
    let mut debut = 0;
    while debut < m {
        let g = groupe(debut);
        let mut fin = debut;
        while fin < m && groupe(fin) == g {
            fin += 1;
        }
        // maximum glissant du SNR sur la fenêtre [index - fenetre, index + fenetre] (file monotone)
        let mut dq: VecDeque<usize> = VecDeque::new();
        let mut suivant = debut;
        for i in debut..fin {
            let ci = cands[uniq[i]].index;
            while suivant < fin && cands[uniq[suivant]].index <= ci + fenetre {
                let sj = cands[uniq[suivant]].snr;
                while let Some(&dernier) = dq.back() {
                    if cands[uniq[dernier]].snr <= sj {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(suivant);
                suivant += 1;
            }
            while let Some(&premier) = dq.front() {
                if cands[uniq[premier]].index + fenetre < ci {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            let max = cands[uniq[*dq.front().unwrap()]].snr;
            gardes[i] = max <= cands[uniq[i]].snr;
        }
        debut = fin;
    }
    let mut res: Vec<Candidat> = (0..m).filter(|&i| gardes[i]).map(|i| cands[uniq[i]].clone()).collect();
    res.sort_by(|a, b| b.snr.total_cmp(&a.snr));
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(index: usize, snr: f64) -> Candidat {
        Candidat { drift_hz_s: 0.0, snr, freq_mhz: 0.0, index, freq_start_mhz: 0.0, freq_end_mhz: 0.0 }
    }
    fn indices(v: &[Candidat]) -> Vec<usize> {
        let mut i: Vec<usize> = v.iter().map(|x| x.index).collect();
        i.sort();
        i
    }

    #[test]
    fn domination_garde_le_plus_fort_de_la_fenetre() {
        let r = domination(vec![c(100, 10.0), c(120, 30.0), c(500, 5.0)], 50, None);
        assert_eq!(indices(&r), vec![120, 500]);
        assert_eq!(r[0].index, 120); // trié par SNR décroissant
    }

    #[test]
    fn domination_garde_les_egalites_comme_turboseti() {
        let r = domination(vec![c(100, 10.0), c(110, 10.0), c(120, 10.0)], 50, None);
        assert_eq!(indices(&r), vec![100, 110, 120]);
    }

    #[test]
    fn domination_n_est_pas_gloutonne() {
        // 130 est dominé par 100 (plus fort, dans la fenêtre de 30) même si 100 est lui-même dominé par 70
        // (turboSETI : on écarte toute détection qui a un voisin strictement plus fort, quel que soit son sort)
        let r = domination(vec![c(70, 50.0), c(100, 40.0), c(130, 30.0)], 30, None);
        assert_eq!(indices(&r), vec![70]);
    }

    #[test]
    fn domination_meilleur_par_canal_et_premiere_rencontree_a_egalite() {
        let mut a = c(100, 10.0);
        a.drift_hz_s = 1.0;
        let mut b = c(100, 10.0);
        b.drift_hz_s = 2.0;
        let mut d = c(100, 12.0);
        d.drift_hz_s = 3.0;
        let r = domination(vec![a.clone(), b], 10, None);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].drift_hz_s, 1.0); // égalité : la première gagne
        let r = domination(vec![a, d], 10, None);
        assert_eq!(r[0].drift_hz_s, 3.0); // strictement plus fort : il remplace
    }

    #[test]
    fn domination_par_canal_grossier() {
        // 99 et 101 sont voisins mais dans deux canaux grossiers différents (taille 100) : pas de domination
        let r = domination(vec![c(99, 10.0), c(101, 30.0)], 50, Some(100));
        assert_eq!(indices(&r), vec![99, 101]);
        let r = domination(vec![c(99, 10.0), c(101, 30.0)], 50, None);
        assert_eq!(indices(&r), vec![101]);
    }
}
