//! Recherche complète de signaux à bande étroite dans un fichier filterbank.

use crate::dat::Candidat;
use crate::dedoppler::{elague, search_block_brut, Hit, Matrix, COARSE, TUILE};
use crate::filterbank::Filterbank;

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
}

impl Default for Params {
    fn default() -> Self {
        Self { fscrunch: 1, snr_min: 25.0, max_drift_hz_s: 1.0, gpu: false, gpu_morceau: None, chunk_segments: None }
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
        blocs_par_sens: max_ch.div_ceil(nt - 1).max(1),
        duree_obs_s: nt as f64 * fb.header.tsamp,
    }
}

pub fn search(fb: &Filterbank, p: &Params) -> Result<Vec<Candidat>, String> {
    let nt = fb.ntimes();
    if nt < 2 || !nt.is_power_of_two() {
        return Err(format!("le nombre de pas de temps doit être une puissance de 2 (>= 2) ; ce fichier en a {nt}"));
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
    let segment = if fb.nchans() % COARSE == 0 { COARSE / p.fscrunch } else { usize::MAX };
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

    let mut cands: Vec<Candidat> = Vec::new();

    if p.gpu {
        // GPU : la matrice complète est chargée une fois (le GPU gère lui-même ses morceaux)
        #[cfg(not(feature = "gpu"))]
        return Err("ce programme a été compilé sans GPU : recompiler avec --features gpu".into());
        #[cfg(feature = "gpu")]
        {
            let m = Matrix::load(fb, p.fscrunch, true);
            let t_init = std::time::Instant::now();
            let mut gpu = crate::gpu::Gpu::new(&m, blocs, p.gpu_morceau)?;
            if std::env::var_os("SETI_PROFIL").is_some() {
                eprintln!("  [profil] initialisation GPU (contexte, NVRTC, transfert matrice) : {:?}", t_init.elapsed());
            }
            for inverse in [false, true] {
                for b in 0..blocs {
                    for hit in gpu.search_block(b, inverse, p.snr_min, fenetre, TUILE, segment)? {
                        cands.push(convertit(&hit, b, inverse));
                    }
                }
            }
        }
    } else {
        // CPU : fenêtres de `chunk_segments` canaux grossiers (+ recouvrement pour le cisaillement et
        // l'arbre), pour borner la mémoire. Les candidats bruts de chaque fenêtre sont regroupés par
        // (sens, bloc) puis élagués globalement : résultats identiques à un traitement en une fois.
        let chunk_cols = match p.chunk_segments {
            Some(c) if segment != usize::MAX => c.max(1) * segment,
            // par défaut : fenêtre d'environ 1 Gio de données (au moins 1 canal grossier). Des fenêtres trop
            // petites ralentissent (coût fixe par fenêtre et par bloc de dérive), trop grandes coûtent de la mémoire.
            None if segment != usize::MAX => (FENETRE_OCTETS / (4 * nt) / segment).max(1) * segment,
            _ => n_total,
        }
        .min(n_total);
        let halo = nt + blocs.saturating_sub(1) * (nt - 1);
        for inverse in [false, true] {
            let mut seaux: Vec<Vec<Hit>> = vec![Vec::new(); blocs];
            let mut c0 = 0;
            while c0 < n_total {
                let c1 = (c0 + chunk_cols).min(n_total);
                let fin = if c1 == n_total { n_total } else { (c1 + halo).min(n_total) };
                let w = Matrix::load_range(fb, p.fscrunch, true, c0, fin - c0, inverse);
                for b in 0..blocs {
                    for mut hit in search_block_brut(&w, b, p.snr_min, TUILE, segment) {
                        if c1 < n_total && hit.channel >= c1 - c0 {
                            continue; // appartient à la fenêtre suivante
                        }
                        hit.channel += c0;
                        seaux[b].push(hit);
                    }
                }
                c0 = c1;
            }
            for (b, seau) in seaux.into_iter().enumerate() {
                for hit in elague(seau, fenetre) {
                    cands.push(convertit(&hit, b, inverse));
                }
            }
        }
    }
    // Élagage final entre blocs et entre les deux sens : on garde le plus fort dans la fenêtre.
    cands.sort_by(|x, y| y.snr.total_cmp(&x.snr));
    let w = fenetre * p.fscrunch;
    let mut gardes: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut uniques: Vec<Candidat> = Vec::new();
    for c in cands {
        if gardes.range(c.index.saturating_sub(w)..=c.index.saturating_add(w)).next().is_none() {
            gardes.insert(c.index);
            uniques.push(c);
        }
    }
    Ok(uniques)
}
