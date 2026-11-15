//! Recherche complète de signaux à bande étroite dans un fichier filterbank.

use crate::dat::Candidat;
use crate::dedoppler::{search_block, Matrix, COARSE, TUILE};
use crate::filterbank::Filterbank;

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
}

impl Default for Params {
    fn default() -> Self {
        Self { fscrunch: 1, snr_min: 25.0, max_drift_hz_s: 1.0, gpu: false, gpu_morceau: None }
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
    let m = Matrix::load(fb, p.fscrunch, true);
    let r = resume(fb, p);
    let span = (nt - 1) as f64 * h.tsamp;
    // Indice de canal qui croît => fréquence qui baisse si foff < 0.
    let signe_freq = if h.foff < 0.0 { -1.0 } else { 1.0 };
    let max_ch = (p.max_drift_hz_s * span / r.df_hz).ceil() as usize;
    // Fenêtre d'élagage comme turboSETI (tophitsearch) : 2 x dérive max en canaux.
    let fenetre = 2 * max_ch;
    // Bruit estimé par canal grossier (2^20 canaux fins) si le fichier en contient plusieurs.
    let segment = if fb.nchans() % COARSE == 0 { COARSE / p.fscrunch } else { usize::MAX };

    #[cfg(feature = "gpu")]
    let mut gpu = if p.gpu {
        let t_init = std::time::Instant::now();
        let g = crate::gpu::Gpu::new(&m, r.blocs_par_sens, p.gpu_morceau)?;
        if std::env::var_os("SETI_PROFIL").is_some() {
            eprintln!("  [profil] initialisation GPU (contexte, NVRTC, transfert matrice) : {:?}", t_init.elapsed());
        }
        Some(g)
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    if p.gpu {
        return Err("ce programme a été compilé sans GPU : recompiler avec --features gpu".into());
    }

    let mut cands: Vec<Candidat> = Vec::new();
    for inverse in [false, true] {
        #[cfg(feature = "gpu")]
        let mat = if gpu.is_some() { None } else if inverse { Some(m.reversed()) } else { Some(Matrix { nt, n: m.n, data: m.data.clone() }) };
        #[cfg(not(feature = "gpu"))]
        let mat = if inverse { m.reversed() } else { Matrix { nt, n: m.n, data: m.data.clone() } };
        for b in 0..r.blocs_par_sens {
            #[cfg(feature = "gpu")]
            let hits = match (&mut gpu, &mat) {
                (Some(g), _) => g.search_block(b, inverse, p.snr_min, fenetre, TUILE, segment)?,
                (None, Some(mat)) => search_block(mat, b, p.snr_min, fenetre, TUILE, segment),
                _ => unreachable!(),
            };
            #[cfg(not(feature = "gpu"))]
            let hits = search_block(&mat, b, p.snr_min, fenetre, TUILE, segment);
            for mut hit in hits {
                hit.drift += b * (nt - 1);
                let (canal, sens) = if inverse { (m.n - 1 - hit.channel, -1.0) } else { (hit.channel, 1.0) };
                let c_orig = canal * p.fscrunch;
                let f = |c: usize| h.fch1 + h.foff * c as f64;
                cands.push(Candidat {
                    drift_hz_s: sens * signe_freq * hit.drift as f64 * r.df_hz / span,
                    snr: hit.snr,
                    freq_mhz: f(c_orig),
                    index: c_orig,
                    freq_start_mhz: f(c_orig),
                    freq_end_mhz: f(c_orig + p.fscrunch - 1),
                });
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
