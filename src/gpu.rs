//! Moteur GPU (CUDA, via cudarc + NVRTC) : même calcul que `dedoppler::search_block`, mêmes résultats.
//!
//! Deux chemins de calcul :
//!
//! * **fusionné** (`nt` jusqu'à 64, le cas des fichiers filterbank usuels) : un seul noyau charge une
//!   tuile de colonnes (+ halo) en mémoire partagée, y fait le cisaillement et tous les étages de
//!   l'arbre de Taylor, puis soit échantillonne le bruit (phase 1), soit seuille (phase 2). Aucune
//!   matrice intermédiaire n'est écrite : seule la matrice d'entrée occupe la mémoire du GPU.
//! * **étagé** (`nt` plus grand) : cisaillement + un noyau par étage en mémoire globale, avec deux
//!   tampons de la taille de la matrice (3 matrices au total en mémoire GPU).
//!
//! Deux modes de mémoire :
//!
//! * **résident** : la matrice entière tient en mémoire GPU, elle y est envoyée une fois ;
//! * **par morceaux** : sinon, la matrice reste sur le CPU et on traite des morceaux de colonnes
//!   (avec le recouvrement nécessaire au cisaillement et à l'arbre). Si les morceaux peuvent être
//!   alignés sur des canaux grossiers, chacun est lu et envoyé une seule fois, sert aux deux sens et
//!   à tous les blocs de dérive, et le suivant est lu d'avance pendant le calcul (voir `search`).
//!   Résultats identiques dans les deux modes.
//!   La variable d'environnement `SETI_GPU_MORCEAU=<colonnes>` force ce mode (tests).
//!
//! Le bruit est estimé sur le CPU à partir d'un échantillon régulier calculé par le GPU (mêmes
//! tuiles et même sous-échantillonnage que la version CPU, donc mêmes seuils).
//! Les noyaux compilés (PTX) sont mis en cache dans le dossier temporaire pour accélérer le démarrage.
//! Au plus `CAP_HITS` candidats par bloc de dérive (sinon erreur : bruit mal estimé ou RFI massif).

use crate::dedoppler::{bruit_commun_pas, pas_echantillon, Dc, Hit, Matrix, TUILE};
use crate::filterbank::Filterbank;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use rayon::prelude::*;
use std::sync::Arc;

const CAP_HITS: usize = 8 << 20;
/// Mémoire partagée statique maximale par bloc (48 Kio) : pas besoin d'attribut de lancement.
const SHARED_MAX: usize = 48 * 1024;

const KERNELS: &str = r#"
typedef unsigned long long u64;

// Lecture d'une valeur de la matrice d'entrée (éventuellement un morceau de colonnes commençant à `lo`,
// de largeur `stride`) : colonne de sortie f, ligne t, bloc de dérive b, axe éventuellement inversé.
__device__ __forceinline__ float lit(const float* m, int t, u64 f, int b, int rev, u64 n,
                                     u64 stride, u64 lo, u64 src_hi) {
    u64 src = f + (u64)b * t;
    if (src >= n || src >= src_hi) return 0.f;
    u64 col = rev ? (n - 1 - src) : src;
    return m[(u64)t * stride + (col - lo)];
}

// ---------- chemin étagé (nt grand) : tableaux locaux de largeur nloc, colonnes c0 .. c0+nloc ----------
extern "C" __global__ void shear(const float* m, float* out, int nt, u64 n, int b, int rev,
                                 u64 stride, u64 lo, u64 src_hi, u64 c0, u64 nloc) {
    u64 fl = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (fl >= nloc) return;
    out[(u64)t * nloc + fl] = lit(m, t, c0 + fl, b, rev, n, stride, lo, src_hi);
}
extern "C" __global__ void stage(const float* in, float* out, int nt, u64 nloc, int h) {
    u64 f = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (f >= nloc) return;
    int size = 2 * h, nb = r / size, j = r % size, a = j >> 1, s = a + (j & 1);
    const float* ra = in + (u64)(2 * nb * h + a) * nloc;
    const float* rb = in + (u64)((2 * nb + 1) * h + a) * nloc;
    float v = ra[f];
    if (f + s < nloc) v += rb[f + s];
    out[(u64)r * nloc + f] = v;
}
extern "C" __global__ void gather(const float* sums, float* out, int nt, u64 nloc, u64 c0, int k0,
                                  const u64* starts, const u64* pas, const u64* cnt, const u64* offs, const u64* widths) {
    int k = k0 + blockIdx.y;
    int j = blockIdx.z;
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt[k]) return;
    u64 c = i * pas[k];
    out[offs[k] + (u64)j * cnt[k] + i] = (c < widths[k]) ? sums[(u64)j * nloc + (starts[k] - c0) + c] : 0.f;
}
extern "C" __global__ void best(const float* sums, int nt, u64 nloc, u64 c0, u64 nvalid, u64 seg_cols,
                                const float* seuils, unsigned* cnt, u64 cap, unsigned* hits, int jmin) {
    u64 fl = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (fl >= nvalid) return;
    float m = -3.402823466e38f;
    int jb = jmin;
    for (int j = jmin; j < nt; j++) {
        float v = sums[(u64)j * nloc + fl];
        if (v > m) { m = v; jb = j; }
    }
    u64 f = c0 + fl;
    if (m >= seuils[f / seg_cols]) {
        unsigned idx = atomicAdd(cnt, 1u);
        if (idx < cap) {
            hits[3 * (u64)idx] = (unsigned)f;
            hits[3 * (u64)idx + 1] = (unsigned)jb;
            hits[3 * (u64)idx + 2] = __float_as_uint(m);
        }
    }
}

// ---------- chemin fusionné : tuile en mémoire partagée ----------
// Charge la tuile (colonnes f0 .. f0 + W, W = T + nt), applique tous les étages de l'arbre en
// mémoire partagée ; le résultat final (nt lignes x W colonnes) est dans le tampon renvoyé.
__device__ float* arbre_partage(const float* m, int nt, u64 n, int b, int rev, int T, u64 f0, float* sh,
                                u64 stride, u64 lo, u64 src_hi) {
    int W = T + nt;
    float* A = sh;
    float* B = sh + nt * W;
    for (int idx = threadIdx.x; idx < nt * W; idx += blockDim.x) {
        int t = idx / W, c = idx % W;
        A[idx] = lit(m, t, f0 + c, b, rev, n, stride, lo, src_hi);
    }
    for (int h = 1; h < nt; h *= 2) {
        __syncthreads();
        int size = 2 * h;
        for (int idx = threadIdx.x; idx < nt * W; idx += blockDim.x) {
            int r = idx / W, c = idx % W;
            int nb = r / size, j = r % size, a = j >> 1, s = a + (j & 1);
            float v = A[(2 * nb * h + a) * W + c];
            if (c + s < W) v += A[((2 * nb + 1) * h + a) * W + c + s];
            B[idx] = v;
        }
        __syncthreads();
        float* tmp = A; A = B; B = tmp;
    }
    __syncthreads();
    return A;
}

// Phase 1 : échantillon pour le bruit. Bloc (x, k0 + y) = sous-tuile x de la tuile d'échantillon k.
extern "C" __global__ void fused_sample(const float* m, int nt, u64 n, int b, int rev, int T,
                                        u64 stride, u64 lo, u64 src_hi, int k0,
                                        const u64* starts, const u64* pas, const u64* cnt,
                                        const u64* offs, const u64* widths, float* samples) {
    extern __shared__ float sh[];
    int k = k0 + blockIdx.y;
    u64 base = (u64)blockIdx.x * T;          // colonne de départ dans la tuile
    if (base >= widths[k]) return;
    float* R = arbre_partage(m, nt, n, b, rev, T, starts[k] + base, sh, stride, lo, src_hi);
    int W = T + nt;
    for (int idx = threadIdx.x; idx < nt * T; idx += blockDim.x) {
        int j = idx / T, cc = idx % T;
        u64 c = base + cc;                   // colonne dans la tuile
        if (c < widths[k] && c % pas[k] == 0) {
            u64 i = c / pas[k];
            samples[offs[k] + (u64)j * cnt[k] + i] = R[j * W + cc];
        }
    }
}

// Phase 2 : seuillage (meilleure dérive par colonne, ajout atomique des candidats), colonnes c0 .. f_end.
extern "C" __global__ void fused_hits(const float* m, int nt, u64 n, int b, int rev, int T,
                                      u64 stride, u64 lo, u64 src_hi, u64 c0, u64 f_end,
                                      u64 seg_cols, const float* seuils,
                                      unsigned* cnt, u64 cap, unsigned* hits, int jmin) {
    extern __shared__ float sh[];
    u64 f0 = c0 + (u64)blockIdx.x * T;
    if (f0 >= f_end) return;
    float* R = arbre_partage(m, nt, n, b, rev, T, f0, sh, stride, lo, src_hi);
    int W = T + nt;
    for (int cc = threadIdx.x; cc < T; cc += blockDim.x) {
        u64 f = f0 + cc;
        if (f >= f_end) continue;
        float best = -3.402823466e38f;
        int jb = jmin;
        for (int j = jmin; j < nt; j++) {
            float v = R[j * W + cc];
            if (v > best) { best = v; jb = j; }
        }
        if (best >= seuils[f / seg_cols]) {
            unsigned idx = atomicAdd(cnt, 1u);
            if (idx < cap) {
                hits[3 * (u64)idx] = (unsigned)f;
                hits[3 * (u64)idx + 1] = (unsigned)jb;
                hits[3 * (u64)idx + 2] = __float_as_uint(best);
            }
        }
    }
}
"#;

pub struct Gpu<'a> {
    stream: Arc<CudaStream>,
    shear: CudaFunction,
    stage: CudaFunction,
    gather: CudaFunction,
    best: CudaFunction,
    fused_sample: CudaFunction,
    fused_hits: CudaFunction,
    fb: &'a Filterbank,
    fscrunch: usize,
    dc: Dc,
    /// Matrice d'entrée (entière en mode résident, morceau courant sinon).
    m: CudaSlice<f32>,
    resident: bool,
    /// Nombre de blocs de dérive par sens (dimensionne le recouvrement d'un morceau).
    blocs: usize,
    /// Colonnes du fichier (regroupées) actuellement sur le GPU en mode par morceaux : lo .. hi.
    fenetre: Option<(usize, usize)>,
    /// Largeur d'un morceau de colonnes de sortie (multiple de TUILE) ; sans objet en mode résident.
    morceau: usize,
    /// Tampons de l'arbre étagé (absents sur le chemin fusionné).
    a: Option<CudaSlice<f32>>,
    b: Option<CudaSlice<f32>>,
    cnt: CudaSlice<u32>,
    hits: CudaSlice<u32>,
    nt: usize,
    n: usize,
    /// Largeur de tuile du noyau fusionné (0 = chemin étagé).
    t_fusion: usize,
}

fn e<T: std::fmt::Debug>(x: T) -> String {
    format!("{x:?}")
}

fn grille(n: usize, ny: u32, nz: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(256) as u32, ny, nz), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// Largeur de tuile du noyau fusionné pour `nt` pas de temps (0 si la mémoire partagée ne suffit pas).
fn largeur_fusion(nt: usize) -> usize {
    // 2 tampons de nt x (T + nt) f32 doivent tenir dans SHARED_MAX
    let t_max = (SHARED_MAX / (8 * nt)).saturating_sub(nt);
    if t_max >= 32 { t_max.min(256) / 32 * 32 } else { 0 }
}

/// Compile les noyaux (ou relit le PTX en cache dans le dossier temporaire).
fn charge_ptx() -> Result<Ptx, String> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    KERNELS.hash(&mut h);
    "compute_75".hash(&mut h);
    let chemin = std::env::temp_dir().join(format!("turboseti_rs_noyaux_{:016x}.ptx", h.finish()));
    if let Ok(src) = std::fs::read_to_string(&chemin) {
        if src.contains(".visible .entry fused_hits") {
            return Ok(Ptx::from_src(src));
        }
    }
    let opts = CompileOptions { arch: Some("compute_75"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNELS, opts).map_err(e)?;
    let _ = std::fs::write(&chemin, ptx.to_src()); // le cache est facultatif
    Ok(ptx)
}

impl<'a> Gpu<'a> {
    /// `blocs` : nombre de blocs de dérive par sens ; `morceau_force` : impose le mode par morceaux
    /// avec cette largeur de colonnes (tests ; sinon la variable `SETI_GPU_MORCEAU`).
    ///
    /// La matrice n'est jamais entièrement en mémoire du CPU : elle est lue par fenêtres de colonnes
    /// directement depuis le fichier et envoyée sur le GPU (mode résident) ou à la demande (par morceaux).
    pub fn new(fb: &'a Filterbank, fscrunch: usize, dc: Dc, blocs: usize, morceau_force: Option<usize>) -> Result<Gpu<'a>, String> {
        let (nt, n) = (fb.ntimes(), fb.nchans() / fscrunch);
        let ctx = CudaContext::new(0).map_err(e)?;
        let stream = ctx.default_stream();
        let t_fusion = largeur_fusion(nt);
        let (libre, _total) = cudarc::driver::result::mem_get_info().map_err(e)?;
        let nmat = if t_fusion > 0 { 1 } else { 3 };
        let ext_max = blocs.saturating_sub(1) * (nt - 1) + nt;
        let reserve = CAP_HITS * 12 + (96 << 20);
        let force: Option<usize> = morceau_force.or_else(|| std::env::var("SETI_GPU_MORCEAU").ok().and_then(|v| v.parse().ok()));
        let resident = force.is_none() && nmat * nt * n * 4 + reserve <= libre;
        let morceau = if resident {
            n
        } else {
            // 80 % de la mémoire libre moins la réserve : le contexte CUDA et d'autres tampons en consomment aussi
            let budget = (libre / 5 * 4).saturating_sub(reserve);
            let cols = budget / (nmat * nt * 4);
            // recouvrement des deux côtés : un même morceau sert aux deux sens (voir `plage_physique`)
            let auto = (cols.saturating_sub(2 * ext_max + nt) / TUILE) * TUILE;
            let voulu = force.map(|c| c.div_ceil(TUILE).max(1) * TUILE).unwrap_or(auto);
            if voulu < TUILE {
                return Err(format!(
                    "mémoire GPU insuffisante même par morceaux : {} Mio libres, {} Mio de réserve",
                    libre >> 20,
                    reserve >> 20
                ));
            }
            voulu
        };
        let module = ctx.load_module(charge_ptx()?).map_err(e)?;
        let f = |nom: &str| module.load_function(nom).map_err(e);
        let cols_loc = if resident { n } else { morceau + nt };
        let (a, b) = if t_fusion > 0 {
            (None, None)
        } else {
            (
                Some(stream.alloc_zeros::<f32>(nt * cols_loc).map_err(e)?),
                Some(stream.alloc_zeros::<f32>(nt * cols_loc).map_err(e)?),
            )
        };
        let m = if resident {
            // envoi par fenêtres de ~64 Mi valeurs (256 Mio) : pas de copie complète côté CPU
            let mut d_m = stream.alloc_zeros::<f32>(nt * n).map_err(e)?;
            let pas = ((64usize << 20) / nt).max(TUILE);
            let mut c0 = 0;
            while c0 < n {
                let len = pas.min(n - c0);
                let t_w = std::time::Instant::now();
                let w = Matrix::load_range(fb, fscrunch, dc, c0, len, false);
                if std::env::var_os("SETI_PROFIL").is_some() {
                    eprintln!("  [gpu] fenêtre {c0}..{} lue en {:?}", c0 + len, t_w.elapsed());
                }
                for t in 0..nt {
                    let mut dst = d_m.slice_mut(t * n + c0..t * n + c0 + len);
                    stream.memcpy_htod(&w.data[t * len..(t + 1) * len], &mut dst).map_err(e)?;
                }
                c0 += len;
            }
            d_m
        } else {
            stream.alloc_zeros::<f32>(1).map_err(e)?
        };
        Ok(Gpu {
            shear: f("shear")?,
            stage: f("stage")?,
            gather: f("gather")?,
            best: f("best")?,
            fused_sample: f("fused_sample")?,
            fused_hits: f("fused_hits")?,
            fb,
            fscrunch,
            dc,
            m,
            resident,
            blocs,
            fenetre: None,
            morceau,
            a,
            b,
            cnt: stream.alloc_zeros::<u32>(1).map_err(e)?,
            hits: stream.alloc_zeros::<u32>(3 * CAP_HITS).map_err(e)?,
            stream,
            nt,
            n,
            t_fusion,
        })
    }

    /// `true` si la matrice entière est sur le GPU.
    pub fn est_resident(&self) -> bool {
        self.resident
    }

    /// Largeur (colonnes) des morceaux en mode par morceaux.
    pub fn morceau(&self) -> usize {
        self.morceau
    }

    /// Colonnes du fichier à envoyer pour traiter DANS LES DEUX SENS le morceau `q0 .. q1` : les dérives d'un
    /// sens débordent après le morceau, celles de l'autre avant.
    pub fn plage_physique(&self, q0: usize, q1: usize) -> (usize, usize) {
        let ext = self.nt + self.blocs.saturating_sub(1) * (self.nt - 1);
        (q0.saturating_sub(ext), (q1 + ext).min(self.n))
    }

    /// Envoie sur le GPU les colonnes `lo .. lo + w.n` du fichier (mode par morceaux).
    pub fn installe(&mut self, lo: usize, w: &Matrix) -> Result<(), String> {
        let t = std::time::Instant::now();
        // Une seule zone, à la taille du plus grand morceau, allouée au premier envoi puis réutilisée : réallouer
        // à chaque morceau (de tailles différentes) peut épuiser la mémoire du GPU.
        self.fenetre = None;
        let ext = self.nt + self.blocs.saturating_sub(1) * (self.nt - 1);
        let capacite = (self.nt * (self.morceau + 2 * ext).min(self.n)).max(w.data.len());
        if self.m.len() < capacite {
            self.m = self.stream.alloc_zeros::<f32>(1).map_err(e)?; // libère l'ancienne zone
            // SAFETY : chaque envoi écrit toutes les valeurs que les noyaux liront
            self.m = unsafe { self.stream.alloc::<f32>(capacite) }.map_err(e)?;
            self.stream.synchronize().map_err(e)?;
        }
        let mut dst = self.m.slice_mut(0..w.data.len());
        self.stream.memcpy_htod(&w.data, &mut dst).map_err(e)?;
        self.stream.synchronize().map_err(e)?;
        self.fenetre = Some((lo, lo + w.n));
        if std::env::var_os("SETI_PROFIL").is_some() {
            eprintln!("  [gpu] morceau, colonnes {lo}..{} : envoi au GPU {:?}", lo + w.n, t.elapsed());
        }
        Ok(())
    }

    /// Prépare l'entrée pour les colonnes de sortie `c0..c1` (bloc `b`, sens `inverse`) :
    /// renvoie (stride, lo, src_hi). En mode par morceaux, lit et envoie le morceau s'il n'est pas déjà là.
    fn charge(&mut self, c0: usize, c1: usize, b: usize, inverse: bool) -> Result<(u64, u64, u64), String> {
        let (nt, n) = (self.nt, self.n);
        if self.resident {
            return Ok((n as u64, 0, n as u64));
        }
        // Le morceau envoyé couvre le plus grand bloc de dérive : il sert à tous les blocs `b`.
        let src_hi_b = (c1 + nt + b * (nt - 1)).min(n); // colonnes sources utiles pour ce bloc : c0 .. src_hi_b
        let src_hi_max = (c1 + nt + self.blocs.saturating_sub(1) * (nt - 1)).min(n);
        let (lo, hi) = if inverse { (n - src_hi_max, n - c0) } else { (c0, src_hi_max) };
        if !self.fenetre.is_some_and(|(a, z)| a <= lo && hi <= z) {
            let t_l = std::time::Instant::now();
            let w = Matrix::load_range(self.fb, self.fscrunch, self.dc, lo, hi - lo, false);
            if std::env::var_os("SETI_PROFIL").is_some() {
                eprintln!("  [gpu] morceau {c0}..{c1} (sens inversé : {inverse}) : lecture {:?}", t_l.elapsed());
            }
            self.installe(lo, &w)?;
        }
        let (a, z) = self.fenetre.expect("morceau installé");
        Ok(((z - a) as u64, a as u64, src_hi_b as u64))
    }

    /// Chemin étagé : calcule l'arbre complet des colonnes de sortie `c0..c0+nloc` dans `self.a`.
    fn arbre_etage(&mut self, c0: usize, nloc: usize, b: usize, inverse: bool, ent: (u64, u64, u64)) -> Result<(), String> {
        let s = self.stream.clone();
        let (nt, n) = (self.nt, self.n);
        let (nti, ni, bi, rev) = (nt as i32, n as u64, b as i32, inverse as i32);
        let (stride, lo, src_hi) = ent;
        let (c0u, nlocu) = (c0 as u64, nloc as u64);
        let (da, db) = (self.a.as_mut().unwrap(), self.b.as_mut().unwrap());
        {
            let mut l = s.launch_builder(&self.shear);
            l.arg(&self.m).arg(&mut *da).arg(&nti).arg(&ni).arg(&bi).arg(&rev);
            l.arg(&stride).arg(&lo).arg(&src_hi).arg(&c0u).arg(&nlocu);
            unsafe { l.launch(grille(nloc, nt as u32, 1)) }.map_err(e)?;
        }
        let mut h = 1usize;
        while h < nt {
            let hi = h as i32;
            let mut l = s.launch_builder(&self.stage);
            l.arg(&*da).arg(&mut *db).arg(&nti).arg(&nlocu).arg(&hi);
            unsafe { l.launch(grille(nloc, nt as u32, 1)) }.map_err(e)?;
            std::mem::swap(da, db);
            h *= 2;
        }
        Ok(())
    }

    /// Équivalent GPU de `dedoppler::search_block` (`inverse` : dérives de sens opposé).
    pub fn search_block(
        &mut self,
        b: usize,
        inverse: bool,
        snr_min: f64,
        fenetre: usize,
        tuile: usize,
        segment: usize,
        bruit_ext: Option<&[(f32, f64)]>,
        exclure_zero: bool,
        plage: Option<(usize, usize)>,
    ) -> Result<Vec<Hit>, String> {
        let (nt, n) = (self.nt, self.n);
        let valid_n = n.saturating_sub(nt);
        let ntuiles = valid_n.div_ceil(tuile);
        if ntuiles == 0 {
            return Ok(Vec::new());
        }
        let seg_tuiles = (segment / tuile).max(1);
        let nseg = ntuiles.div_ceil(seg_tuiles);
        let s = self.stream.clone();
        let profil = std::env::var_os("SETI_PROFIL").is_some();
        let t0 = std::time::Instant::now();
        let (nti, ni, bi, rev) = (nt as i32, n as u64, b as i32, inverse as i32);
        let jmin: i32 = if exclure_zero && b == 0 { 1 } else { 0 };

        // morceaux de colonnes de sortie
        let pas_morceau = if self.resident { valid_n } else { self.morceau };
        let morceaux: Vec<(usize, usize)> = match plage {
            // plage imposée par l'appelant (alignée sur des segments : le bruit de chaque segment se calcule alors
            // entièrement dans la plage, comme sur le CPU)
            Some((r0, r1)) => {
                let sc = seg_tuiles * tuile;
                assert!(r0 % sc == 0 && (r1 % sc == 0 || r1 >= valid_n), "plage non alignée sur les segments");
                vec![(r0, r1.min(valid_n))]
            }
            None => (0..valid_n).step_by(pas_morceau).map(|c0| (c0, (c0 + pas_morceau).min(valid_n))).collect(),
        };

        let stats: Vec<(f32, f64)> = if let Some(e) = bruit_ext {
            assert!(e.len() >= nseg, "bruit imposé : {} segments fournis, {nseg} nécessaires", e.len());
            e[..nseg].to_vec()
        } else {
            // tuiles d'échantillon (mêmes que la version CPU) et leur sous-échantillonnage
            let mut echantillon: Vec<usize> = Vec::new();
            for sg in 0..nseg {
                let (d, z) = (sg * seg_tuiles, ((sg + 1) * seg_tuiles).min(ntuiles));
                let pas = ((z - d) / 32).max(1);
                echantillon.extend((d..z).step_by(pas));
            }
            if let Some((r0, r1)) = plage {
                echantillon.retain(|&ti| ti * tuile >= r0 && ti * tuile < r1);
            }
            let largeur = |ti: usize| tuile.min(valid_n - ti * tuile);
            let mut total_seg = vec![0usize; nseg];
            for &ti in &echantillon {
                total_seg[ti / seg_tuiles] += largeur(ti) * nt;
            }
            let k = echantillon.len();
            let starts: Vec<u64> = echantillon.iter().map(|&ti| (ti * tuile) as u64).collect();
            let widths: Vec<u64> = echantillon.iter().map(|&ti| largeur(ti) as u64).collect();
            let pas: Vec<u64> = echantillon.iter().map(|&ti| pas_echantillon(total_seg[ti / seg_tuiles]) as u64).collect();
            let cnt: Vec<u64> = (0..k).map(|i| widths[i].div_ceil(pas[i])).collect();
            let mut offs = vec![0u64; k];
            let mut tot = 0u64;
            for i in 0..k {
                offs[i] = tot;
                tot += nt as u64 * cnt[i];
            }
            let d_starts = s.clone_htod(&starts).map_err(e)?;
            let d_widths = s.clone_htod(&widths).map_err(e)?;
            let d_pas = s.clone_htod(&pas).map_err(e)?;
            let d_cnt = s.clone_htod(&cnt).map_err(e)?;
            let d_offs = s.clone_htod(&offs).map_err(e)?;
            let mut d_ech = s.alloc_zeros::<f32>(tot as usize).map_err(e)?;

            // ---- phase 1 : échantillon de bruit, morceau par morceau ----
            for &(c0, c1) in &morceaux {
                // tuiles d'échantillon dont le début est dans [c0, c1)
                let ka = starts.partition_point(|&st| (st as usize) < c0);
                let kb = starts.partition_point(|&st| (st as usize) < c1);
                if ka == kb {
                    continue;
                }
                let ent = self.charge(c0, c1, b, inverse)?;
                let (stride, lo, src_hi) = ent;
                if self.t_fusion > 0 {
                    let t_f = self.t_fusion;
                    let (ti32, k0) = (t_f as i32, ka as i32);
                    let cfg = LaunchConfig {
                        grid_dim: (tuile.div_ceil(t_f) as u32, (kb - ka) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: (8 * nt * (t_f + nt)) as u32,
                    };
                    let mut l = s.launch_builder(&self.fused_sample);
                    l.arg(&self.m).arg(&nti).arg(&ni).arg(&bi).arg(&rev).arg(&ti32);
                    l.arg(&stride).arg(&lo).arg(&src_hi).arg(&k0);
                    l.arg(&d_starts).arg(&d_pas).arg(&d_cnt).arg(&d_offs).arg(&d_widths).arg(&mut d_ech);
                    unsafe { l.launch(cfg) }.map_err(e)?;
                } else {
                    let nloc = if self.resident { n } else { c1 - c0 + nt };
                    self.arbre_etage(c0, nloc, b, inverse, ent)?;
                    let maxcnt = *cnt[ka..kb].iter().max().unwrap() as usize;
                    let cfg = LaunchConfig {
                        grid_dim: (maxcnt.div_ceil(256) as u32, (kb - ka) as u32, nt as u32),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let (nlocu, c0u, k0) = (nloc as u64, c0 as u64, ka as i32);
                    let da = self.a.as_ref().unwrap();
                    let mut l = s.launch_builder(&self.gather);
                    l.arg(da).arg(&mut d_ech).arg(&nti).arg(&nlocu).arg(&c0u).arg(&k0);
                    l.arg(&d_starts).arg(&d_pas).arg(&d_cnt).arg(&d_offs).arg(&d_widths);
                    unsafe { l.launch(cfg) }.map_err(e)?;
                }
            }
            let ech: Vec<f32> = s.clone_dtoh(&d_ech).map_err(e)?;
            if profil {
                eprintln!("  [gpu] phase 1 (arbre + échantillon) : {:?}, {} valeurs rapatriées", t0.elapsed(), ech.len());
            }
            let t1 = std::time::Instant::now();
            let st: Vec<(f32, f64)> = (0..nseg)
                .into_par_iter()
                .map(|sg| {
                    if !(0..k).any(|i| echantillon[i] / seg_tuiles == sg) {
                        return (0.0, 1.0); // segment hors de la plage : inutilisé
                    }
                    let lignes = (0..k).filter(|&i| echantillon[i] / seg_tuiles == sg).flat_map(|i| {
                        let (o, c) = (offs[i] as usize, cnt[i] as usize);
                        let ech = &ech;
                        (0..nt).map(move |j| &ech[o + j * c..o + (j + 1) * c])
                    });
                    // lignes déjà sous-échantillonnées par le GPU au même pas que le CPU : pas de second pas
                    bruit_commun_pas(lignes, 1)
                })
                .collect();
            if profil {
                eprintln!("  [gpu] bruit (CPU) : {:?}", t1.elapsed());
            }
            st
        };
        let seuils: Vec<f32> = stats.iter().map(|&(med, mad)| (med as f64 + snr_min * mad) as f32).collect();
        let d_seuils = s.clone_htod(&seuils).map_err(e)?;
        let t2 = std::time::Instant::now();

        // ---- phase 2 : seuillage, morceau par morceau ----
        s.memset_zeros(&mut self.cnt).map_err(e)?;
        let (sc, cap) = ((seg_tuiles * tuile) as u64, CAP_HITS as u64);
        for (idx, &(c0, c1)) in morceaux.iter().enumerate() {
            let ent = self.charge(c0, c1, b, inverse)?;
            let (stride, lo, src_hi) = ent;
            if self.t_fusion > 0 {
                let t_f = self.t_fusion;
                let ti32 = t_f as i32;
                let (c0u, fend) = (c0 as u64, c1 as u64);
                let cfg = LaunchConfig {
                    grid_dim: ((c1 - c0).div_ceil(t_f) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: (8 * nt * (t_f + nt)) as u32,
                };
                let mut l = s.launch_builder(&self.fused_hits);
                l.arg(&self.m).arg(&nti).arg(&ni).arg(&bi).arg(&rev).arg(&ti32);
                l.arg(&stride).arg(&lo).arg(&src_hi).arg(&c0u).arg(&fend);
                l.arg(&sc).arg(&d_seuils).arg(&mut self.cnt).arg(&cap).arg(&mut self.hits).arg(&jmin);
                unsafe { l.launch(cfg) }.map_err(e)?;
            } else {
                let nloc = if self.resident { n } else { c1 - c0 + nt };
                // en mode résident (un seul morceau) l'arbre de la phase 1 est encore dans `a`
                if !(self.resident && idx == 0) {
                    self.arbre_etage(c0, nloc, b, inverse, ent)?;
                }
                let (nlocu, c0u, nvalid) = (nloc as u64, c0 as u64, (c1 - c0) as u64);
                let da = self.a.as_ref().unwrap();
                let mut l = s.launch_builder(&self.best);
                l.arg(da).arg(&nti).arg(&nlocu).arg(&c0u).arg(&nvalid).arg(&sc).arg(&d_seuils);
                l.arg(&mut self.cnt).arg(&cap).arg(&mut self.hits).arg(&jmin);
                unsafe { l.launch(grille(c1 - c0, 1, 1)) }.map_err(e)?;
            }
        }
        let nb: usize = s.clone_dtoh(&self.cnt).map_err(e)?[0] as usize;
        if nb > CAP_HITS {
            return Err(format!("trop de candidats ({nb} > {CAP_HITS}) : seuil trop bas ou RFI massif"));
        }
        let mut cands: Vec<Hit> = Vec::with_capacity(nb);
        if nb > 0 {
            let vue = self.hits.slice(0..3 * nb);
            let brut: Vec<u32> = s.clone_dtoh(&vue).map_err(e)?;
            for c in brut.chunks_exact(3) {
                let (col, j, v) = (c[0] as usize, c[1] as usize, f32::from_bits(c[2]));
                let (med, mad) = stats[col / (seg_tuiles * tuile)];
                cands.push(Hit { drift: j, channel: col, snr: (v as f64 - med as f64) / mad });
            }
        }
        if profil {
            eprintln!(
                "  [gpu] phase 2 (seuillage + rapatriement, {nb} candidats, {} morceau(x)) : {:?}",
                morceaux.len(),
                t2.elapsed()
            );
        }
        // ordre déterministe (les ajouts atomiques arrivent dans le désordre) : par canal, comme la version CPU
        cands.sort_by_key(|h| h.channel);
        let _ = fenetre; // l'élagage est fait globalement par l'appelant
        Ok(cands)
    }
}
