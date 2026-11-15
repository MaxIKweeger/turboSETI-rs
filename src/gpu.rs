//! Moteur GPU (CUDA, via cudarc + NVRTC) : même calcul que `dedoppler::search_block`, mêmes résultats.
//!
//! Deux chemins :
//!
//! * **fusionné** (`nt` jusqu'à 64, le cas des fichiers filterbank usuels) : un seul noyau charge une
//!   tuile de colonnes (+ halo) en mémoire partagée, y fait le cisaillement et tous les étages de
//!   l'arbre de Taylor, puis soit échantillonne le bruit (phase 1), soit seuille (phase 2). Aucune
//!   matrice intermédiaire n'est écrite : seule la matrice d'entrée occupe la mémoire du GPU.
//! * **étagé** (`nt` plus grand) : cisaillement + un noyau par étage en mémoire globale, avec deux
//!   tampons de la taille de la matrice (3 matrices au total en mémoire GPU).
//!
//! Le bruit est estimé sur le CPU à partir d'un échantillon régulier calculé par le GPU (mêmes
//! tuiles et même sous-échantillonnage que la version CPU, donc mêmes seuils).
//! Les noyaux compilés (PTX) sont mis en cache dans le dossier temporaire pour accélérer le démarrage.
//! Au plus `CAP_HITS` candidats par bloc de dérive (sinon erreur : bruit mal estimé ou RFI massif).

use crate::dedoppler::{bruit_commun_pas, elague, pas_echantillon, Hit, Matrix};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use rayon::prelude::*;
use std::sync::Arc;

const CAP_HITS: usize = 8 << 20;
/// Mémoire partagée statique maximale par bloc (48 Kio) : pas besoin d'attribut de lancement.
const SHARED_MAX: usize = 48 * 1024;

const KERNELS: &str = r#"
typedef unsigned long long u64;

// ---------- chemin étagé (nt grand) ----------
extern "C" __global__ void shear(const float* m, float* out, int nt, u64 n, int b, int rev) {
    u64 f = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (f >= n) return;
    u64 src = f + (u64)b * t;
    float v = 0.f;
    if (src < n) v = rev ? m[(u64)t * n + (n - 1 - src)] : m[(u64)t * n + src];
    out[(u64)t * n + f] = v;
}
extern "C" __global__ void stage(const float* in, float* out, int nt, u64 n, int h) {
    u64 f = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (f >= n) return;
    int size = 2 * h, nb = r / size, j = r % size, a = j >> 1, s = a + (j & 1);
    const float* ra = in + (u64)(2 * nb * h + a) * n;
    const float* rb = in + (u64)((2 * nb + 1) * h + a) * n;
    float v = ra[f];
    if (f + s < n) v += rb[f + s];
    out[(u64)r * n + f] = v;
}
extern "C" __global__ void gather(const float* sums, float* out, int nt, u64 n,
                                  const u64* starts, const u64* pas, const u64* cnt, const u64* offs, const u64* widths) {
    int k = blockIdx.y;
    int j = blockIdx.z;
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt[k]) return;
    u64 c = i * pas[k];
    out[offs[k] + (u64)j * cnt[k] + i] = (c < widths[k]) ? sums[(u64)j * n + starts[k] + c] : 0.f;
}
extern "C" __global__ void best(const float* sums, int nt, u64 n, u64 valid_n, u64 seg_cols,
                                const float* seuils, unsigned* cnt, u64 cap, unsigned* hits) {
    u64 f = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= valid_n) return;
    float m = -3.402823466e38f;
    int jb = 0;
    for (int j = 0; j < nt; j++) {
        float v = sums[(u64)j * n + f];
        if (v > m) { m = v; jb = j; }
    }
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
// Charge m[t][f0 + c + b*t] (c < W = T + nt), applique tous les étages de l'arbre en mémoire
// partagée ; le résultat final (nt lignes x W colonnes) est dans le tampon renvoyé.
__device__ float* arbre_partage(const float* m, int nt, u64 n, int b, int rev, int T, u64 f0, float* sh) {
    int W = T + nt;
    float* A = sh;
    float* B = sh + nt * W;
    for (int idx = threadIdx.x; idx < nt * W; idx += blockDim.x) {
        int t = idx / W, c = idx % W;
        u64 src = f0 + c + (u64)b * t;
        float v = 0.f;
        if (src < n) v = rev ? m[(u64)t * n + (n - 1 - src)] : m[(u64)t * n + src];
        A[idx] = v;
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

// Phase 1 : échantillon pour le bruit. Bloc (x, k) = sous-tuile x de la tuile d'échantillon k.
extern "C" __global__ void fused_sample(const float* m, int nt, u64 n, int b, int rev, int T,
                                        const u64* starts, const u64* pas, const u64* cnt,
                                        const u64* offs, const u64* widths, float* samples) {
    extern __shared__ float sh[];
    int k = blockIdx.y;
    u64 base = (u64)blockIdx.x * T;          // colonne de départ dans la tuile
    if (base >= widths[k]) return;
    float* R = arbre_partage(m, nt, n, b, rev, T, starts[k] + base, sh);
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

// Phase 2 : seuillage (meilleure dérive par colonne, ajout atomique des candidats).
extern "C" __global__ void fused_hits(const float* m, int nt, u64 n, int b, int rev, int T,
                                      u64 valid_n, u64 seg_cols, const float* seuils,
                                      unsigned* cnt, u64 cap, unsigned* hits) {
    extern __shared__ float sh[];
    u64 f0 = (u64)blockIdx.x * T;
    if (f0 >= valid_n) return;
    float* R = arbre_partage(m, nt, n, b, rev, T, f0, sh);
    int W = T + nt;
    for (int cc = threadIdx.x; cc < T; cc += blockDim.x) {
        u64 f = f0 + cc;
        if (f >= valid_n) continue;
        float best = -3.402823466e38f;
        int jb = 0;
        for (int j = 0; j < nt; j++) {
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

pub struct Gpu {
    stream: Arc<CudaStream>,
    shear: CudaFunction,
    stage: CudaFunction,
    gather: CudaFunction,
    best: CudaFunction,
    fused_sample: CudaFunction,
    fused_hits: CudaFunction,
    m: CudaSlice<f32>,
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
    let chemin = std::env::temp_dir().join(format!("seti_noyaux_{:016x}.ptx", h.finish()));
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

impl Gpu {
    pub fn new(mat: &Matrix) -> Result<Gpu, String> {
        let (nt, n) = (mat.nt, mat.n);
        let ctx = CudaContext::new(0).map_err(e)?;
        let stream = ctx.default_stream();
        let t_fusion = largeur_fusion(nt);
        let (libre, _total) = cudarc::driver::result::mem_get_info().map_err(e)?;
        let nmat = if t_fusion > 0 { 1 } else { 3 };
        let besoin = nmat * nt * n * 4 + CAP_HITS * 12;
        if besoin > libre {
            return Err(format!(
                "mémoire GPU insuffisante : {} Mio nécessaires, {} Mio libres (pas de découpage en morceaux)",
                besoin >> 20,
                libre >> 20
            ));
        }
        let module = ctx.load_module(charge_ptx()?).map_err(e)?;
        let f = |nom: &str| module.load_function(nom).map_err(e);
        let (a, b) = if t_fusion > 0 {
            (None, None)
        } else {
            (Some(stream.alloc_zeros::<f32>(nt * n).map_err(e)?), Some(stream.alloc_zeros::<f32>(nt * n).map_err(e)?))
        };
        Ok(Gpu {
            shear: f("shear")?,
            stage: f("stage")?,
            gather: f("gather")?,
            best: f("best")?,
            fused_sample: f("fused_sample")?,
            fused_hits: f("fused_hits")?,
            m: stream.clone_htod(&mat.data).map_err(e)?,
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

    /// Équivalent GPU de `dedoppler::search_block` (`inverse` : dérives de sens opposé).
    pub fn search_block(
        &mut self,
        b: usize,
        inverse: bool,
        snr_min: f64,
        fenetre: usize,
        tuile: usize,
        segment: usize,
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

        // tuiles d'échantillon (mêmes que la version CPU) et leur sous-échantillonnage
        let mut echantillon: Vec<usize> = Vec::new();
        for sg in 0..nseg {
            let (d, z) = (sg * seg_tuiles, ((sg + 1) * seg_tuiles).min(ntuiles));
            let pas = ((z - d) / 32).max(1);
            echantillon.extend((d..z).step_by(pas));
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

        if self.t_fusion > 0 {
            // ---- chemin fusionné, phase 1 : échantillon de bruit ----
            let t_f = self.t_fusion;
            let ti32 = t_f as i32;
            let cfg = LaunchConfig {
                grid_dim: (tuile.div_ceil(t_f) as u32, k as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (8 * nt * (t_f + nt)) as u32,
            };
            let mut l = s.launch_builder(&self.fused_sample);
            l.arg(&self.m).arg(&nti).arg(&ni).arg(&bi).arg(&rev).arg(&ti32);
            l.arg(&d_starts).arg(&d_pas).arg(&d_cnt).arg(&d_offs).arg(&d_widths).arg(&mut d_ech);
            unsafe { l.launch(cfg) }.map_err(e)?;
        } else {
            // ---- chemin étagé : cisaillement + arbre complet en mémoire globale ----
            let (da, db) = (self.a.as_mut().unwrap(), self.b.as_mut().unwrap());
            {
                let mut l = s.launch_builder(&self.shear);
                l.arg(&self.m).arg(&mut *da).arg(&nti).arg(&ni).arg(&bi).arg(&rev);
                unsafe { l.launch(grille(n, nt as u32, 1)) }.map_err(e)?;
            }
            let mut h = 1usize;
            while h < nt {
                let hi = h as i32;
                let mut l = s.launch_builder(&self.stage);
                l.arg(&*da).arg(&mut *db).arg(&nti).arg(&ni).arg(&hi);
                unsafe { l.launch(grille(n, nt as u32, 1)) }.map_err(e)?;
                std::mem::swap(da, db);
                h *= 2;
            }
            let maxcnt = *cnt.iter().max().unwrap() as usize;
            let cfg = LaunchConfig {
                grid_dim: (maxcnt.div_ceil(256) as u32, k as u32, nt as u32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = s.launch_builder(&self.gather);
            l.arg(&*da).arg(&mut d_ech).arg(&nti).arg(&ni);
            l.arg(&d_starts).arg(&d_pas).arg(&d_cnt).arg(&d_offs).arg(&d_widths);
            unsafe { l.launch(cfg) }.map_err(e)?;
        }
        let ech: Vec<f32> = s.clone_dtoh(&d_ech).map_err(e)?;
        if profil {
            eprintln!("  [gpu] phase 1 (arbre + échantillon) : {:?}, {} valeurs rapatriées", t0.elapsed(), ech.len());
        }
        let t1 = std::time::Instant::now();
        let stats: Vec<(f32, f64)> = (0..nseg)
            .into_par_iter()
            .map(|sg| {
                let lignes = (0..k).filter(|&i| echantillon[i] / seg_tuiles == sg).flat_map(|i| {
                    let (o, c) = (offs[i] as usize, cnt[i] as usize);
                    let ech = &ech;
                    (0..nt).map(move |j| &ech[o + j * c..o + (j + 1) * c])
                });
                // lignes déjà sous-échantillonnées par le GPU au même pas que le CPU : pas de second pas
                bruit_commun_pas(lignes, 1)
            })
            .collect();
        let seuils: Vec<f32> = stats.iter().map(|&(med, mad)| (med as f64 + snr_min * mad) as f32).collect();
        let d_seuils = s.clone_htod(&seuils).map_err(e)?;
        if profil {
            eprintln!("  [gpu] bruit (CPU) : {:?}", t1.elapsed());
        }
        let t2 = std::time::Instant::now();

        // ---- phase 2 : seuillage ----
        s.memset_zeros(&mut self.cnt).map_err(e)?;
        let (vn, sc, cap) = (valid_n as u64, (seg_tuiles * tuile) as u64, CAP_HITS as u64);
        if self.t_fusion > 0 {
            let t_f = self.t_fusion;
            let ti32 = t_f as i32;
            let cfg = LaunchConfig {
                grid_dim: (valid_n.div_ceil(t_f) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (8 * nt * (t_f + nt)) as u32,
            };
            let mut l = s.launch_builder(&self.fused_hits);
            l.arg(&self.m).arg(&nti).arg(&ni).arg(&bi).arg(&rev).arg(&ti32);
            l.arg(&vn).arg(&sc).arg(&d_seuils).arg(&mut self.cnt).arg(&cap).arg(&mut self.hits);
            unsafe { l.launch(cfg) }.map_err(e)?;
        } else {
            let da = self.a.as_ref().unwrap();
            let mut l = s.launch_builder(&self.best);
            l.arg(da).arg(&nti).arg(&ni).arg(&vn).arg(&sc).arg(&d_seuils).arg(&mut self.cnt).arg(&cap).arg(&mut self.hits);
            unsafe { l.launch(grille(valid_n, 1, 1)) }.map_err(e)?;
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
            eprintln!("  [gpu] phase 2 (seuillage + rapatriement, {nb} candidats) : {:?}", t2.elapsed());
        }
        // ordre déterministe (les ajouts atomiques arrivent dans le désordre) : par canal, comme la version CPU
        cands.sort_by_key(|h| h.channel);
        Ok(elague(cands, fenetre))
    }
}
