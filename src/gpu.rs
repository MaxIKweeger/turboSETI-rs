//! Moteur GPU (CUDA, via cudarc + NVRTC) : même calcul que `dedoppler::search_block`, mêmes résultats.
//!
//! La matrice complète (nt x n f32) est placée sur le GPU une fois ; pour chaque bloc de dérives :
//! cisaillement (+ inversion de l'axe si dérives négatives), log2(nt) étages de l'arbre de Taylor
//! en mémoire globale, échantillonnage du bruit (rapatrié sur le CPU, mêmes tuiles que la version
//! CPU), puis seuillage sur le GPU (meilleure dérive par canal, ajout atomique des candidats).
//!
//! Limites : 3 matrices (entrée + 2 tampons) doivent tenir en mémoire GPU, pas de découpage en
//! morceaux ; au plus `CAP_HITS` candidats par bloc (sinon erreur : bruit mal estimé ou RFI massif).

use crate::dedoppler::{bruit_commun, elague, Hit, Matrix};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use std::sync::Arc;

const CAP_HITS: usize = 8 << 20;

const KERNELS: &str = r#"
typedef unsigned long long u64;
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
extern "C" __global__ void gather(const float* sums, float* out, int nt, u64 n, const u64* starts, int tuile) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    int j = blockIdx.z;
    if (c >= tuile) return;
    u64 col = starts[k] + c;
    out[((u64)k * nt + j) * tuile + c] = (col < n) ? sums[(u64)j * n + col] : 0.f;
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
"#;

pub struct Gpu {
    stream: Arc<CudaStream>,
    shear: CudaFunction,
    stage: CudaFunction,
    gather: CudaFunction,
    best: CudaFunction,
    m: CudaSlice<f32>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    cnt: CudaSlice<u32>,
    hits: CudaSlice<u32>,
    nt: usize,
    n: usize,
}

fn e<T: std::fmt::Debug>(x: T) -> String {
    format!("{x:?}")
}

fn grille(n: usize, ny: u32, nz: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(256) as u32, ny, nz), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

impl Gpu {
    pub fn new(mat: &Matrix) -> Result<Gpu, String> {
        let (nt, n) = (mat.nt, mat.n);
        let ctx = CudaContext::new(0).map_err(e)?;
        let stream = ctx.default_stream();
        let (libre, _total) = cudarc::driver::result::mem_get_info().map_err(e)?;
        let besoin = 3 * nt * n * 4 + CAP_HITS * 12;
        if besoin > libre {
            return Err(format!(
                "mémoire GPU insuffisante : {} Mio nécessaires, {} Mio libres (pas de découpage en morceaux)",
                besoin >> 20,
                libre >> 20
            ));
        }
        let opts = CompileOptions { arch: Some("compute_75"), ..Default::default() };
        let ptx = compile_ptx_with_opts(KERNELS, opts).map_err(e)?;
        let module = ctx.load_module(ptx).map_err(e)?;
        let f = |nom: &str| module.load_function(nom).map_err(e);
        Ok(Gpu {
            shear: f("shear")?,
            stage: f("stage")?,
            gather: f("gather")?,
            best: f("best")?,
            m: stream.clone_htod(&mat.data).map_err(e)?,
            a: stream.alloc_zeros::<f32>(nt * n).map_err(e)?,
            b: stream.alloc_zeros::<f32>(nt * n).map_err(e)?,
            cnt: stream.alloc_zeros::<u32>(1).map_err(e)?,
            hits: stream.alloc_zeros::<u32>(3 * CAP_HITS).map_err(e)?,
            stream,
            nt,
            n,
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

        // 1. cisaillement (+ inversion) dans a, puis étages de l'arbre (ping-pong a <-> b)
        let (nti, ni, bi, rev) = (nt as i32, n as u64, b as i32, inverse as i32);
        {
            let mut l = s.launch_builder(&self.shear);
            l.arg(&self.m).arg(&mut self.a).arg(&nti).arg(&ni).arg(&bi).arg(&rev);
            unsafe { l.launch(grille(n, nt as u32, 1)) }.map_err(e)?;
        }
        let mut h = 1usize;
        while h < nt {
            let hi = h as i32;
            let mut l = s.launch_builder(&self.stage);
            l.arg(&self.a).arg(&mut self.b).arg(&nti).arg(&ni).arg(&hi);
            unsafe { l.launch(grille(n, nt as u32, 1)) }.map_err(e)?;
            std::mem::swap(&mut self.a, &mut self.b);
            h *= 2;
        }
        // résultat dans self.a
        if profil { s.synchronize().map_err(e)?; eprintln!("  [gpu] cisaillement + arbre : {:?}", t0.elapsed()); }
        let t1 = std::time::Instant::now();

        // 2. échantillon de bruit : mêmes tuiles que la version CPU
        let mut echantillon: Vec<usize> = Vec::new();
        for sg in 0..nseg {
            let (d, z) = (sg * seg_tuiles, ((sg + 1) * seg_tuiles).min(ntuiles));
            let pas = ((z - d) / 32).max(1);
            echantillon.extend((d..z).step_by(pas));
        }
        let starts: Vec<u64> = echantillon.iter().map(|&ti| (ti * tuile) as u64).collect();
        let d_starts = s.clone_htod(&starts).map_err(e)?;
        let mut d_ech = s.alloc_zeros::<f32>(echantillon.len() * nt * tuile).map_err(e)?;
        {
            let tl = tuile as i32;
            let mut l = s.launch_builder(&self.gather);
            l.arg(&self.a).arg(&mut d_ech).arg(&nti).arg(&ni).arg(&d_starts).arg(&tl);
            let cfg = LaunchConfig {
                grid_dim: (tuile.div_ceil(256) as u32, echantillon.len() as u32, nt as u32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { l.launch(cfg) }.map_err(e)?;
        }
        let ech: Vec<f32> = s.clone_dtoh(&d_ech).map_err(e)?;
        let stats: Vec<(f32, f64)> = (0..nseg)
            .into_par_iter()
            .map(|sg| {
                let lignes = echantillon.iter().enumerate().filter(|&(_, &ti)| ti / seg_tuiles == sg).flat_map(|(k, &ti)| {
                    let largeur = tuile.min(valid_n - ti * tuile);
                    let ech = &ech;
                    (0..nt).map(move |j| &ech[(k * nt + j) * tuile..(k * nt + j) * tuile + largeur])
                });
                bruit_commun(lignes)
            })
            .collect();
        let seuils: Vec<f32> = stats.iter().map(|&(med, mad)| (med as f64 + snr_min * mad) as f32).collect();
        let d_seuils = s.clone_htod(&seuils).map_err(e)?;

        if profil { eprintln!("  [gpu] échantillon + bruit : {:?}", t1.elapsed()); }
        let t2 = std::time::Instant::now();
        // 3. seuillage sur le GPU
        s.memset_zeros(&mut self.cnt).map_err(e)?;
        {
            let (vn, sc, cap) = (valid_n as u64, (seg_tuiles * tuile) as u64, CAP_HITS as u64);
            let mut l = s.launch_builder(&self.best);
            l.arg(&self.a).arg(&nti).arg(&ni).arg(&vn).arg(&sc).arg(&d_seuils).arg(&mut self.cnt).arg(&cap).arg(&mut self.hits);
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
        if profil { eprintln!("  [gpu] seuillage + rapatriement ({nb} candidats) : {:?}", t2.elapsed()); }
        // ordre déterministe (les ajouts atomiques arrivent dans le désordre) : par canal, comme la version CPU
        cands.sort_by_key(|h| h.channel);
        Ok(elague(cands, fenetre))
    }
}
