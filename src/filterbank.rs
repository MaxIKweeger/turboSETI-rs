//! Fichier filterbank ouvert en mémoire mappée.
//!
//! Disposition supposée (à confirmer sur données réelles, cf. test Voyager) :
//! pour chaque échantillon de temps, `nifs` spectres de `nchans` valeurs f32 little-endian.
//! Attention : `data_offset` n'est pas forcément multiple de 4 (382 pour Voyager), donc
//! on ne peut pas réinterpréter les octets en `&[f32]` : on décode valeur par valeur.

use crate::header::Header;
use memmap2::Mmap;
use rayon::prelude::*;
use std::fs::File;
use std::path::Path;

pub struct Filterbank {
    pub header: Header,
    mmap: Mmap,
}

impl Filterbank {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let f = File::open(path)?;
        // SAFETY : fichier en lecture seule ; on suppose qu'il n'est pas modifié pendant l'analyse.
        let mmap = unsafe { Mmap::map(&f)? };
        let header = Header::parse(&mmap)?;
        if header.nbits != 32 {
            return Err(format!("nbits = {} non géré (seul 32 est géré pour l'instant)", header.nbits).into());
        }
        let fb = Self { header, mmap };
        if fb.data().len() % fb.bytes_per_sample() != 0 {
            return Err("taille des données incohérente avec l'en-tête".into());
        }
        Ok(fb)
    }

    fn data(&self) -> &[u8] {
        &self.mmap[self.header.data_offset..]
    }
    fn bytes_per_sample(&self) -> usize {
        4 * self.header.nchans as usize * self.header.nifs as usize
    }
    pub fn nchans(&self) -> usize {
        self.header.nchans as usize
    }
    pub fn ntimes(&self) -> usize {
        self.data().len() / self.bytes_per_sample()
    }

    /// Copie le spectre (1re polarisation) du pas de temps `t` dans `out`.
    pub fn read_row(&self, t: usize, out: &mut [f32]) {
        let n = self.nchans();
        assert_eq!(out.len(), n);
        let start = t * self.bytes_per_sample();
        let bytes = &self.data()[start..start + 4 * n];
        for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *o = f32::from_le_bytes(c.try_into().unwrap());
        }
    }

    /// Spectre moyenné sur le temps, parallélisé par blocs de canaux.
    pub fn mean_spectrum(&self) -> Vec<f32> {
        let n = self.nchans();
        let nt = self.ntimes();
        let stride = self.bytes_per_sample();
        let data = self.data();
        let mut out = vec![0f32; n];
        out.par_chunks_mut(16384).enumerate().for_each(|(ci, chunk)| {
            let c0 = ci * 16384;
            for t in 0..nt {
                let base = t * stride + 4 * c0;
                let bytes = &data[base..base + 4 * chunk.len()];
                for (o, c) in chunk.iter_mut().zip(bytes.chunks_exact(4)) {
                    *o += f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            for o in chunk.iter_mut() {
                *o /= nt as f32;
            }
        });
        out
    }

    /// Fréquence (MHz) du canal `i`.
    pub fn freq_mhz(&self, i: usize) -> f64 {
        self.header.fch1 + self.header.foff * i as f64
    }
}
