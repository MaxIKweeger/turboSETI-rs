//! Fichier filterbank : SIGPROC `.fil` (mémoire mappée) ou HDF5 `.h5` (fonctionnalité `hdf5`).
//!
//! `.fil` : pour chaque échantillon de temps, `nifs` spectres de `nchans` valeurs f32 little-endian.
//! Attention : `data_offset` n'est pas forcément multiple de 4 (382 pour Voyager), donc
//! on ne peut pas réinterpréter les octets en `&[f32]` : on décode valeur par valeur.
//!
//! `.h5` (format Breakthrough Listen / blimpy) : jeu de données `data` de forme
//! (temps, polarisations, canaux) en f32, et attributs `fch1`, `foff`, `tsamp`, `tstart`,
//! `nchans`, `nifs`, `nbits`, `source_name` sur ce jeu de données.

use crate::header::Header;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

enum Source {
    Fil(Mmap),
    #[cfg(feature = "hdf5")]
    H5 { ds: rust_hdf5::H5Dataset, _fichier: rust_hdf5::H5File, ntimes: usize },
}

pub struct Filterbank {
    pub header: Header,
    source: Source,
}

impl Filterbank {
    /// Ouvre un fichier selon son extension : `.h5`/`.hdf5` (HDF5), sinon `.fil` (SIGPROC).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext == "h5" || ext == "hdf5" {
            return Self::open_h5(path);
        }
        Self::open_fil(path)
    }

    fn open_fil(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let f = File::open(path)?;
        // SAFETY : fichier en lecture seule ; on suppose qu'il n'est pas modifié pendant l'analyse.
        let mmap = unsafe { Mmap::map(&f)? };
        let header = Header::parse(&mmap)?;
        if header.nbits != 32 {
            return Err(format!("nbits = {} non géré (seul 32 est géré pour l'instant)", header.nbits).into());
        }
        let fb = Self { header, source: Source::Fil(mmap) };
        let (octets, par_echantillon) = match &fb.source {
            Source::Fil(m) => (m.len() - fb.header.data_offset, fb.bytes_per_sample()),
            #[cfg(feature = "hdf5")]
            _ => unreachable!(),
        };
        if octets % par_echantillon != 0 {
            return Err("taille des données incohérente avec l'en-tête".into());
        }
        Ok(fb)
    }

    #[cfg(feature = "hdf5")]
    fn open_h5(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let fichier = rust_hdf5::H5File::open(path).map_err(|e| format!("ouverture HDF5 : {e:?}"))?;
        let ds = fichier.dataset("data").map_err(|e| format!("jeu de données « data » absent : {e:?}"))?;
        let forme = ds.shape();
        if forme.len() != 3 {
            return Err(format!("forme HDF5 inattendue {forme:?} (attendu : temps x polarisations x canaux)").into());
        }
        let num = |nom: &str| -> Result<f64, String> {
            let a = ds.attr(nom).map_err(|e| format!("attribut « {nom} » absent : {e:?}"))?;
            // les flottants se lisent en f64, les entiers (nbits, nchans...) en i64 (la lecture
            // d'un entier en f64 est refusée par la bibliothèque)
            let v: Vec<f64> = a
                .read_numeric_as::<f64>()
                .or_else(|_| a.read_numeric_as::<i64>().map(|v| v.into_iter().map(|x| x as f64).collect()))
                .map_err(|e| format!("attribut « {nom} » illisible : {e:?}"))?;
            v.first().copied().ok_or_else(|| format!("attribut « {nom} » vide"))
        };
        let nbits = num("nbits")? as u32;
        if nbits != 32 {
            return Err(format!("nbits = {nbits} non géré (seul 32 est géré pour l'instant)").into());
        }
        let header = Header {
            source_name: ds.attr("source_name").ok().and_then(|a| a.read_string().ok()),
            nbits,
            nchans: forme[2] as u32,
            nifs: forme[1] as u32,
            fch1: num("fch1")?,
            foff: num("foff")?,
            tstart: num("tstart")?,
            tsamp: num("tsamp")?,
            nsamples: None,
            data_offset: 0,
        };
        if let Ok(nc) = num("nchans") {
            if nc as usize != forme[2] {
                return Err(format!("attribut nchans ({nc}) différent de la forme du jeu de données ({})", forme[2]).into());
            }
        }
        Ok(Self { header, source: Source::H5 { ds, _fichier: fichier, ntimes: forme[0] } })
    }

    #[cfg(not(feature = "hdf5"))]
    fn open_h5(_path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        Err("lecture HDF5 non compilée : recompiler avec --features hdf5".into())
    }

    fn bytes_per_sample(&self) -> usize {
        4 * self.header.nchans as usize * self.header.nifs as usize
    }
    pub fn nchans(&self) -> usize {
        self.header.nchans as usize
    }
    pub fn ntimes(&self) -> usize {
        match &self.source {
            Source::Fil(m) => (m.len() - self.header.data_offset) / self.bytes_per_sample(),
            #[cfg(feature = "hdf5")]
            Source::H5 { ntimes, .. } => *ntimes,
        }
    }

    /// `true` si plusieurs lectures peuvent se faire en parallèle depuis des fils différents.
    /// Les fichiers HDF5 sont lus l'un après l'autre : la bibliothèque parallélise elle-même la
    /// décompression, et des lectures imbriquées dans une région parallèle risquent de s'interbloquer.
    pub fn lectures_paralleles(&self) -> bool {
        match &self.source {
            Source::Fil(_) => true,
            #[cfg(feature = "hdf5")]
            Source::H5 { .. } => false,
        }
    }

    /// Copie le spectre (1re polarisation) du pas de temps `t` dans `out`.
    pub fn read_row(&self, t: usize, out: &mut [f32]) {
        self.read_range(t, 0, out);
    }

    /// Copie dans `out` les canaux `start .. start + out.len()` (1re polarisation) du pas de temps `t`.
    pub fn read_range(&self, t: usize, start: usize, out: &mut [f32]) {
        let n = self.nchans();
        assert!(start + out.len() <= n);
        match &self.source {
            Source::Fil(m) => {
                let debut = self.header.data_offset + t * self.bytes_per_sample() + 4 * start;
                let bytes = &m[debut..debut + 4 * out.len()];
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            #[cfg(feature = "hdf5")]
            Source::H5 { ds, .. } => {
                ds.read_slice_into::<f32>(out, &[t, 0, start], &[1, 1, out.len()]).expect("lecture HDF5 impossible");
            }
        }
    }

    /// Fréquence (MHz) du canal `i`.
    pub fn freq_mhz(&self, i: usize) -> f64 {
        self.header.fch1 + self.header.foff * i as f64
    }
}
