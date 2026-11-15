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
    H5 { ds: rust_hdf5::H5Dataset, _fichier: rust_hdf5::H5File, ntimes: usize, octets: usize },
}

pub struct Filterbank {
    pub header: Header,
    source: Source,
    /// Polarisation (indice `nifs`) analysée.
    pol: usize,
    /// Nombre maximal de pas de temps utilisés (troncature volontaire), s'il est défini.
    nt_max: Option<usize>,
}

impl Filterbank {
    /// Ouvre un fichier selon son extension : `.h5`/`.hdf5` (HDF5), sinon `.fil` (SIGPROC).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_pol(path, 0)
    }

    /// Comme `open`, en choisissant la polarisation analysée (indice dans `0..nifs`).
    pub fn open_pol(path: impl AsRef<Path>, pol: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let mut fb = if ext == "h5" || ext == "hdf5" { Self::open_h5(path)? } else { Self::open_fil(path)? };
        if pol >= fb.header.nifs as usize {
            return Err(format!("polarisation {pol} demandée, le fichier n'en contient que {}", fb.header.nifs).into());
        }
        fb.pol = pol;
        Ok(fb)
    }

    /// Ne garde que les `2^k` premiers pas de temps (plus grande puissance de 2 disponible) : l'arbre de Taylor
    /// exige une puissance de 2. Renvoie le nombre de pas conservés. Les pas suivants sont ignorés.
    pub fn tronque_puissance_de_2(&mut self) -> usize {
        let nt = self.ntimes();
        let garde = if nt.is_power_of_two() { nt } else { nt.next_power_of_two() / 2 };
        self.nt_max = Some(garde);
        garde
    }

    fn open_fil(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let f = File::open(path)?;
        // SAFETY : fichier en lecture seule ; on suppose qu'il n'est pas modifié pendant l'analyse.
        let mmap = unsafe { Mmap::map(&f)? };
        let header = Header::parse(&mmap)?;
        if !matches!(header.nbits, 8 | 16 | 32) {
            return Err(format!("nbits = {} non géré (8, 16 et 32 bits sont gérés)", header.nbits).into());
        }
        let fb = Self { header, source: Source::Fil(mmap), pol: 0, nt_max: None };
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
        let octets = ds.element_size();
        if !matches!(nbits, 8 | 16 | 32) || octets * 8 != nbits as usize {
            return Err(format!("nbits = {nbits} (éléments de {octets} octet(s)) non géré : 8, 16 et 32 bits sont gérés").into());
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
        Ok(Self { header, source: Source::H5 { ds, _fichier: fichier, ntimes: forme[0], octets }, pol: 0, nt_max: None })
    }

    #[cfg(not(feature = "hdf5"))]
    fn open_h5(_path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        Err("lecture HDF5 non compilée : recompiler avec --features hdf5".into())
    }

    fn bytes_per_sample(&self) -> usize {
        (self.header.nbits as usize / 8) * self.header.nchans as usize * self.header.nifs as usize
    }
    pub fn nchans(&self) -> usize {
        self.header.nchans as usize
    }
    pub fn ntimes(&self) -> usize {
        let nt = match &self.source {
            Source::Fil(m) => (m.len() - self.header.data_offset) / self.bytes_per_sample(),
            #[cfg(feature = "hdf5")]
            Source::H5 { ntimes, .. } => *ntimes,
        };
        self.nt_max.map_or(nt, |m| m.min(nt))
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
                let o = self.header.nbits as usize / 8; // octets par valeur : 1, 2 ou 4
                let debut = self.header.data_offset + t * self.bytes_per_sample() + o * (self.pol * n + start);
                let bytes = &m[debut..debut + o * out.len()];
                match o {
                    1 => out.iter_mut().zip(bytes).for_each(|(o, &b)| *o = b as f32),
                    2 => out.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(o, c)| *o = u16::from_le_bytes([c[0], c[1]]) as f32),
                    _ => out.iter_mut().zip(bytes.chunks_exact(4)).for_each(|(o, c)| *o = f32::from_le_bytes(c.try_into().unwrap())),
                }
            }
            #[cfg(feature = "hdf5")]
            Source::H5 { ds, octets, .. } => {
                let (st, ct) = ([t, self.pol, start], [1, 1, out.len()]);
                match *octets {
                    4 => ds.read_slice_into::<f32>(out, &st, &ct).expect("lecture HDF5 impossible"),
                    2 => {
                        let mut v = vec![0u16; out.len()];
                        ds.read_slice_into::<u16>(&mut v, &st, &ct).expect("lecture HDF5 impossible");
                        out.iter_mut().zip(v).for_each(|(o, x)| *o = x as f32);
                    }
                    _ => {
                        let mut v = vec![0u8; out.len()];
                        ds.read_slice_into::<u8>(&mut v, &st, &ct).expect("lecture HDF5 impossible");
                        out.iter_mut().zip(v).for_each(|(o, x)| *o = x as f32);
                    }
                }
            }
        }
    }

    /// Copie dans `out` (`nrows` lignes de `len` valeurs) les canaux `start .. start + len` des pas de temps
    /// `t0 .. t0 + nrows`. Pour un fichier HDF5, un seul appel à la bibliothèque.
    pub fn read_rows(&self, t0: usize, nrows: usize, start: usize, out: &mut [f32]) {
        let len = out.len() / nrows;
        assert_eq!(out.len(), nrows * len);
        match &self.source {
            #[cfg(feature = "hdf5")]
            Source::H5 { ds, octets, .. } => {
                let (st, ct) = ([t0, self.pol, start], [nrows, 1, len]);
                match *octets {
                    4 => ds.read_slice_into::<f32>(out, &st, &ct).expect("lecture HDF5 impossible"),
                    2 => {
                        let mut v = vec![0u16; out.len()];
                        ds.read_slice_into::<u16>(&mut v, &st, &ct).expect("lecture HDF5 impossible");
                        out.iter_mut().zip(v).for_each(|(o, x)| *o = x as f32);
                    }
                    _ => {
                        let mut v = vec![0u8; out.len()];
                        ds.read_slice_into::<u8>(&mut v, &st, &ct).expect("lecture HDF5 impossible");
                        out.iter_mut().zip(v).for_each(|(o, x)| *o = x as f32);
                    }
                }
            }
            _ => {
                for r in 0..nrows {
                    self.read_range(t0 + r, start, &mut out[r * len..(r + 1) * len]);
                }
            }
        }
    }

    /// Fréquence (MHz) du canal `i`.
    pub fn freq_mhz(&self, i: usize) -> f64 {
        self.header.fch1 + self.header.foff * i as f64
    }
}
