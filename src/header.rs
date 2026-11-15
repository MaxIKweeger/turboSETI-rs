//! Lecture de l'en-tête SIGPROC d'un fichier filterbank (.fil).
//!
//! Format (d'après blimpy/io/sigproc.py) : `HEADER_START`, puis une suite de
//! (mot-clé, valeur), puis `HEADER_END`. Chaque mot-clé est précédé de sa
//! longueur (u32 little-endian). Les types des valeurs sont fixés par le mot-clé.

use std::fmt;

#[derive(Debug)]
pub enum HeaderError {
    Truncated,
    MissingStart,
    BadKeyword(String),
    UnknownKeyword(String),
    MissingField(&'static str),
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "en-tête tronqué"),
            Self::MissingStart => write!(f, "HEADER_START absent : pas un fichier filterbank ?"),
            Self::BadKeyword(k) => write!(f, "mot-clé illisible : {k:?}"),
            Self::UnknownKeyword(k) => write!(f, "mot-clé inconnu : {k}"),
            Self::MissingField(k) => write!(f, "champ obligatoire absent : {k}"),
        }
    }
}
impl std::error::Error for HeaderError {}

/// Champs de l'en-tête utiles à la recherche. Les autres sont lus puis ignorés.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Header {
    pub source_name: Option<String>,
    pub nbits: u32,
    pub nchans: u32,
    pub nifs: u32,
    pub fch1: f64,  // fréquence du 1er canal (MHz)
    pub foff: f64,  // largeur de canal (MHz, négative si décroissante)
    pub tstart: f64, // MJD
    pub tsamp: f64, // secondes
    pub nsamples: Option<u32>,
    /// Octet où commencent les données (juste après HEADER_END).
    pub data_offset: usize,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], HeaderError> {
        let end = self.pos.checked_add(n).ok_or(HeaderError::Truncated)?;
        let s = self.buf.get(self.pos..end).ok_or(HeaderError::Truncated)?;
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, HeaderError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, HeaderError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, HeaderError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self, len: usize) -> Result<String, HeaderError> {
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }
    fn keyword(&mut self) -> Result<String, HeaderError> {
        let n = self.u32()? as usize;
        // blimpy considère > 255 comme corrompu ; on refuse aussi.
        if n == 0 || n > 255 {
            return Err(HeaderError::BadKeyword(format!("longueur {n}")));
        }
        self.string(n)
    }
}

impl Header {
    pub fn parse(buf: &[u8]) -> Result<Header, HeaderError> {
        let mut r = Reader { buf, pos: 0 };
        if r.keyword().map_err(|_| HeaderError::MissingStart)? != "HEADER_START" {
            return Err(HeaderError::MissingStart);
        }
        let mut h = Header::default();
        let (mut got_nbits, mut got_nchans, mut got_fch1, mut got_foff, mut got_tsamp) =
            (false, false, false, false, false);
        loop {
            let kw = r.keyword()?;
            match kw.as_str() {
                "HEADER_END" => break,
                // entiers 32 bits
                "telescope_id" | "machine_id" | "data_type" | "barycentric" | "pulsarcentric"
                | "nbeams" | "ibeam" => {
                    r.i32()?;
                }
                "nbits" => { h.nbits = r.u32()?; got_nbits = true; }
                "nchans" => { h.nchans = r.u32()?; got_nchans = true; }
                "nifs" => h.nifs = r.u32()?,
                "nsamples" => h.nsamples = Some(r.u32()?),
                // doubles
                "az_start" | "za_start" | "refdm" | "period" | "src_raj" | "src_dej" => {
                    r.f64()?;
                }
                "tstart" => h.tstart = r.f64()?,
                "tsamp" => { h.tsamp = r.f64()?; got_tsamp = true; }
                "fch1" => { h.fch1 = r.f64()?; got_fch1 = true; }
                "foff" => { h.foff = r.f64()?; got_foff = true; }
                // chaînes : longueur u32 puis octets
                "rawdatafile" | "source_name" => {
                    let n = r.u32()? as usize;
                    let s = r.string(n)?;
                    if kw == "source_name" {
                        h.source_name = Some(s);
                    }
                }
                other => return Err(HeaderError::UnknownKeyword(other.to_string())),
            }
        }
        if !got_nbits { return Err(HeaderError::MissingField("nbits")); }
        if !got_nchans { return Err(HeaderError::MissingField("nchans")); }
        if !got_fch1 { return Err(HeaderError::MissingField("fch1")); }
        if !got_foff { return Err(HeaderError::MissingField("foff")); }
        if !got_tsamp { return Err(HeaderError::MissingField("tsamp")); }
        if h.nifs == 0 { h.nifs = 1; }
        h.data_offset = r.pos;
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kw(out: &mut Vec<u8>, k: &str) {
        out.extend((k.len() as u32).to_le_bytes());
        out.extend(k.as_bytes());
    }
    fn synth() -> Vec<u8> {
        let mut b = Vec::new();
        kw(&mut b, "HEADER_START");
        kw(&mut b, "source_name");
        b.extend(7u32.to_le_bytes());
        b.extend(b"Voyager");
        kw(&mut b, "nbits"); b.extend(32u32.to_le_bytes());
        kw(&mut b, "nchans"); b.extend(1024u32.to_le_bytes());
        kw(&mut b, "nifs"); b.extend(1u32.to_le_bytes());
        kw(&mut b, "fch1"); b.extend(8420.5f64.to_le_bytes());
        kw(&mut b, "foff"); b.extend((-2.79e-6f64).to_le_bytes());
        kw(&mut b, "tsamp"); b.extend(18.25f64.to_le_bytes());
        kw(&mut b, "tstart"); b.extend(57000.5f64.to_le_bytes());
        kw(&mut b, "HEADER_END");
        b.extend([1, 2, 3, 4]); // début des données
        b
    }

    #[test]
    fn parse_synthetique() {
        let b = synth();
        let h = Header::parse(&b).unwrap();
        assert_eq!(h.source_name.as_deref(), Some("Voyager"));
        assert_eq!((h.nbits, h.nchans, h.nifs), (32, 1024, 1));
        assert_eq!(h.fch1, 8420.5);
        assert_eq!(h.tsamp, 18.25);
        assert_eq!(&b[h.data_offset..], &[1, 2, 3, 4]);
    }

    #[test]
    fn refuse_non_filterbank() {
        assert!(matches!(Header::parse(b"not a filterbank file"), Err(HeaderError::MissingStart)));
    }

    #[test]
    fn tronque() {
        let b = synth();
        assert!(Header::parse(&b[..40]).is_err());
    }

    #[test]
    fn champ_manquant() {
        let mut b = Vec::new();
        kw(&mut b, "HEADER_START");
        kw(&mut b, "HEADER_END");
        assert!(matches!(Header::parse(&b), Err(HeaderError::MissingField(_))));
    }
}
