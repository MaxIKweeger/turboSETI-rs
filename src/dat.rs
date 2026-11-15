//! Écriture d'un fichier de candidats au format texte de turboSETI (.dat).
//!
//! Format lu dans turbo_seti/find_doppler/file_writers.py (report_header / report_tophit).
//! Écarts connus avec turboSETI :
//!  - RA/DEC/SEFD ne sont pas lus : écrits « N/A » / 0 ;
//!  - Corrected_Frequency = Uncorrected_Frequency : dans turboSETI, la correction est commentée
//!    dans chan_freq (helper_functions.py), les deux colonnes sont donc identiques aussi chez eux ;
//!  - Coarse_Channel_Number = 0 ;
//!  - le SNR est calculé en sigma robustes (médiane/MAD) par ligne de dérive, pas comme turboSETI ;
//!    les valeurs de SNR ne sont donc pas directement comparables.

use std::fmt::Write;

#[derive(Debug, Clone)]
pub struct Candidat {
    pub drift_hz_s: f64,
    pub snr: f64,
    pub freq_mhz: f64,
    pub index: usize,
    pub freq_start_mhz: f64,
    pub freq_end_mhz: f64,
}

pub struct EnTete<'a> {
    pub fichier: &'a str,
    pub source: &'a str,
    pub mjd: f64,
    pub deltat_s: f64,
    pub deltaf_hz: f64,
    pub max_drift_rate: f64,
    pub obs_length_s: f64,
}

pub fn formate(h: &EnTete, hits: &[Candidat]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# -------------------------- o --------------------------");
    let _ = writeln!(s, "# File ID: {} ", h.fichier);
    let _ = writeln!(s, "# -------------------------- o --------------------------");
    let _ = writeln!(s, "# Source:{}", h.source);
    let _ = writeln!(s, "# MJD: {:18.12}\tRA: N/A\tDEC: N/A", h.mjd);
    let _ = writeln!(
        s,
        "# DELTAT: {:10.6}\tDELTAF(Hz): {:10.6}\tmax_drift_rate: {:10.6}\tobs_length: {:10.6}",
        h.deltat_s, h.deltaf_hz, h.max_drift_rate, h.obs_length_s
    );
    let _ = writeln!(s, "# --------------------------");
    let _ = writeln!(
        s,
        "# Top_Hit_# \tDrift_Rate \tSNR \tUncorrected_Frequency \tCorrected_Frequency \tIndex \tfreq_start \tfreq_end \tSEFD \tSEFD_freq \tCoarse_Channel_Number \tFull_number_of_hits \t"
    );
    let _ = writeln!(s, "# --------------------------");
    for (i, c) in hits.iter().enumerate() {
        let _ = writeln!(
            s,
            "{:06}\t{:10.6}\t{:10.6}\t{:14.6}\t{:14.6}\t{}\t{:14.6}\t{:14.6}\t0.0\t{:14.6}\t0\t{}\t",
            i + 1,
            c.drift_hz_s,
            c.snr,
            c.freq_mhz,
            c.freq_mhz,
            c.index,
            c.freq_start_mhz,
            c.freq_end_mhz,
            0.0,
            hits.len()
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn une_ligne_par_candidat_avec_12_colonnes() {
        let h = EnTete { fichier: "x.h5", source: "V", mjd: 57650.5, deltat_s: 18.25, deltaf_hz: 2.79, max_drift_rate: 4.0, obs_length_s: 292.0 };
        let c = Candidat { drift_hz_s: -0.38, snr: 100.0, freq_mhz: 8419.297, index: 5, freq_start_mhz: 8419.2969, freq_end_mhz: 8419.2971 };
        let out = formate(&h, &[c]);
        let ligne = out.lines().last().unwrap();
        assert_eq!(ligne.trim_end_matches('\t').split('\t').count(), 12);
        assert!(ligne.starts_with("000001\t"));
    }
}
