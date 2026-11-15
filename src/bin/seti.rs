use seti::dat::{formate, EnTete};
use seti::filterbank::Filterbank;
use seti::search::{resume, search, Params};
use std::time::Instant;

const USAGE: &str = "usage : seti <fichier.fil> [fscrunch=1] [snr=25] [max_drift_hz_s=1.0] [sortie.dat] [--gpu]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a: Vec<String> = std::env::args().collect();
    let gpu = a.iter().any(|x| x == "--gpu");
    a.retain(|x| x != "--gpu");
    let path = a.get(1).ok_or(USAGE)?;
    let d = Params::default();
    let p = Params {
        fscrunch: a.get(2).map(|s| s.parse()).transpose()?.unwrap_or(d.fscrunch),
        snr_min: a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(d.snr_min),
        max_drift_hz_s: a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(d.max_drift_hz_s),
        gpu,
        gpu_morceau: None,
        chunk_segments: std::env::var("SETI_CANAUX_GROSSIERS").ok().and_then(|v| v.parse().ok()),
    };
    let sortie = a.get(5).cloned().unwrap_or_else(|| format!("{}.dat", path.trim_end_matches(".fil")));

    let fb = Filterbank::open(path)?;
    let r = resume(&fb, &p);
    println!(
        "{} canaux x {} pas de temps, fscrunch {} -> {:.3} Hz/canal",
        fb.nchans(), fb.ntimes(), p.fscrunch, r.df_hz
    );
    println!(
        "dérive max {} Hz/s -> {} bloc(s) par sens, pas de {:.4} Hz/s",
        p.max_drift_hz_s, r.blocs_par_sens, r.pas_derive_hz_s
    );

    let t0 = Instant::now();
    let cands = search(&fb, &p)?;
    println!("analyse complète en {:?} : {} candidat(s) >= {} sigma", t0.elapsed(), cands.len(), p.snr_min);

    let h = &fb.header;
    let txt = formate(
        &EnTete {
            fichier: std::path::Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or(path),
            source: h.source_name.as_deref().unwrap_or("?"),
            mjd: h.tstart,
            deltat_s: h.tsamp,
            deltaf_hz: h.foff.abs() * 1e6,
            max_drift_rate: p.max_drift_hz_s,
            obs_length_s: r.duree_obs_s,
        },
        &cands,
    );
    std::fs::write(&sortie, &txt)?;
    println!("écrit : {sortie}");
    for c in cands.iter().take(5) {
        println!("  {:8.1} sigma  {:+.4} Hz/s  {:.6} MHz  (canal {})", c.snr, c.drift_hz_s, c.freq_mhz, c.index);
    }
    Ok(())
}
