// Le nom de l'exécutable (turboSETI-rs) n'est pas en snake_case, volontairement.
#![allow(non_snake_case)]

use turboseti_rs::dat::{formate, EnTete};
use turboseti_rs::filterbank::Filterbank;
use turboseti_rs::search::{resume, search, Mode, Params};
use std::time::Instant;

const USAGE: &str = "usage : turboSETI-rs <fichier.fil> [fscrunch=1] [snr=25] [max_drift_hz_s=1.0] [sortie.dat] [--gpu] [--compat-turboseti] [--pol=N] [--tronquer]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a: Vec<String> = std::env::args().collect();
    let gpu = a.iter().any(|x| x == "--gpu");
    let mode = if a.iter().any(|x| x == "--compat-turboseti") { Mode::TurboSeti } else { Mode::Robuste };
    let tronquer = a.iter().any(|x| x == "--tronquer");
    let pol: usize = a.iter().find_map(|x| x.strip_prefix("--pol=")).map(|v| v.parse()).transpose()?.unwrap_or(0);
    a.retain(|x| x != "--gpu" && x != "--compat-turboseti" && x != "--tronquer" && !x.starts_with("--pol="));
    let path = a.get(1).ok_or(USAGE)?;
    let d = Params::default();
    let p = Params {
        fscrunch: a.get(2).map(|s| s.parse()).transpose()?.unwrap_or(d.fscrunch),
        snr_min: a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(d.snr_min),
        max_drift_hz_s: a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(d.max_drift_hz_s),
        gpu,
        gpu_morceau: None,
        mode,
        chunk_segments: std::env::var("SETI_CANAUX_GROSSIERS").ok().and_then(|v| v.parse().ok()),
    };
    let sortie = a.get(5).cloned().unwrap_or_else(|| format!("{}.dat", path.trim_end_matches(".fil")));

    let mut fb = Filterbank::open_pol(path, pol)?;
    if tronquer && !fb.ntimes().is_power_of_two() {
        let avant = fb.ntimes();
        let garde = fb.tronque_puissance_de_2();
        eprintln!("ATTENTION : {avant} pas de temps, seuls les {garde} premiers sont analysés (l'arbre exige une puissance de 2).");
    }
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
