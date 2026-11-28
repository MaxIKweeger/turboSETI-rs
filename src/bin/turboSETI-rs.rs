// Le nom de l'exécutable (turboSETI-rs) n'est pas en snake_case, volontairement.
#![allow(non_snake_case)]

use turboseti_rs::dat::{formate, EnTete};
use turboseti_rs::filterbank::Filterbank;
use turboseti_rs::search::{resume, search, Mode, Params};
use std::time::Instant;
use turboseti_rs::cadence::{analyse, csv, lire_dat, Options};

const USAGE: &str = "usage : turboSETI-rs <fichier.fil> [fscrunch=1] [snr=25] [max_drift_hz_s=1.0] [sortie.dat] [--gpu] [--compat-turboseti] [--pol=N] [--tronquer]";

const USAGE_CADENCE: &str = "usage : turboSETI-rs cadence <on1.dat> <off1.dat> [on2.dat off2.dat ...] [--filtre=1|2|3] [--premier=ON|OFF] [--snr=S] [--derive-min=D] [--derive-max=D] [--derive-nulle] [--csv=sortie.csv] [--compat-turboseti]";

/// Sous-commande `cadence` : analyse ON/OFF de fichiers .dat donnés dans l'ordre d'observation.
fn cadence(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut o = Options::default();
    let (mut fichiers, mut sortie) = (Vec::new(), None);
    for a in args {
        let (nom, valeur) = a.split_once('=').unwrap_or((a.as_str(), ""));
        let nombre = || valeur.parse::<f64>().map_err(|_| format!("valeur invalide : {a}"));
        match nom {
            "--filtre" => o.niveau = valeur.parse().map_err(|_| format!("valeur invalide : {a}"))?,
            "--premier" => {
                o.on_en_premier = match valeur.to_ascii_uppercase().as_str() {
                    "ON" => true,
                    "OFF" => false,
                    _ => return Err(format!("valeur invalide : {a} (ON ou OFF)").into()),
                }
            }
            "--snr" => o.snr_min = Some(nombre()?),
            "--derive-min" => o.derive_min = Some(nombre()?),
            "--derive-max" => o.derive_max = Some(nombre()?),
            "--derive-nulle" => o.derive_nulle = true,
            "--compat-turboseti" => o.compat = true,
            "--csv" if !valeur.is_empty() => sortie = Some(valeur.to_string()),
            _ if a.starts_with("--") => return Err(format!("option inconnue : {a}\n{USAGE_CADENCE}").into()),
            _ => fichiers.push(a.clone()),
        }
    }
    if fichiers.len() < 2 {
        return Err(USAGE_CADENCE.into());
    }
    if let Some(s) = &sortie {
        if fichiers.contains(s) {
            return Err("le fichier CSV ne peut pas remplacer un fichier d'entrée".into());
        }
    }
    let mut dats = Vec::new();
    for (i, f) in fichiers.iter().enumerate() {
        let texte = std::fs::read_to_string(f).map_err(|e| format!("{f} : {e}"))?;
        let d = lire_dat(&texte).map_err(|e| format!("{f} : {e}"))?;
        let on = (i % 2 == 0) == o.on_en_premier;
        println!("{:3} {} {:>7} détection(s)  {}  ({})", i + 1, if on { "ON " } else { "OFF" }, d.touches.len(), f, d.source);
        dats.push(d);
    }
    let t0 = Instant::now();
    let ev = analyse(&dats, &o)?;
    println!("niveau {} : {} ligne(s) retenue(s) en {:?}", o.niveau, ev.len(), t0.elapsed());
    for e in ev.iter().take(20) {
        let t = &dats[e.fichier].touches[e.touche];
        println!("  ON {}  {:8.1} sigma  {:+.4} Hz/s  {:.6} MHz  {}", e.on, t.snr, t.derive, t.freq, e.id);
    }
    if ev.len() > 20 {
        println!("  ... {} autre(s)", ev.len() - 20);
    }
    if let Some(s) = sortie {
        std::fs::write(&s, csv(&dats, &ev))?;
        println!("écrit : {s}");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a: Vec<String> = std::env::args().collect();
    if a.get(1).is_some_and(|x| x == "cadence") {
        return cadence(&a[2..]);
    }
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
    // turboSETI numérote ses détections dans l'ordre des canaux, pas du SNR. Le numéro compte : son analyse ON/OFF
    // (et notre mode compatible de `cadence`) s'en sert pour écarter des doublons.
    let mut lignes = cands.clone();
    if p.mode == Mode::TurboSeti {
        lignes.sort_by_key(|c| c.index);
    }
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
        &lignes,
    );
    std::fs::write(&sortie, &txt)?;
    println!("écrit : {sortie}");
    for c in cands.iter().take(5) {
        println!("  {:8.1} sigma  {:+.4} Hz/s  {:.6} MHz  (canal {})", c.snr, c.drift_hz_s, c.freq_mhz, c.index);
    }
    Ok(())
}
