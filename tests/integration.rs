//! Tests de bout en bout : on fabrique de vrais fichiers .fil (en-tête SIGPROC + données) dans un
//! dossier temporaire, puis on les passe par la chaîne complète (lecture mmap -> arbre -> candidats).

use turboseti_rs::filterbank::Filterbank;
use turboseti_rs::search::{search, Params};
use std::path::PathBuf;

struct Lcg(u64);
impl Lcg {
    fn exp(&mut self) -> f32 {
        // bruit de puissance de moyenne 1 (loi exponentielle), déterministe
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((self.0 >> 40) as f32) + 0.5) / (1u64 << 24) as f32;
        -u.ln()
    }
}

fn kw(out: &mut Vec<u8>, k: &str) {
    out.extend((k.len() as u32).to_le_bytes());
    out.extend(k.as_bytes());
}

const FCH1: f64 = 8421.0;
const FOFF: f64 = -2.793_967_723_846_435_5e-6; // MHz, comme Voyager (2,794 Hz)
const TSAMP: f64 = 18.253611008;

/// Fichier de `nt` pas de temps x `nchans` canaux de bruit, avec des signaux injectés :
/// (canal de départ, dérive en canaux par pas de temps (signée), amplitude).
fn fabrique(nom: &str, nt: usize, nchans: usize, signaux: &[(usize, f64, f32)]) -> PathBuf {
    let mut b = Vec::new();
    kw(&mut b, "HEADER_START");
    kw(&mut b, "source_name");
    b.extend(5u32.to_le_bytes());
    b.extend(b"TESTS");
    kw(&mut b, "nbits"); b.extend(32u32.to_le_bytes());
    kw(&mut b, "nchans"); b.extend((nchans as u32).to_le_bytes());
    kw(&mut b, "nifs"); b.extend(1u32.to_le_bytes());
    kw(&mut b, "fch1"); b.extend(FCH1.to_le_bytes());
    kw(&mut b, "foff"); b.extend(FOFF.to_le_bytes());
    kw(&mut b, "tsamp"); b.extend(TSAMP.to_le_bytes());
    kw(&mut b, "tstart"); b.extend(57000.0f64.to_le_bytes());
    kw(&mut b, "HEADER_END");
    // décalage volontairement non multiple de 4 : l'en-tête ci-dessus a une longueur quelconque
    let mut rng = Lcg(2024);
    let mut data: Vec<f32> = (0..nt * nchans).map(|_| rng.exp()).collect();
    for &(c0, pente, amp) in signaux {
        for t in 0..nt {
            let c = (c0 as f64 + pente * t as f64).round() as usize;
            data[t * nchans + c] += amp;
        }
    }
    for v in &data {
        b.extend(v.to_le_bytes());
    }
    let dir = std::env::temp_dir().join("turboseti_rs_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(nom);
    std::fs::write(&path, b).unwrap();
    path
}

fn dans(c: &turboseti_rs::dat::Candidat, canal: usize, derive_hz_s: f64) -> bool {
    c.index.abs_diff(canal) <= 3 && (c.drift_hz_s - derive_hz_s).abs() < 0.02
}

fn hz_par_s(canaux_par_pas: f64) -> f64 {
    // dérive en Hz/s ; l'indice de canal croît quand la fréquence baisse (foff < 0)
    -canaux_par_pas * FOFF.abs() * 1e6 / TSAMP
}

#[test]
fn trouve_deux_signaux_de_derives_opposees() {
    let path = fabrique("deux.fil", 16, 1 << 17, &[(30_000, 1.0, 12.0), (90_000, -0.5, 12.0)]);
    let fb = Filterbank::open(&path).unwrap();
    let p = Params { fscrunch: 1, snr_min: 15.0, max_drift_hz_s: 0.5, ..Params::default() };
    let c = search(&fb, &p).unwrap();
    assert!(c.iter().any(|x| dans(x, 30_000, hz_par_s(1.0))), "signal 1 absent : {c:?}");
    assert!(c.iter().any(|x| dans(x, 90_000, hz_par_s(-0.5))), "signal 2 absent : {c:?}");
}

#[test]
fn derive_superieure_a_un_canal_par_pas() {
    // 2,4 canaux/pas : impossible pour un arbre de Taylor simple, il faut les blocs de dérive
    let path = fabrique("rapide.fil", 16, 1 << 17, &[(50_000, 2.4, 14.0)]);
    let fb = Filterbank::open(&path).unwrap();
    let p = Params { fscrunch: 1, snr_min: 15.0, max_drift_hz_s: 1.0, ..Params::default() };
    let c = search(&fb, &p).unwrap();
    assert!(c.iter().any(|x| dans(x, 50_000, hz_par_s(2.4))), "{c:?}");
}

#[test]
fn bruit_seul_ne_donne_aucun_candidat() {
    let path = fabrique("bruit.fil", 16, 1 << 17, &[]);
    let fb = Filterbank::open(&path).unwrap();
    let c = search(&fb, &Params { snr_min: 25.0, ..Params::default() }).unwrap();
    assert!(c.is_empty(), "faux positifs : {c:?}");
}

#[test]
fn deux_signaux_proches_sont_fusionnes_en_un() {
    // même élagage que turboSETI : un seul candidat dans une fenêtre de 2 x dérive max
    let path = fabrique("proches.fil", 16, 1 << 17, &[(40_000, 0.0, 12.0), (40_010, 0.0, 10.0)]);
    let fb = Filterbank::open(&path).unwrap();
    let c = search(&fb, &Params { snr_min: 15.0, max_drift_hz_s: 0.2, ..Params::default() }).unwrap();
    let proches = c.iter().filter(|x| x.index.abs_diff(40_000) < 100).count();
    assert_eq!(proches, 1, "{c:?}");
}

#[test]
fn nombre_de_pas_de_temps_non_puissance_de_2_refuse() {
    let path = fabrique("douze.fil", 12, 1 << 14, &[]);
    let fb = Filterbank::open(&path).unwrap();
    let e = search(&fb, &Params::default()).unwrap_err();
    assert!(e.contains("puissance de 2"), "{e}");
}

#[test]
fn fichier_tronque_ou_inconnu_est_refuse() {
    let dir = std::env::temp_dir().join("turboseti_rs_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("pas_un_fil.fil");
    std::fs::write(&p, b"ceci n'est pas un filterbank").unwrap();
    assert!(Filterbank::open(&p).is_err());
    assert!(Filterbank::open(dir.join("inexistant.fil")).is_err());
}

/// Vrai fichier Voyager (non versionné, 64 Mio) : test ignoré s'il est absent.
#[test]
fn voyager_si_present() {
    let p = std::path::Path::new("data/voyager.fil");
    if !p.exists() {
        eprintln!("data/voyager.fil absent : test ignoré");
        return;
    }
    let fb = Filterbank::open(p).unwrap();
    let c = search(&fb, &Params::default()).unwrap();
    assert_eq!(c.len(), 3, "{c:?}");
    // résultats identiques à turboSETI 2.3.2 (-M 1 -s 25) : porteuse + 2 bandes latérales
    assert_eq!((c[0].index, (c[0].drift_hz_s * 1e4).round() as i64), (747_929, -3776));
    let mut idx: Vec<usize> = c[1..].iter().map(|x| x.index).collect();
    idx.sort();
    assert_eq!(idx, vec![739_933, 756_037]);
    assert!(c[1..].iter().all(|x| (x.drift_hz_s + 0.3980).abs() < 1e-3));
}

/// Le GPU doit donner exactement les mêmes candidats que le CPU (nécessite un GPU CUDA).
#[cfg(feature = "gpu")]
#[test]
fn gpu_identique_au_cpu() {
    let path = fabrique("gpu.fil", 16, 1 << 17, &[(30_000, 2.2, 12.0), (90_000, -0.7, 12.0), (50_000, 0.0, 14.0)]);
    let fb = Filterbank::open(&path).unwrap();
    let cpu = search(&fb, &Params { snr_min: 15.0, max_drift_hz_s: 1.0, ..Params::default() }).unwrap();
    let gpu = search(&fb, &Params { snr_min: 15.0, max_drift_hz_s: 1.0, gpu: true, ..Params::default() }).unwrap();
    assert!(cpu.len() >= 3);
    assert_eq!(cpu.len(), gpu.len());
    for (a, b) in cpu.iter().zip(&gpu) {
        assert_eq!(a.index, b.index);
        assert!((a.drift_hz_s - b.drift_hz_s).abs() < 1e-9);
        assert!((a.snr - b.snr).abs() < 1e-6 * a.snr.abs().max(1.0), "{} vs {}", a.snr, b.snr);
    }
}

/// Lecture HDF5 : le .h5 d'origine Breakthrough Listen (non versionné) doit donner exactement les
/// mêmes candidats que le .fil de la même observation. Ignoré si un des fichiers est absent.
#[cfg(feature = "hdf5")]
#[test]
fn hdf5_identique_au_fil_si_present() {
    let (fil, h5) = (std::path::Path::new("data/voyager.fil"), std::path::Path::new("data/voyager_bl.h5"));
    if !fil.exists() || !h5.exists() {
        eprintln!("data/voyager.fil ou data/voyager_bl.h5 absent : test ignoré");
        return;
    }
    let a = search(&Filterbank::open(fil).unwrap(), &Params::default()).unwrap();
    let fb5 = Filterbank::open(h5).unwrap();
    assert_eq!((fb5.nchans(), fb5.ntimes()), (1_048_576, 16));
    let b = search(&fb5, &Params::default()).unwrap();
    assert_eq!(a.len(), 3);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.index, y.index);
        assert!((x.drift_hz_s - y.drift_hz_s).abs() < 1e-9);
        assert!((x.snr - y.snr).abs() < 1e-6 * x.snr.abs());
    }
}

#[cfg(not(feature = "hdf5"))]
#[test]
fn hdf5_sans_la_fonctionnalite_donne_une_erreur_claire() {
    let e = Filterbank::open("data/n_importe_quoi.h5").err().expect("doit échouer");
    assert!(e.to_string().contains("--features hdf5"), "{e}");
}

/// Chemin GPU « étagé » (plus de 64 pas de temps, pas de noyau fusionné) : mêmes résultats que le CPU.
#[cfg(feature = "gpu")]
#[test]
fn gpu_etage_identique_au_cpu() {
    let path = fabrique("gpu128.fil", 128, 1 << 15, &[(8_000, 1.5, 4.0), (20_000, -0.4, 4.0)]);
    let fb = Filterbank::open(&path).unwrap();
    let p = Params { snr_min: 12.0, max_drift_hz_s: 0.5, ..Params::default() };
    let cpu = search(&fb, &p).unwrap();
    let gpu = search(&fb, &Params { gpu: true, ..p }).unwrap();
    assert!(cpu.len() >= 2, "{cpu:?}");
    assert_eq!(cpu.len(), gpu.len());
    for (a, b) in cpu.iter().zip(&gpu) {
        assert_eq!(a.index, b.index);
        assert!((a.drift_hz_s - b.drift_hz_s).abs() < 1e-9);
        assert!((a.snr - b.snr).abs() < 1e-6 * a.snr.abs().max(1.0));
    }
}

/// Mode GPU « par morceaux » (matrice trop grande pour la mémoire GPU) : mêmes résultats que le CPU,
/// pour le chemin fusionné (16 pas) et le chemin étagé (128 pas), avec des morceaux plus petits que le fichier.
#[cfg(feature = "gpu")]
#[test]
fn gpu_par_morceaux_identique_au_cpu() {
    for (nt, nchans, signaux) in [
        (16usize, 1usize << 17, vec![(30_000usize, 2.2f64, 12.0f32), (90_000, -0.7, 12.0), (60_000, 0.0, 14.0)]),
        (128, 1 << 15, vec![(8_000, 1.5, 4.0), (20_000, -0.4, 4.0)]),
    ] {
        let path = fabrique(&format!("morceaux{nt}.fil"), nt, nchans, &signaux);
        let fb = Filterbank::open(&path).unwrap();
        let p = Params { snr_min: 12.0, max_drift_hz_s: 1.0, ..Params::default() };
        let cpu = search(&fb, &p).unwrap();
        let gpu = search(&fb, &Params { gpu: true, gpu_morceau: Some(8192), ..p }).unwrap();
        assert!(cpu.len() >= 2, "nt={nt} : {cpu:?}");
        assert_eq!(cpu.len(), gpu.len(), "nt={nt}");
        for (a, b) in cpu.iter().zip(&gpu) {
            assert_eq!(a.index, b.index, "nt={nt}");
            assert!((a.drift_hz_s - b.drift_hz_s).abs() < 1e-9);
            assert!((a.snr - b.snr).abs() < 1e-6 * a.snr.abs().max(1.0));
        }
    }
}

/// Traitement par fenêtres de canaux grossiers (mémoire bornée) : mêmes résultats qu'en un seul bloc,
/// y compris pour des signaux qui traversent la frontière entre deux fenêtres (dérive vers le haut et
/// vers le bas), et pour le sens inversé. 3 canaux grossiers de 2^20 canaux.
#[test]
fn fenetres_identiques_a_un_seul_bloc() {
    let c = 1usize << 20;
    let path = fabrique(
        "fenetres.fil",
        16,
        3 * c,
        &[
            (c - 20, 2.4, 12.0),       // franchit la frontière 0|1 en dérivant vers le haut
            (2 * c - 15, -1.8, 12.0),  // franchit la frontière 1|2 vers le bas
            (c + 500_000, 0.5, 14.0),  // au milieu d'une fenêtre
            (3 * c - 60, 1.0, 12.0),   // près de la fin du fichier
        ],
    );
    let fb = Filterbank::open(&path).unwrap();
    let base = Params { snr_min: 15.0, max_drift_hz_s: 1.0, ..Params::default() };
    let un_bloc = search(&fb, &Params { chunk_segments: Some(3), ..base.clone() }).unwrap();
    let fenetres = search(&fb, &Params { chunk_segments: Some(1), ..base }).unwrap();
    assert!(un_bloc.len() >= 3, "{un_bloc:?}");
    assert_eq!(un_bloc.len(), fenetres.len());
    for (a, b) in un_bloc.iter().zip(&fenetres) {
        assert_eq!(a.index, b.index);
        assert!((a.drift_hz_s - b.drift_hz_s).abs() < 1e-12);
        assert!((a.snr - b.snr).abs() < 1e-9 * a.snr.abs().max(1.0), "{} vs {}", a.snr, b.snr);
    }
}

/// Mode compatible turboSETI : sur le vrai fichier Voyager, mêmes candidats, mêmes dérives et SNR que
/// turboSETI 2.3.2 (valeurs relevées dans sa sortie .dat avec -M 1 -s 25). Ignoré si le fichier est absent.
#[test]
fn mode_turboseti_donne_les_snr_de_turboseti_sur_voyager() {
    let p = std::path::Path::new("data/voyager.fil");
    if !p.exists() {
        eprintln!("data/voyager.fil absent : test ignoré");
        return;
    }
    let fb = Filterbank::open(p).unwrap();
    let c = search(&fb, &Params { mode: turboseti_rs::search::Mode::TurboSeti, ..Params::default() }).unwrap();
    assert_eq!(c.len(), 3, "{c:?}");
    // (canal, dérive Hz/s, SNR) de turboSETI
    for (idx, derive, snr) in [(739_933usize, -0.397966f64, 30.612337f64), (747_929, -0.377557, 245.709641), (756_037, -0.397966, 31.220861)] {
        let x = c.iter().find(|x| x.index.abs_diff(idx) <= 1).unwrap_or_else(|| panic!("canal {idx} absent : {c:?}"));
        assert!((x.drift_hz_s - derive).abs() < 1e-4, "dérive {} vs {}", x.drift_hz_s, derive);
        assert!((x.snr / snr - 1.0).abs() < 2e-3, "SNR {} vs {}", x.snr, snr);
    }
}

/// Fichier .fil avec des valeurs entières (8 ou 16 bits) ou flottantes (32 bits) issues des mêmes nombres.
fn ecrit_fil_valeurs(nom: &str, nbits: u32, nt: usize, nchans: usize, vals: &[u32]) -> PathBuf {
    let mut b = Vec::new();
    kw(&mut b, "HEADER_START");
    kw(&mut b, "nbits"); b.extend(nbits.to_le_bytes());
    kw(&mut b, "nchans"); b.extend((nchans as u32).to_le_bytes());
    kw(&mut b, "nifs"); b.extend(1u32.to_le_bytes());
    kw(&mut b, "fch1"); b.extend(FCH1.to_le_bytes());
    kw(&mut b, "foff"); b.extend(FOFF.to_le_bytes());
    kw(&mut b, "tsamp"); b.extend(TSAMP.to_le_bytes());
    kw(&mut b, "tstart"); b.extend(57000.0f64.to_le_bytes());
    kw(&mut b, "HEADER_END");
    assert_eq!(vals.len(), nt * nchans);
    for &v in vals {
        match nbits {
            8 => b.push(v as u8),
            16 => b.extend((v as u16).to_le_bytes()),
            _ => b.extend((v as f32).to_le_bytes()),
        }
    }
    let dir = std::env::temp_dir().join("turboseti_rs_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(nom);
    std::fs::write(&path, b).unwrap();
    path
}

/// Les fichiers 8 et 16 bits donnent exactement les mêmes candidats que les mêmes valeurs en float32,
/// et le signal injecté est retrouvé.
#[test]
fn entiers_8_et_16_bits_identiques_au_float32() {
    let (nt, nchans) = (16usize, 1usize << 16);
    for (nbits, base, amp) in [(8u32, 40.0f32, 60u32), (16, 4000.0, 6000)] {
        let mut rng = Lcg(77);
        let mut vals: Vec<u32> = (0..nt * nchans).map(|_| (base * (0.7 + 0.3 * rng.exp())) as u32).collect();
        for t in 0..nt {
            vals[t * nchans + 20_000 + t] += amp; // dérive de 1 canal par pas
        }
        let p = Params { snr_min: 12.0, max_drift_hz_s: 0.5, ..Params::default() };
        let entiers = search(&Filterbank::open(ecrit_fil_valeurs(&format!("int{nbits}.fil"), nbits, nt, nchans, &vals)).unwrap(), &p).unwrap();
        let flottants = search(&Filterbank::open(ecrit_fil_valeurs(&format!("flt{nbits}.fil"), 32, nt, nchans, &vals)).unwrap(), &p).unwrap();
        assert!(entiers.iter().any(|x| x.index.abs_diff(20_000) <= 2), "nbits={nbits} : signal absent : {entiers:?}");
        assert_eq!(entiers.len(), flottants.len(), "nbits={nbits}");
        for (a, b) in entiers.iter().zip(&flottants) {
            assert_eq!(a.index, b.index);
            assert!((a.drift_hz_s - b.drift_hz_s).abs() < 1e-12);
            assert!((a.snr - b.snr).abs() < 1e-9 * a.snr.abs().max(1.0));
        }
    }
}

/// Vrai extrait 8 bits d'un fichier FRB 121102 (122 Mo, non versionné) : mêmes candidats que les mêmes valeurs
/// converties en float32 (data/frb8_float.fil). Ignoré si les fichiers sont absents.
#[test]
fn extrait_reel_8_bits_si_present() {
    let (a, b) = (std::path::Path::new("data/frb8_extrait.fil"), std::path::Path::new("data/frb8_float.fil"));
    if !a.exists() || !b.exists() {
        eprintln!("extraits 8 bits absents : test ignoré");
        return;
    }
    let p = Params { snr_min: 6.0, max_drift_hz_s: 300_000.0, ..Params::default() };
    let x = search(&Filterbank::open(a).unwrap(), &p).unwrap();
    let y = search(&Filterbank::open(b).unwrap(), &p).unwrap();
    assert!(!x.is_empty());
    assert_eq!(x.len(), y.len());
    for (u, v) in x.iter().zip(&y) {
        assert_eq!(u.index, v.index);
        assert!((u.snr - v.snr).abs() < 1e-9 * u.snr.abs().max(1.0));
    }
}

/// Fichier float32 à `nifs` polarisations : pour chaque pas de temps, les `nifs` spectres se suivent.
/// `vals[t][pol]` = spectre de `nchans` valeurs.
fn ecrit_fil_pol(nom: &str, nt: usize, nifs: usize, nchans: usize, vals: &[Vec<f32>]) -> PathBuf {
    let mut b = Vec::new();
    kw(&mut b, "HEADER_START");
    kw(&mut b, "nbits"); b.extend(32u32.to_le_bytes());
    kw(&mut b, "nchans"); b.extend((nchans as u32).to_le_bytes());
    kw(&mut b, "nifs"); b.extend((nifs as u32).to_le_bytes());
    kw(&mut b, "fch1"); b.extend(FCH1.to_le_bytes());
    kw(&mut b, "foff"); b.extend(FOFF.to_le_bytes());
    kw(&mut b, "tsamp"); b.extend(TSAMP.to_le_bytes());
    kw(&mut b, "tstart"); b.extend(57000.0f64.to_le_bytes());
    kw(&mut b, "HEADER_END");
    assert_eq!(vals.len(), nt * nifs);
    for v in vals {
        for x in v {
            b.extend(x.to_le_bytes());
        }
    }
    let dir = std::env::temp_dir().join("turboseti_rs_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(nom);
    std::fs::write(&path, b).unwrap();
    path
}

fn bruit(nchans: usize, graine: u64) -> Vec<f32> {
    let mut rng = Lcg(graine);
    (0..nchans).map(|_| rng.exp()).collect()
}

/// Deux polarisations : le signal n'est que dans la seconde ; le choix de la polarisation doit le montrer.
#[test]
fn choix_de_la_polarisation() {
    let (nt, nifs, nchans) = (16usize, 2usize, 1usize << 16);
    let mut vals = Vec::new();
    for t in 0..nt {
        vals.push(bruit(nchans, 100 + t as u64)); // polarisation 0 : bruit seul
        let mut v = bruit(nchans, 500 + t as u64); // polarisation 1 : bruit + signal
        v[25_000 + t] += 30.0;
        vals.push(v);
    }
    let path = ecrit_fil_pol("pol2.fil", nt, nifs, nchans, &vals);
    let p = Params { snr_min: 25.0, max_drift_hz_s: 0.5, ..Params::default() };
    let c0 = search(&Filterbank::open_pol(&path, 0).unwrap(), &p).unwrap();
    let c1 = search(&Filterbank::open_pol(&path, 1).unwrap(), &p).unwrap();
    assert!(c0.is_empty(), "polarisation 0 : {c0:?}");
    assert!(c1.iter().any(|x| x.index.abs_diff(25_000) <= 2), "polarisation 1 : {c1:?}");
    assert!(Filterbank::open_pol(&path, 2).is_err());
}

/// Nombre de pas de temps qui n'est pas une puissance de 2 : refusé, sauf troncature explicite aux 2^k premiers.
#[test]
fn troncature_du_nombre_de_pas_de_temps() {
    let (nt, nchans) = (12usize, 1usize << 16);
    let mut vals = Vec::new();
    for t in 0..nt {
        let mut v = bruit(nchans, 900 + t as u64);
        if t < 8 {
            v[30_000 + t] += 30.0; // signal présent dans les 8 premiers pas seulement
        }
        vals.push(v);
    }
    let path = ecrit_fil_pol("douze_tronque.fil", nt, 1, nchans, &vals);
    let mut fb = Filterbank::open(&path).unwrap();
    let p = Params { snr_min: 25.0, max_drift_hz_s: 0.5, ..Params::default() };
    let e = search(&fb, &p).unwrap_err();
    assert!(e.contains("--tronquer"), "{e}");
    assert_eq!(fb.tronque_puissance_de_2(), 8);
    assert_eq!(fb.ntimes(), 8);
    let c = search(&fb, &p).unwrap();
    assert!(c.iter().any(|x| x.index.abs_diff(30_000) <= 2), "{c:?}");
}

/// Compare l'analyse de cadence à `find_event` de turboSETI. Ignoré si le venv local est absent.
#[test]
fn cadence_identique_a_turboseti_si_present() {
    let python = ["venv/Scripts/python.exe", "venv/bin/python"].iter().map(std::path::Path::new).find(|p| p.exists());
    let Some(python) = python else {
        eprintln!("venv avec turbo_seti absent : test ignoré");
        return;
    };
    let dossier = std::env::temp_dir().join(format!("turboseti_rs_cadence_{}", std::process::id()));
    let sortie = std::process::Command::new(python)
        .arg("tests/compare_find_event.py")
        .arg(env!("CARGO_BIN_EXE_turboSETI-rs"))
        .arg(&dossier)
        .arg("300")
        .env("PYTHONIOENCODING", "utf-8")
        .output()
        .expect("lancement de python");
    let _ = std::fs::remove_dir_all(&dossier);
    assert!(sortie.status.success(), "{}{}", String::from_utf8_lossy(&sortie.stdout), String::from_utf8_lossy(&sortie.stderr));
}

/// En mode compatible, le `.dat` est numéroté dans l'ordre des canaux (comme turboSETI), sinon par SNR.
#[test]
fn ordre_des_lignes_du_dat_selon_le_mode() {
    let f = fabrique("ordre_dat.fil", 16, 8192, &[(2000, hz_par_s(0.4), 8.0), (6000, hz_par_s(0.4), 16.0)]);
    let ordre = |options: &[&str]| -> Vec<usize> {
        let sortie = f.with_extension(format!("{}.dat", options.len()));
        let statut = std::process::Command::new(env!("CARGO_BIN_EXE_turboSETI-rs"))
            .arg(&f)
            .args(["1", "25", "1.0"])
            .arg(&sortie)
            .args(options)
            .output()
            .unwrap();
        assert!(statut.status.success());
        let d = turboseti_rs::cadence::lire_dat(&std::fs::read_to_string(&sortie).unwrap()).unwrap();
        d.touches.iter().map(|t| t.index as usize).collect()
    };
    let (normal, compat) = (ordre(&[]), ordre(&["--compat-turboseti"]));
    assert!(normal.len() >= 2 && normal.windows(2).any(|w| w[0] > w[1]), "{normal:?}");
    assert!(compat.len() >= 2 && compat.windows(2).all(|w| w[0] < w[1]), "{compat:?}");
}
