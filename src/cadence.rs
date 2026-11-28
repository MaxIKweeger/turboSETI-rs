//! Analyse ON/OFF d'une cadence d'observations à partir de fichiers `.dat`.
//!
//! Méthode de turboSETI 2.3.2 (`turbo_seti/find_event/find_event.py`), réécrite ici :
//!  - niveau 1 : les détections des observations ON qui passent les filtres (dérive nulle exclue par
//!    défaut, seuils de SNR et de dérive, bornes strictes) ;
//!  - niveau 2 : parmi elles, celles qui n'ont aucune détection OFF à moins de
//!    `dérive maximale x durée d'observation` de leur fréquence ;
//!  - niveau 3 : les signaux présents dans TOUS les ON : depuis une détection du premier ON, on cherche dans
//!    chaque autre ON une détection à la fréquence prévue `f + dérive x délai`, à
//!    `± |dérive| x 2 x durée` près.
//! Quand la dérive utilisée vaut 0, elle est remplacée par `DELTAF / DELTAT`, comme dans turboSETI.

use std::collections::HashSet;
use std::fmt::Write;

/// Une ligne d'un fichier `.dat`.
#[derive(Debug, Clone, PartialEq)]
pub struct Touche {
    pub num: u64,
    pub derive: f64,
    pub snr: f64,
    pub freq: f64,
    pub index: u64,
    pub freq_debut: f64,
    pub freq_fin: f64,
    pub canal_grossier: u64,
    pub total: u64,
}

/// Un fichier `.dat` (en-tête et détections).
#[derive(Debug, Clone)]
pub struct Dat {
    pub fichier: String,
    pub source: String,
    pub mjd: f64,
    pub ra: String,
    pub dec: String,
    pub deltat: f64,
    pub deltaf: f64,
    pub derive_max: f64,
    pub duree: f64,
    pub touches: Vec<Touche>,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// Niveau de filtrage : 1, 2 ou 3.
    pub niveau: u8,
    /// `true` si la première observation est un ON ; les fichiers alternent ensuite.
    pub on_en_premier: bool,
    /// Garder les dérives nulles.
    pub derive_nulle: bool,
    pub snr_min: Option<f64>,
    pub derive_min: Option<f64>,
    pub derive_max: Option<f64>,
    /// Reproduire turboSETI : doublons du niveau 3 écartés d'après le numéro de détection (non unique d'un
    /// fichier à l'autre), et pas de contrôle de l'ordre ni des résolutions des fichiers.
    pub compat: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { niveau: 3, on_en_premier: true, derive_nulle: false, snr_min: None, derive_min: None, derive_max: None, compat: false }
    }
}

/// Une détection retenue.
#[derive(Debug, Clone)]
pub struct Evenement {
    /// Indice du fichier dans la liste fournie.
    pub fichier: usize,
    /// Indice de la détection dans ce fichier.
    pub touche: usize,
    /// Rang parmi toutes les détections ON (première colonne du CSV de turboSETI).
    pub rang: usize,
    /// Numéro de l'observation ON (à partir de 1, les ON sans détection ne comptent pas, comme turboSETI).
    pub on: usize,
    /// Identifiant `SOURCE_rang` de l'événement (niveau 3).
    pub id: String,
    /// Nombre d'AUTRES ON contenant le signal (renseigné sur les lignes du premier ON au niveau 3).
    pub dans_n_on: Option<usize>,
    /// Nombre de détections OFF dans la plage (renseigné à partir du niveau 2).
    pub rfi: Option<usize>,
    /// Délai (s) depuis le premier ON.
    pub delai: f64,
}

/// Lit le texte d'un fichier `.dat` (le nôtre ou celui de turboSETI).
pub fn lire_dat(texte: &str) -> Result<Dat, String> {
    let lignes: Vec<&str> = texte.lines().collect();
    if lignes.len() < 9 {
        return Err("en-tête .dat incomplet".into());
    }
    // valeur du champ « nom: valeur » d'une ligne dont les champs sont séparés par des tabulations
    let champ = |i: usize, nom: &str| -> Result<String, String> {
        lignes[i]
            .trim_start_matches('#')
            .split('\t')
            .filter_map(|c| c.split_once(':'))
            .find(|(n, _)| n.trim() == nom)
            .map(|(_, v)| v.trim().to_string())
            .ok_or_else(|| format!("champ « {nom} » absent de l'en-tête (ligne {})", i + 1))
    };
    let nombre = |i: usize, nom: &str| -> Result<f64, String> {
        let v = champ(i, nom)?;
        v.parse().map_err(|_| format!("champ « {nom} » illisible : {v:?}"))
    };
    let mut touches = Vec::new();
    for (i, l) in lignes.iter().enumerate().skip(9) {
        let c: Vec<&str> = l.split_whitespace().collect();
        if c.is_empty() {
            continue;
        }
        if c.len() < 12 {
            return Err(format!("ligne {} : {} colonnes au lieu de 12", i + 1, c.len()));
        }
        let f = |k: usize| c[k].parse::<f64>().map_err(|_| format!("ligne {} : valeur illisible {:?}", i + 1, c[k]));
        let u = |k: usize| c[k].parse::<u64>().map_err(|_| format!("ligne {} : entier illisible {:?}", i + 1, c[k]));
        touches.push(Touche {
            num: u(0)?,
            derive: f(1)?,
            snr: f(2)?,
            freq: f(3)?,
            index: u(5)?,
            freq_debut: f(6)?,
            freq_fin: f(7)?,
            canal_grossier: u(10)?,
            total: u(11)?,
        });
    }
    Ok(Dat {
        fichier: champ(1, "File ID")?,
        source: champ(3, "Source")?,
        mjd: nombre(4, "MJD")?,
        ra: champ(4, "RA")?,
        dec: champ(4, "DEC")?,
        deltat: nombre(5, "DELTAT")?,
        deltaf: nombre(5, "DELTAF(Hz)")?,
        derive_max: nombre(5, "max_drift_rate")?,
        duree: nombre(5, "obs_length")?,
        touches,
    })
}

fn nom_source(s: &str) -> String {
    s.to_uppercase().trim_matches(|c| c == '\'' || c == 'B').to_string()
}

/// Contrôles de cohérence d'une cadence (hors mode compatible).
fn verifie(dats: &[Dat], on_en_premier: bool) -> Result<(), String> {
    let est_on = |i: usize| (i % 2 == 0) == on_en_premier;
    let premier = &dats[0];
    for (i, d) in dats.iter().enumerate().skip(1) {
        if (d.deltaf - premier.deltaf).abs() > 1e-5 || (d.deltat - premier.deltat).abs() > 1e-5 {
            return Err(format!("résolutions différentes (DELTAF/DELTAT) entre {} et {}", premier.fichier, d.fichier));
        }
        if d.mjd <= dats[i - 1].mjd {
            return Err(format!("fichiers hors de l'ordre d'observation : {} n'est pas postérieur à {}", d.fichier, dats[i - 1].fichier));
        }
    }
    let sources: HashSet<String> = dats.iter().enumerate().filter(|&(i, _)| est_on(i)).map(|(_, d)| nom_source(&d.source)).collect();
    if sources.len() > 1 {
        return Err(format!("les observations ON visent plusieurs sources : {sources:?} (ordre des fichiers ou --premier ?)"));
    }
    Ok(())
}

/// Dérive utilisée pour une plage de recherche : jamais nulle (voir l'en-tête du module).
fn derive_effective(derive: f64, d: &Dat) -> f64 {
    if derive == 0.0 { d.deltaf / d.deltat } else { derive }
}

/// Nombre de valeurs de `tri` (trié) strictement comprises entre `bas` et `haut`.
fn compte(tri: &[f64], bas: f64, haut: f64) -> usize {
    tri.partition_point(|&f| f < haut).saturating_sub(tri.partition_point(|&f| f <= bas))
}

/// Analyse la cadence `dats`, donnée dans l'ordre d'observation.
pub fn analyse(dats: &[Dat], o: &Options) -> Result<Vec<Evenement>, String> {
    if !(1..=3).contains(&o.niveau) {
        return Err("le niveau de filtrage doit être 1, 2 ou 3".into());
    }
    if dats.len() < 2 {
        return Err("une cadence contient au moins 2 fichiers (ON et OFF)".into());
    }
    if !o.compat {
        verifie(dats, o.on_en_premier)?;
    }
    let est_on = |i: usize| (i % 2 == 0) == o.on_en_premier;
    let nombre_on = (0..dats.len()).filter(|&i| est_on(i)).count();

    // toutes les détections ON, dans l'ordre des fichiers
    let mut on: Vec<Evenement> = Vec::new();
    let (mut num_on, mut reference) = (0usize, 0.0f64);
    for (i, d) in dats.iter().enumerate().filter(|&(i, d)| est_on(i) && !d.touches.is_empty()) {
        num_on += 1;
        if num_on == 1 {
            reference = d.mjd;
        }
        for t in 0..d.touches.len() {
            let delai = (d.mjd - reference) * 3600.0 * 24.0;
            on.push(Evenement { fichier: i, touche: t, rang: on.len(), on: num_on, id: String::new(), dans_n_on: None, rfi: None, delai });
        }
    }
    let sources: HashSet<String> = on.iter().map(|e| nom_source(&dats[e.fichier].source)).collect();
    if sources.len() > 1 {
        return Err(format!("les observations ON visent plusieurs sources : {sources:?}"));
    }

    // ---- niveau 1 ----
    let touche = |e: &Evenement| &dats[e.fichier].touches[e.touche];
    on.retain(|e| {
        let t = touche(e);
        (o.derive_nulle || t.derive != 0.0)
            && o.snr_min.is_none_or(|s| t.snr.abs() > s.abs())
            && o.derive_min.is_none_or(|m| t.derive.abs() > m.abs())
            && o.derive_max.is_none_or(|m| t.derive.abs() < m.abs())
    });
    if o.niveau == 1 {
        return Ok(on);
    }

    // ---- niveau 2 ----
    let mut off: Vec<f64> = dats.iter().enumerate().filter(|&(i, _)| !est_on(i)).flat_map(|(_, d)| d.touches.iter().map(|t| t.freq)).collect();
    off.sort_unstable_by(f64::total_cmp);
    for e in &mut on {
        let (d, f) = (&dats[e.fichier], dats[e.fichier].touches[e.touche].freq);
        let demi = derive_effective(d.derive_max, d).abs() * d.duree / 1e6;
        e.rfi = Some(compte(&off, f - demi, f + demi));
    }
    on.retain(|e| e.rfi == Some(0));
    if o.niveau == 2 || on.is_empty() {
        return Ok(on);
    }

    // ---- niveau 3 ----
    // une table par ON (indices dans `on`), triée par fréquence
    let tables: Vec<Vec<(f64, usize)>> = (1..=nombre_on)
        .map(|n| {
            let mut v: Vec<(f64, usize)> = on.iter().enumerate().filter(|(_, e)| e.on == n).map(|(k, e)| (touche(e).freq, k)).collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            v
        })
        .collect();
    if tables.iter().any(|t| t.is_empty()) {
        return Ok(Vec::new()); // un ON sans détection : aucun signal ne peut être présent dans tous
    }
    // détections de la table `n` compatibles avec la détection `k`, dans l'ordre d'origine
    let suivre = |k: usize, n: usize| -> Vec<usize> {
        let d = &dats[on[k].fichier];
        let t = touche(&on[k]);
        let derive = derive_effective(t.derive, d);
        let delai = on[tables[n][0].1].delai;
        let prevue = t.freq + derive * delai / 1e6;
        let demi = derive.abs() * (2.0 * d.duree) / 1e6;
        let (bas, haut) = (prevue - demi, prevue + demi);
        let debut = tables[n].partition_point(|&(f, _)| f <= bas);
        let mut v: Vec<usize> = tables[n][debut..].iter().take_while(|&&(f, _)| f < haut).map(|&(_, k)| k).collect();
        v.sort_unstable();
        v
    };
    let mut premier: Vec<usize> = (0..on.len()).filter(|&k| on[k].on == 1).collect();
    let mut dans: Vec<usize> = Vec::new();
    premier.retain(|&k| {
        let n = (1..nombre_on).filter(|&n| !suivre(k, n).is_empty()).count();
        dans.push(n);
        n == nombre_on - 1
    });
    let comptes: Vec<(usize, usize)> = (0..on.len()).filter(|&k| on[k].on == 1).zip(dans).collect();

    let mut sortie = Vec::new();
    let mut vus_num: HashSet<u64> = HashSet::new(); // mode compatible
    let mut vus: HashSet<usize> = HashSet::new(); // mode normal : une ligne par détection
    for &k in &premier {
        let id = format!("{}_{}", dats[on[k].fichier].source.to_uppercase(), on[k].rang);
        for n in 0..nombre_on {
            let groupe = suivre(k, n);
            let Some(&tete) = groupe.first() else { continue };
            if o.compat && !vus_num.insert(touche(&on[tete]).num) {
                continue; // turboSETI écarte tout le groupe d'après le numéro de sa première détection
            }
            for j in groupe {
                if !o.compat && !vus.insert(j) {
                    continue;
                }
                let mut e = on[j].clone();
                e.id = id.clone();
                e.dans_n_on = comptes.iter().find(|c| c.0 == j).map(|c| c.1);
                sortie.push(e);
            }
        }
    }
    Ok(sortie)
}

/// Tableau CSV avec les colonnes de turboSETI.
pub fn csv(dats: &[Dat], evenements: &[Evenement]) -> String {
    let mut s = String::from(",TopHitNum,DriftRate,SNR,Freq,ChanIndx,FreqStart,FreqEnd,CoarseChanNum,FullNumHitsInRange,FileID,Source,MJD,RA,DEC,DELTAT,DELTAF,max_drift_rate,obs_length,Hit_ID,status,in_n_ons,RFI_in_range,delta_t\n");
    let texte = |v: &str| if v.contains([',', '"']) { format!("\"{}\"", v.replace('"', "\"\"")) } else { v.to_string() };
    let option = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_default();
    for e in evenements {
        let d = &dats[e.fichier];
        let t = &d.touches[e.touche];
        let _ = writeln!(
            s,
            "{},{},{:.6},{:.6},{:.6},{},{:.6},{:.6},{},{},{},{},{:.12},{},{},{:.6},{:.6},{:.6},{:.6},{},on_table_{},{},{},{}",
            e.rang, t.num, t.derive, t.snr, t.freq, t.index, t.freq_debut, t.freq_fin, t.canal_grossier, t.total,
            texte(&d.fichier), texte(&d.source.to_uppercase()), d.mjd, texte(&d.ra), texte(&d.dec),
            d.deltat, d.deltaf, d.derive_max, d.duree, texte(&e.id), e.on, option(e.dans_n_on), option(e.rfi), e.delai
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dat::{formate, Candidat, EnTete};

    /// Observation `i` (toutes les 300 s) avec des détections (fréquence MHz, dérive Hz/s).
    fn obs(i: usize, source: &str, signaux: &[(f64, f64)]) -> Dat {
        let touches = signaux
            .iter()
            .enumerate()
            .map(|(k, &(freq, derive))| Touche { num: k as u64 + 1, derive, snr: 30.0, freq, index: k as u64, freq_debut: freq, freq_fin: freq, canal_grossier: 0, total: signaux.len() as u64 })
            .collect();
        Dat { fichier: format!("obs{i}.h5"), source: source.into(), mjd: 60000.0 + i as f64 * 300.0 / 86400.0, ra: "N/A".into(), dec: "N/A".into(), deltat: 18.0, deltaf: 2.8, derive_max: 1.0, duree: 300.0, touches }
    }
    /// Fréquence à l'observation `i` d'un signal parti de `f0`.
    fn f(f0: f64, derive: f64, i: usize) -> f64 {
        f0 + derive * (i as f64 * 300.0) / 1e6
    }
    /// ABACAD : un signal du ciel (ON seulement), une interférence (partout), un signal absent du 3e ON.
    fn cadence() -> Vec<Dat> {
        (0..6)
            .map(|i| {
                let on = i % 2 == 0;
                let mut s = vec![(f(1500.0, 0.0, i), 0.0)];
                if on {
                    s.push((f(1420.0, 0.3, i), 0.3));
                    if i < 4 {
                        s.push((f(1430.0, -0.2, i), -0.2));
                    }
                } else {
                    s.push((f(1440.0, 0.1, i), 0.1));
                }
                s.push((f(1440.0, 0.1, i), 0.1));
                obs(i, if on { "ETOILE" } else { "AILLEURS" }, &s)
            })
            .collect()
    }
    fn freqs(d: &[Dat], v: &[Evenement]) -> Vec<i64> {
        let mut r: Vec<i64> = v.iter().map(|e| d[e.fichier].touches[e.touche].freq.round() as i64).collect();
        r.sort();
        r.dedup();
        r
    }

    #[test]
    fn les_trois_niveaux() {
        let d = cadence();
        let run = |niveau| analyse(&d, &Options { niveau, ..Options::default() }).unwrap();
        assert_eq!(freqs(&d, &run(1)), vec![1420, 1430, 1440]); // la dérive nulle (1500) est exclue
        assert_eq!(freqs(&d, &run(2)), vec![1420, 1430]); // 1440 est aussi dans les OFF
        let n3 = run(3);
        assert_eq!(freqs(&d, &n3), vec![1420]); // 1430 manque au 3e ON
        assert_eq!(n3.len(), 3); // une ligne par ON
        assert_eq!(n3[0].dans_n_on, Some(2));
    }

    #[test]
    fn le_mode_compatible_perd_des_lignes_de_meme_numero() {
        // le signal porte le numéro 2 dans chaque ON : turboSETI n'en garde que la première ligne
        let d = cadence();
        let v = analyse(&d, &Options { compat: true, ..Options::default() }).unwrap();
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn bornes_strictes() {
        let d = cadence();
        let n = |o: Options| analyse(&d, &o).unwrap().len();
        let base = Options { niveau: 1, ..Options::default() };
        assert_eq!(n(Options { snr_min: Some(30.0), ..base.clone() }), 0);
        assert!(n(Options { snr_min: Some(29.9), ..base.clone() }) > 0);
        assert_eq!(n(Options { derive_min: Some(0.3), ..base.clone() }), 0);
        assert_eq!(n(Options { derive_max: Some(0.1), ..base.clone() }), 0);
        assert!(n(Options { derive_nulle: true, ..base.clone() }) > n(base));
        assert_eq!(compte(&[1.0, 2.0, 3.0], 1.0, 3.0), 1);
        assert_eq!(compte(&[1.0], 2.0, 1.0), 0);
    }

    #[test]
    fn cadences_incoherentes_refusees() {
        let o = Options::default();
        let mut d = cadence();
        d.swap(0, 2);
        assert!(analyse(&d, &o).unwrap_err().contains("ordre"));
        let mut d = cadence();
        d[2].source = "AUTRE".into();
        assert!(analyse(&d, &o).unwrap_err().contains("plusieurs sources"));
        let mut d = cadence();
        d[3].deltaf = 3.0;
        assert!(analyse(&d, &o).unwrap_err().contains("résolutions"));
        assert!(analyse(&d[..1], &o).is_err());
        assert!(analyse(&cadence(), &Options { niveau: 4, ..o }).is_err());
    }

    #[test]
    fn on_sans_detection_et_off_en_premier() {
        let mut d = cadence();
        d[2].touches.clear();
        assert!(analyse(&d, &Options::default()).unwrap().is_empty());
        // BACADA : les mêmes observations avec un OFF en tête
        let c = cadence();
        let d: Vec<Dat> = [1, 0, 3, 2, 5, 4].iter().enumerate().map(|(i, &k)| Dat { mjd: c[i].mjd, ..c[k].clone() }).collect();
        assert!(analyse(&d, &Options { niveau: 2, on_en_premier: false, ..Options::default() }).is_ok());
    }

    #[test]
    fn lecture_de_ce_que_nous_ecrivons() {
        let h = EnTete { fichier: "x.h5", source: "Voyager1", mjd: 57650.782094907408, deltat_s: 18.253611, deltaf_hz: 2.793968, max_drift_rate: 1.0, obs_length_s: 292.057776 };
        let c = Candidat { drift_hz_s: -0.377557, snr: 687.200323, freq_mhz: 8419.297028, index: 747929, freq_start_mhz: 8419.297028, freq_end_mhz: 8419.297028 };
        let d = lire_dat(&formate(&h, &[c])).unwrap();
        assert_eq!((d.fichier.as_str(), d.source.as_str()), ("x.h5", "Voyager1"));
        assert_eq!((d.deltat, d.deltaf, d.derive_max, d.duree), (18.253611, 2.793968, 1.0, 292.057776));
        assert_eq!(d.touches.len(), 1);
        assert_eq!((d.touches[0].num, d.touches[0].derive, d.touches[0].freq, d.touches[0].index), (1, -0.377557, 8419.297028, 747929));
        assert!(lire_dat(&formate(&h, &[])).unwrap().touches.is_empty());
        assert!(lire_dat("n'importe quoi").is_err());
    }
}
