"""Compare `turboSETI-rs cadence --compat-turboseti` à turboSETI (find_event) sur des cadences aléatoires.

usage : python compare_find_event.py <executable> <dossier_de_travail> [nombre=300]
Nécessite turbo_seti installé dans l'interpréteur utilisé.
"""
import contextlib
import csv
import io
import os
import random
import subprocess
import sys

from turbo_seti.find_event.find_event import find_events


def ecrire(chemin, source, mjd, touches):
    with open(chemin, "w", newline="\n") as f:
        f.write("# -------------------------- o --------------------------\n")
        f.write("# File ID: %s \n" % os.path.basename(chemin).replace(".dat", ".h5"))
        f.write("# -------------------------- o --------------------------\n")
        f.write("# Source:%s\n" % source)
        f.write("# MJD: %18.12f\tRA: N/A\tDEC: N/A\n" % mjd)
        f.write("# DELTAT:  18.253611\tDELTAF(Hz):   2.793968\tmax_drift_rate:   1.000000\tobs_length: 292.057776\n")
        f.write("# --------------------------\n")
        f.write("# Top_Hit_# \tDrift_Rate \tSNR \tUncorrected_Frequency \tCorrected_Frequency \tIndex \tfreq_start \tfreq_end \tSEFD \tSEFD_freq \tCoarse_Channel_Number \tFull_number_of_hits \t\n")
        f.write("# --------------------------\n")
        for i, (derive, snr, freq) in enumerate(touches):
            f.write("%06d\t%10.6f\t%10.6f\t%14.6f\t%14.6f\t%d\t%14.6f\t%14.6f\t0.0\t%14.6f\t0\t%d\t\n"
                    % (i + 1, derive, snr, freq, freq, i, freq, freq, 0.0, len(touches)))


def fabrique(rng, dossier):
    n = rng.randint(2, 6)
    on_premier = rng.random() < 0.7
    signaux = []
    for _ in range(rng.randint(1, 12)):
        # fréquences resserrées pour que les plages de recherche se recouvrent
        f0 = 1420.0 + rng.choice([0.0005, 0.003, 0.05]) * rng.randint(0, 40)
        derive = rng.choice([0.0, 0.0, rng.uniform(-1, 1), rng.uniform(-0.1, 0.1)])
        signaux.append((f0, derive, rng.random() < 0.6))
    chemins = []
    for i in range(n):
        on = (i % 2 == 0) == on_premier
        delai = i * 305.0
        touches = []
        for f0, derive, ciel in signaux:
            if (ciel and not on) or rng.random() < 0.15:
                continue
            gigue = rng.choice([0.0, rng.uniform(-4e-4, 4e-4)])
            touches.append((derive, rng.uniform(10, 100), f0 + derive * delai / 1e6 + gigue))
        if rng.random() < 0.05:
            touches = []
        rng.shuffle(touches)
        chemin = os.path.join(dossier, "obs%d.dat" % i)
        ecrire(chemin, "ETOILE" if on else "AILLEURS%d" % i, 60000.0 + delai / 86400.0, touches)
        chemins.append(chemin)
    return chemins, on_premier


def cle(rang, num, fichier, statut, ident, dans, rfi, delai):
    entier = lambda v: "" if v in ("", None) or v != v else str(int(float(v)))
    return (int(rang), int(num), str(fichier), str(statut), str(ident), entier(dans), entier(rfi), round(float(delai), 3))


def main():
    exe, dossier = sys.argv[1], sys.argv[2]
    nombre = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    os.makedirs(dossier, exist_ok=True)
    rng = random.Random(12345)
    ecarts, non_vides, lignes = 0, [0, 0, 0], 0
    for essai in range(nombre):
        chemins, on_premier = fabrique(rng, dossier)
        niveau = rng.choice([1, 2, 3, 3])
        snr = rng.choice([None, None, 25.0])
        dmin = rng.choice([None, None, 0.05])
        dmax = rng.choice([None, None, 0.8])
        nulle = rng.random() < 0.3
        with contextlib.redirect_stdout(io.StringIO()):
            table = find_events(chemins, check_zero_drift=nulle, filter_threshold=niveau,
                                on_off_first="ON" if on_premier else "OFF", SNR_cut=snr,
                                min_drift_rate=dmin, max_drift_rate=dmax)
        attendu = []
        if table is not None:
            for rang, r in table.iterrows():
                attendu.append(cle(rang, r["TopHitNum"], r["FileID"], r["status"], r["Hit_ID"],
                                   r["in_n_ons"], r["RFI_in_range"], r["delta_t"]))
        sortie = os.path.join(dossier, "evenements.csv")
        cmd = [exe, "cadence", *chemins, "--compat-turboseti", "--filtre=%d" % niveau,
               "--premier=%s" % ("ON" if on_premier else "OFF"), "--csv=" + sortie]
        for nom, valeur in (("snr", snr), ("derive-min", dmin), ("derive-max", dmax)):
            if valeur is not None:
                cmd.append("--%s=%s" % (nom, valeur))
        if nulle:
            cmd.append("--derive-nulle")
        subprocess.run(cmd, check=True, capture_output=True)
        with open(sortie, newline="", encoding="utf-8") as f:
            obtenu = [cle(r[""], r["TopHitNum"], r["FileID"], r["status"], r["Hit_ID"],
                          r["in_n_ons"], r["RFI_in_range"], r["delta_t"]) for r in csv.DictReader(f)]
        if attendu != obtenu:
            ecarts += 1
            if ecarts <= 3:
                print("ECART essai", essai, "niveau", niveau, "\n turboSETI", attendu, "\n turboSETI-rs", obtenu)
        non_vides[niveau - 1] += bool(attendu)
        lignes += len(attendu)
    print("%d cadences, %d écart(s), %d lignes comparées, cas non vides par niveau : %s" % (nombre, ecarts, lignes, non_vides))
    sys.exit(1 if ecarts else 0)


if __name__ == "__main__":
    main()
