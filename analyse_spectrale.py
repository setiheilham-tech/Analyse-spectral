#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ANALYSE SPECTRALE : signal, spectre, échantillonnage, spectre échantillonné
TP Traitement du Signal – GSTR1 – ENSA Tétouan (Manip. 2 et 3)

Le programme reprend le signal du TP :
    x(t) = 1*cos(2π·1kHz·t) + 2*cos(2π·2kHz·t) + 5*cos(2π·8kHz·t)

Il produit :
  Figure 1 : signal d'origine x(t) + son spectre
  Figure 2 : échantillonnage à fs (x(t) et x[n]) + spectre du signal échantillonné
  Figure 3 : comparaison fs = 20 kHz (Shannon respecté) / fs = 8 kHz (repliement)
  Figure 4 : balayage de fs de 20 kHz à 1 kHz (pas de 1 kHz) + tableau des repliements
  Figure 5 : signal carré – spectre, synthèse de Fourier (Gibbs) et filtre passe-bas

Dépendances : numpy, matplotlib      (pip install numpy matplotlib)
Lancement   : python analyse_spectrale.py
"""

import numpy as np
import matplotlib

# Mettre SHOW = False pour enregistrer les figures sans les afficher
SHOW = True
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# 1. PARAMÈTRES (modifiables)
# =============================================================================
COMPOSANTES = [(1.0, 1000.0),    # (amplitude, fréquence en Hz)
               (2.0, 2000.0),
               (5.0, 8000.0)]

FS_REF = 20_000.0      # fréquence d'échantillonnage du TP (Hz)
N_ECH = 1000           # nombre d'échantillons du TP
FS_ANALOGIQUE = 400_000.0   # fréquence très élevée pour simuler le signal "continu"


# =============================================================================
# 2. FONCTIONS
# =============================================================================
def signal(t, composantes=COMPOSANTES):
    """x(t) = somme des cosinus A_i * cos(2π f_i t)."""
    x = np.zeros_like(t, dtype=float)
    for A, f in composantes:
        x += A * np.cos(2 * np.pi * f * t)
    return x


def spectre_unilateral(x, fs):
    """Spectre d'amplitude unilatéral par FFT.
    Retourne (fréquences en Hz, amplitudes). Une raie d'un cosinus d'amplitude A
    apparaît à la hauteur A (0 Hz : composante continue)."""
    N = len(x)
    X = np.fft.rfft(x) / N
    amp = 2 * np.abs(X)
    amp[0] /= 2                      # la composante continue n'est pas doublée
    if N % 2 == 0:
        amp[-1] /= 2                 # idem pour la fréquence de Nyquist
    f = np.fft.rfftfreq(N, d=1 / fs)
    return f, amp


def frequence_apparente(f, fs):
    """Fréquence vue après échantillonnage : |f - k·fs|, k entier le plus proche."""
    return abs(f - round(f / fs) * fs)


def raies(f, amp, seuil=0.3):
    """Liste des raies (fréquence, amplitude) : maxima locaux dépassant le seuil.
    Remarque : si N·(fréquence)/fs n'est pas entier (ex. fs = 19 kHz), la raie
    s'étale sur plusieurs points (fuite spectrale) et sa hauteur est un peu plus faible."""
    pics = []
    for i in range(len(amp)):
        gauche = amp[i - 1] if i > 0 else -1
        droite = amp[i + 1] if i < len(amp) - 1 else -1
        if amp[i] > seuil and amp[i] >= gauche and amp[i] >= droite:
            pics.append((float(f[i]), float(amp[i])))
    return pics


def echantillonner(fs, n_ech=N_ECH):
    """Échantillonne x(t) à fs sur n_ech points. Retourne (temps, x[n])."""
    t = np.arange(n_ech) / fs
    return t, signal(t)


def style(ax, titre, xlabel, ylabel):
    ax.set_title(titre, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def tracer_spectre(ax, f, amp, couleur, fmax_khz=None):
    """Spectre en raies (stem) avec valeurs annotées."""
    m, s, b = ax.stem(f / 1e3, amp, linefmt=couleur, markerfmt="o", basefmt=" ")
    plt.setp(m, color=couleur, markersize=4)
    plt.setp(s, color=couleur)
    for fr, a in raies(f, amp):
        ax.annotate(f"{a:.2g}", (fr / 1e3, a), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=8)
    if fmax_khz:
        ax.set_xlim(-0.3, fmax_khz)
    ax.set_ylim(0, max(amp.max() * 1.25, 1))


# =============================================================================
# 3. FIGURE 1 – Signal d'origine et son spectre
# =============================================================================
def figure_signal_origine():
    duree = N_ECH / FS_REF                       # 50 ms
    n = int(duree * FS_ANALOGIQUE)
    t = np.arange(n) / FS_ANALOGIQUE
    x = signal(t)
    f, amp = spectre_unilateral(x, FS_ANALOGIQUE)

    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    ax[0].plot(t * 1e3, x, color="tab:blue", lw=1)
    ax[0].set_xlim(0, 2)                         # on zoome sur 2 ms
    style(ax[0], "Signal d'origine x(t) = cos(2π·1k·t) + 2cos(2π·2k·t) + 5cos(2π·8k·t)",
          "Temps (ms)", "Amplitude")
    tracer_spectre(ax[1], f, amp, "tab:blue", fmax_khz=12)
    style(ax[1], "Spectre du signal d'origine (unilatéral)", "Fréquence (kHz)", "Amplitude")
    fig.tight_layout()
    return fig


# =============================================================================
# 4. FIGURE 2 – Échantillonnage et spectre du signal échantillonné
# =============================================================================
def figure_echantillonnage(fs=FS_REF):
    # Signal "continu" simulé, et échantillons pris à fs
    duree = N_ECH / fs
    n = int(duree * FS_ANALOGIQUE)
    t_c = np.arange(n) / FS_ANALOGIQUE
    x_c = signal(t_c)
    t_e, x_e = echantillonner(fs)
    f, amp = spectre_unilateral(x_e, fs)

    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    ax[0].plot(t_c * 1e3, x_c, color="lightgray", lw=1, label="x(t) continu")
    ax[0].stem(t_e * 1e3, x_e, linefmt="tab:red", markerfmt="o", basefmt=" ", label="x[n] échantillonné")
    ax[0].set_xlim(0, 2)
    ax[0].legend(loc="upper right")
    style(ax[0], f"Échantillonnage à fs = {fs/1e3:g} kHz (période Te = {1e3/fs:.3g} ms)",
          "Temps (ms)", "Amplitude")

    ax[1].step(t_e * 1e3, x_e, where="post", color="tab:red", lw=1)
    ax[1].set_xlim(0, 2)
    style(ax[1], "Signal échantillonné x[n] (reconstruction en escalier)", "Temps (ms)", "Amplitude")

    tracer_spectre(ax[2], f, amp, "tab:red", fmax_khz=fs / 2 / 1e3 + 0.5)
    ax[2].axvline(fs / 2 / 1e3, color="k", ls="--", lw=1)
    ax[2].text(fs / 2 / 1e3, ax[2].get_ylim()[1] * 0.9, " fs/2 (Nyquist)", ha="right", fontsize=8)
    style(ax[2], f"Spectre du signal échantillonné (fs = {fs/1e3:g} kHz, N = {N_ECH}, "
                 f"résolution Δf = fs/N = {fs/N_ECH:g} Hz)",
          "Fréquence (kHz)", "Amplitude")
    fig.tight_layout()
    return fig


# =============================================================================
# 5. FIGURE 3 – fs = 20 kHz (correct) contre fs = 8 kHz (repliement)
# =============================================================================
def figure_comparaison():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, fs, coul in zip(ax, (20_000.0, 8_000.0), ("tab:green", "tab:orange")):
        _, x = echantillonner(fs)
        f, amp = spectre_unilateral(x, fs)
        tracer_spectre(a, f, amp, coul, fmax_khz=fs / 2 / 1e3 + 0.5)
        a.axvline(fs / 2 / 1e3, color="k", ls="--", lw=1)
        etat = "Shannon respecté" if fs >= 2 * 8000 else "REPLIEMENT : 8 kHz → 0 Hz"
        style(a, f"fs = {fs/1e3:g} kHz – {etat}", "Fréquence (kHz)", "Amplitude")
    fig.tight_layout()
    return fig


# =============================================================================
# 6. FIGURE 4 – Balayage de fs de 20 kHz à 1 kHz
# =============================================================================
def figure_balayage():
    liste_fs = list(range(20_000, 0, -1000))
    print("\n" + "=" * 78)
    print("BALAYAGE : fs de 20 kHz à 1 kHz (pas de 1 kHz), N = 1000 échantillons")
    print("=" * 78)
    print(f"{'fs (kHz)':>8} | {'fréquences apparentes théoriques (kHz)':<40} | raies mesurées (kHz : amplitude)")
    print("-" * 78)

    fig, axes = plt.subplots(5, 4, figsize=(15, 12))
    for a, fs in zip(axes.flat, liste_fs):
        _, x = echantillonner(float(fs))
        f, amp = spectre_unilateral(x, float(fs))
        th = sorted({round(frequence_apparente(fc, fs) / 1e3, 3) for _, fc in COMPOSANTES})
        mes = ", ".join(f"{fr/1e3:g}:{am:.3g}" for fr, am in raies(f, amp))
        print(f"{fs/1e3:>8g} | {str(th):<40} | {mes}")
        tracer_spectre(a, f, amp, "tab:purple", fmax_khz=fs / 2 / 1e3 + 0.3)
        a.set_title(f"fs = {fs/1e3:g} kHz", fontsize=9, fontweight="bold")
        a.tick_params(labelsize=7)
        a.grid(True, alpha=0.3)
    fig.suptitle("Spectre de x(t) pour fs variant de 20 kHz à 1 kHz (repliement spectral)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


# =============================================================================
# 7. FIGURE 5 – Signal carré : FFT, synthèse de Fourier (Gibbs) et filtre passe-bas
# =============================================================================
def figure_signal_carre(f0=10.0, A=1.0, fs=1000.0, n=10_000, nb_harm=6, fc=110.0):
    t = np.arange(n) / fs                              # 10 s
    carre = A * np.sign(np.sin(2 * np.pi * f0 * t))
    f, amp = spectre_unilateral(carre, fs)

    # Harmoniques impairs : A_n = 4A/(nπ)
    rangs = np.arange(1, 2 * nb_harm, 2)
    freqs = rangs * f0
    amps_th = 4 * A / (rangs * np.pi)

    # Synthèse de Fourier avec nb_harm termes
    synth = sum(a * np.sin(2 * np.pi * fr * t) for a, fr in zip(amps_th, freqs))

    # Filtre passe-bas idéal appliqué dans le domaine fréquentiel
    X = np.fft.rfft(carre)
    fr_axis = np.fft.rfftfreq(n, d=1 / fs)
    X[fr_axis > fc] = 0
    filtre = np.fft.irfft(X, n)
    f_out, amp_out = spectre_unilateral(filtre, fs)

    print("\n" + "=" * 78)
    print(f"SIGNAL CARRÉ f0 = {f0:g} Hz, A = {A:g} : harmoniques mesurés / théoriques")
    print("=" * 78)
    for r, fr, a_th in zip(rangs, freqs, amps_th):
        k = int(round(fr / (fs / n)))
        print(f"  n = {r:>2} | f = {fr:>5.0f} Hz | mesuré = {amp[k]:.4f} | théorique 4A/(nπ) = {a_th:.4f}")

    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    zoom = (t < 0.4)
    ax[0, 0].plot(t[zoom], carre[zoom], color="tab:red")
    style(ax[0, 0], "Signal carré (f0 = 10 Hz)", "Temps (s)", "Amplitude")

    tracer_spectre(ax[0, 1], f, amp, "tab:red")
    ax[0, 1].set_xlim(-0.01, 0.2)
    ax[0, 1].set_xlabel("Fréquence (kHz)")
    style(ax[0, 1], "Spectre : fondamentale + harmoniques impairs", "Fréquence (kHz)", "Amplitude")

    ax[1, 0].plot(t[zoom], carre[zoom], color="lightgray", label="carré")
    ax[1, 0].plot(t[zoom], synth[zoom], color="tab:blue", label=f"synthèse ({nb_harm} termes)")
    ax[1, 0].legend(loc="upper right", fontsize=8)
    style(ax[1, 0], "Synthèse de Fourier : phénomène de Gibbs", "Temps (s)", "Amplitude")

    ax[1, 1].plot(t[zoom], carre[zoom], color="lightgray", label="entrée")
    ax[1, 1].plot(t[zoom], filtre[zoom], color="goldenrod", label=f"sortie LPF (fc = {fc:g} Hz)")
    ax[1, 1].legend(loc="upper right", fontsize=8)
    style(ax[1, 1], "Filtrage passe-bas", "Temps (s)", "Amplitude")
    fig.tight_layout()
    return fig


# =============================================================================
# 8. PROGRAMME PRINCIPAL
# =============================================================================
def main():
    print("ANALYSE SPECTRALE – signal du TP : 1·cos(2π·1k·t) + 2·cos(2π·2k·t) + 5·cos(2π·8k·t)")
    figs = {
        "fig1_signal_origine.png": figure_signal_origine(),
        "fig2_echantillonnage_20kHz.png": figure_echantillonnage(20_000.0),
        "fig2b_echantillonnage_8kHz.png": figure_echantillonnage(8_000.0),
        "fig3_comparaison_fs.png": figure_comparaison(),
        "fig4_balayage_fs.png": figure_balayage(),
        "fig5_signal_carre.png": figure_signal_carre(),
    }
    for nom, fig in figs.items():
        fig.savefig(nom, dpi=130)
    print("\nFigures enregistrées :", ", ".join(figs))
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
