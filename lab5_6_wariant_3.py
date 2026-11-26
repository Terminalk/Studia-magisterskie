import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(0)

# ---------- filtry ----------
def fir_filter(x, b):
    b = np.asarray(b, float)
    M = len(b)
    y = np.zeros(len(x))
    for n in range(len(x)):
        seg = x[max(0, n - M + 1):n + 1][::-1]      # x[n], x[n-1], ...
        y[n] = np.dot(b[:len(seg)], seg)
    return y

def iir_filter(x, b, a):
    b, a = np.asarray(b, float), np.asarray(a, float)
    y = np.zeros(len(x))
    for n in range(len(x)):
        for k in range(len(b)):
            if n - k >= 0:
                y[n] += b[k] * x[n - k]
        for k in range(1, len(a)):
            if n - k >= 0:
                y[n] -= a[k] * y[n - k]
    return y / a[0]

def lms_filter(x, d, mu, num_taps):
    n = len(x)
    w = np.zeros(num_taps)
    y = np.zeros(n)
    e = np.zeros(n)
    for i in range(num_taps, n):
        xs = x[i - num_taps:i][::-1]
        y[i] = np.dot(w, xs)
        e[i] = d[i] - y[i]
        w += mu * e[i] * xs
    return y, e, w

def snr(clean, sig, skip=0):
    c, s = clean[skip:], sig[skip:]
    return 10 * np.log10(np.sum(c**2) / np.sum((s - c)**2))

# ---------- sygnał ----------
fs = 1000
t = np.linspace(0, 1, fs)
clean = np.sin(2 * np.pi * 5 * t)
x = clean + 0.5 * np.random.randn(len(t))

# ---------- wariant 3 ----------
b_fir = [0, 0, 3]
b_iir, a_iir = [0.6, 0.3, 0.1], [1, 0.5, 0.2]
mu, M = 0.01, 6

y_fir = fir_filter(x, b_fir)
y_iir = iir_filter(x, b_iir, a_iir)
y_lms, e_lms, w = lms_filter(x, clean, mu, M)

# skalowanie do porównania (FIR wzmacnia x3, IIR tłumi)
print("Bieguny IIR:", np.roots(a_iir), "|z| =", np.abs(np.roots(a_iir)))
print("Wzmocnienie DC IIR:", sum(b_iir) / sum(a_iir))
print(f"SNR wejścia          : {snr(clean, x):6.2f} dB")
print(f"SNR FIR (surowy)     : {snr(clean, y_fir):6.2f} dB")
print(f"SNR FIR (3x opóźn.)  : {snr(clean[:-2], y_fir[2:]/3):6.2f} dB")
print(f"SNR IIR (surowy)     : {snr(clean, y_iir):6.2f} dB")
print(f"SNR LMS (po 300 pr.) : {snr(clean, y_lms, 300):6.2f} dB")
print("Wagi LMS:", np.round(w, 3))

# ---------- wykresy ----------
fig, ax = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
ax[0].plot(t, x, label="Zaszumiony sygnał"); ax[0].plot(t, clean, 'k', label="Sygnał czysty")
ax[0].set_title("Sygnał wejściowy")
ax[1].plot(t, x, alpha=.4, label="Zaszumiony"); ax[1].plot(t, y_fir, lw=2, label="FIR b={0,0,3}")
ax[1].set_title("Filtr FIR")
ax[2].plot(t, x, alpha=.4, label="Zaszumiony"); ax[2].plot(t, y_iir, lw=2, label="IIR")
ax[2].set_title("Filtr IIR")
ax[3].plot(t, clean, label="Sygnał pożądany"); ax[3].plot(t, y_lms, lw=2, label="LMS (µ=0.01, M=6)")
ax[3].set_title("Adaptacyjny filtr LMS")
for a_ in ax:
    a_.legend(loc="upper right"); a_.grid(); a_.set_ylabel("Amplituda")
ax[3].set_xlabel("Czas [s]")
plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/wariant3_wykresy.png", dpi=120)

plt.figure(figsize=(10, 4)); plt.plot(t, e_lms); plt.grid()
plt.title("Błąd LMS e[n]"); plt.xlabel("Czas [s]")
plt.savefig("/mnt/user-data/outputs/wariant3_blad_lms.png", dpi=120)
