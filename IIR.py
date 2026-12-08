### IIR filter

# import packages
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sr = 44100 # sampling rate (samples/s)
fc = 10000 # cutoff frequency (Hz)
order = 4 # order of the filter

# building the filter
# converting fc (Hz) to wc (rad/s)
wc = 2 * np.pi * fc
# Prewarp cut off i rad/s
wa = 2 * sr * np.tan(wc / (2 * sr)) # wa is the analog prewarped frequency (rad/s)
print(f"With prewarping:{wa:.2f} rad/s (no pre-warping: {wc:.2f} rad/s)")


# poles in s-plane (formula 8.18, Digital Signal processing)
k = np.arange(order)
# finding the angle of all poles
theta_k = np.pi*(2 * k + order + 1) / (2 * order)
# finding the poles' locations
p_s = wa * np.exp(1j * theta_k) # analog poles: 
k_s = wa ** order # constant to make H(s=0) = H(w=0) = 1

#Bilinear transformation (convert analog filter to digital)
z_z = np.full(order, -1.0) # zeros of the filter
p_z = (2 * sr + p_s) / (2 * sr - p_s) # analog poles transformed into digital poles
k_z = np.real(k_s / np.prod(2 * sr - p_s)) # amplification constant. We need the real amplification - removes small imaginary errors

# chack for stability
print("Digital poles", np.round(p_z, 4)) # prints the poles with 4 decimal points
print("|poles| < 1:", np.all(abs(p_z) < 1)) # binary - if the poles are less than 1 (inside the unit circle), the system is stabile

# converts to filter (using second order systems instead of transfer function to give higher numerical stability)
sos = sig.zpk2sos(z_z, p_z, k_z)

# compute frequency response of filter
f, h = sig.sosfreqz(sos, worN=4096, fs = sr)


##### check to see what the prewarping / no prewarping does:
# building the filter
# converting fc (Hz) to wc (rad/s)
wc = 2 * np.pi * fc
# without prewarping, so use wc instead of wa

# finding the poles' locations
p_s_nonprewarp = wc * np.exp(1j * theta_k) # analog poles: 
k_s_nonprewarp = wc ** order # constant to make H(s=0) = H(w=0) = 1

#Bilinear transformation (convert analog filter to digital)
z_z_nonprewarp = np.full(order, -1.0) # zeros of the filter
p_z_nonprewarp = (2 * sr + p_s_nonprewarp) / (2 * sr - p_s_nonprewarp) # analog poles transformed into digital poles
k_z_nonprewarp = np.real(k_s_nonprewarp / np.prod(2 * sr - p_s_nonprewarp)) # amplification constant. We need the real amplification - removes small imaginary errors

# chack for stability
print("Digital poles", np.round(p_z_nonprewarp, 4)) # prints the poles with 4 decimal points
print("|poles| < 1:", np.all(abs(p_z_nonprewarp) < 1)) # binary - if the poles are less than 1 (inside the unit circle), the system is stabile

# converts to filter (using second order systems instead of transfer function to give higher numerical stability)
sos_nonprewarp = sig.zpk2sos(z_z_nonprewarp, p_z_nonprewarp, k_z_nonprewarp)

# compute frequency response of filter
f_nonprewarp, h_nonprewarp = sig.sosfreqz(sos_nonprewarp, worN=4096, fs = sr)


##### comparing to the scipy butterworth filter
b, a = sig.butter(order, fc, btype='lowpass', fs=sr)
f_butter, h_butter = sig.freqz(b, a, worN = 4096, fs=sr)


fig, (ax1, ax2, ax3) = plt.subplots(3)
# filter (prewarped)
ax1.plot(f, 20 * np.log10(np.abs(h)), label = 'pre-warped')
ax1.plot(f_nonprewarp, 20 * np.log10(np.abs(h_nonprewarp)), label = 'non-prewarped')
ax1.plot(f_butter, 20 * np.log10(np.abs(h_butter)), label = 'scipy butterworth', ls = (0,(5,10)), color = 'black')

ax1.grid(True)
ax1.set(xscale = 'log', xlim=(10**2, sr/2), ylim=(-60, 5), title=f'Butterworth lowpass filter (order {order})', xlabel = 'Frequency[Hz]', ylabel = 'Amplitude[dB]')
ax1.legend()
# phase of filter
ax2.plot(f, np.degrees(np.unwrap(np.angle(h))), label = 'pre-warped')
ax2.plot(f_nonprewarp, np.degrees(np.unwrap(np.angle(h_nonprewarp))), label = 'non-prewarped')
ax2.plot(f_butter, np.degrees(np.unwrap(np.angle(h_butter))), label = 'scipy butterworth', ls = (0,(5,10)), color = 'black')
ax2.grid(True)
ax2.set(xscale = 'log', title=f'Butterworth lowpass filter phase (order {order})', xlim=(10**2, sr/2), xlabel = 'Frequency[Hz]', ylabel = 'Amplitude[dB]')
ax2.legend()

# pole-zero plot of filter
unit_circle = Circle((0, 0), radius = 1, fill = False, color = 'gray', ls = '--', alpha = 0.6) # Unit circle

ax3.add_patch(unit_circle)   
ax3.plot(np.real(z_z), np.imag(z_z), 'o', markersize=8, label='pre-warped zeros', fillstyle = 'top')
ax3.plot(np.real(p_z), np.imag(p_z), 'x', markersize=8, label='pre-warped poles')

ax3.plot(np.real(z_z_nonprewarp), np.imag(z_z_nonprewarp), 'o', markersize=8, label='non-prewarped zeros', fillstyle = 'bottom')
ax3.plot(np.real(p_z_nonprewarp), np.imag(p_z_nonprewarp), 'x', markersize=8, label='non-prewarped poles')

ax3.plot(np.real(np.roots(b)), np.imag(np.roots(b)), 'o', markersize=8, label='scipy butterworth', fillstyle = 'none')
ax3.plot(np.real(np.roots(a)), np.imag(np.roots(a)), '+', markersize=8, label='scipy butterworth', fillstyle = 'none')
ax3.grid(True)

ax3.set_title(f'Pole-zero plot for butterworth lowpass filter (order {order})'); 
ax3.set(xlabel = 'Real part', ylabel = 'Imaginary part')
ax3.axvline(0, color='gray', lw=0.5)
ax3.axhline(0, color='gray', lw=0.5)
ax3.set_aspect('equal')
ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
plt.tight_layout()
plt.show()
