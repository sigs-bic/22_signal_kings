### FIR filter design

# importing packages
import numpy as np
import scipy.signal as sig
from scipy.io import wavfile
import matplotlib.pyplot as plt

fig, (ax1, ax2, ax3) = plt.subplots(3)
fig.suptitle('Different orders of the FIR filter')

# importing the sound
samplerate, data = wavfile.read('Astroid_destroyer.wav') # Due to the recording, the samplerate is 48000 samples / s.
envelope = abs(sig.hilbert(data)) #absolute value of the Hilbert transform. This is the data we want to filter.

# lowpass filter by a moving average (FIR filter)
order = 250 # order of moving average, higher order -> smoother envelope.
# by having order = 250 and sampling frequency = 48000, the moving average takes the average over 251 samples, which is 251/48000 = 0.0052 s = 5.2 ms

# impulse response
h = np.ones(order+1)/(order+1)

# convolve envelope and impulse response (moving average)
filtered_envelope = sig.convolve(envelope, h, mode = 'same')

time = np.arange(len(filtered_envelope)) / samplerate

ax1.plot(time,filtered_envelope)
ax1.set(xlabel = 'Time [s]', ylabel = 'Amplitude', title = 'Order = 250')


# consequenses for choosing a different order:
# low order:
order_low = 10
lower_h = np.ones(order_low+1)/(order_low+1)

lower_filtered_envelope = sig.convolve(envelope, lower_h, mode = 'same')

lower_time = np.arange(len(lower_filtered_envelope)) / samplerate

ax2.plot(lower_time,lower_filtered_envelope)
ax2.set(xlabel = 'Time [s]', ylabel = 'Amplitude', title = 'Order = 10')

# higher order:
order_high = 2500
higher_h = np.ones(order_high+1)/(order_high+1)

higher_filtered_envelope = sig.convolve(envelope, higher_h, mode = 'same')

higher_time = np.arange(len(higher_filtered_envelope)) / samplerate

ax3.plot(higher_time,higher_filtered_envelope)
ax3.set(xlabel = 'Time [s]', ylabel = 'Amplitude', title = 'Order = 2500')

plt.tight_layout()
plt.show()
