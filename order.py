# made using Copilot ai

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from scipy.signal import freqz
from scipy.io import wavfile
from scipy.io.wavfile import write, read
import wave
from dataclasses import dataclass
import numpy as np
from IPython.display import Audio
import scipy.signal
import scipy as sp
import matplotlib.pyplot as plt
#from openai import OpenAI
from pathlib import Path
import os 
#from dotenv import load_dotenv
import base64
#from google import genai
#from dotenv import load_dotenv
from scipy.io import wavfile
from scipy.signal import square, ShortTimeFFT
from scipy.signal.windows import gaussian
import sounddevice as sd
from scipy import signal



# filter functions
def plotFilter(b, a, title=""):
    f, h = scipy.signal.freqz(b, a, worN=sr, fs = sr)
    amp = np.abs(h)
    phase = np.angle(h)

    fig, axs = plt.subplots(2, figsize=(8,6), sharex=True)
    fig.suptitle(title)

    axs[0].plot(f, 20*np.log10(amp))
    axs[0].set_xscale("log")
    axs[0].set_title("Amplitude response")
    axs[0].set_ylabel("Gain [dB]")
    axs[0].set_ylim(-40, 5)
    axs[0].grid()
    axs[0].legend()

    axs[1].plot(f, np.degrees(phase))
    axs[1].set_title("Phase response")
    axs[1].set_ylabel("Phase [deg]")
    axs[1].set_xlabel("Frequency [Hz]")
    axs[1].set_xlim(0.1, sr/2)
    axs[1].grid()
    fig.tight_layout()
    plt.show()

# Lowpass
def lowpass(signal, order, fqcut, sr, plot = False):
    b, a = scipy.signal.butter(order, fqcut, btype='low', fs=sr)

    #Fq respons
    if plot:
        plotFilter(b, a, title = "Lowpass Filter")

    return scipy.signal.lfilter(b,a, signal)

def compareLowpassOrders(fqcut, sr):

    orders = [1, 4, 10]

    plt.figure(figsize=(8,5))

    for order in orders:

        b, a = scipy.signal.butter(order, fqcut,
                                   btype='low',
                                   fs=sr)

        f, h = scipy.signal.freqz(b, a, worN=4096, fs=sr)

        plt.plot(f,
                 20*np.log10(np.maximum(np.abs(h), 1e-10)),
                 label=f"Order {order}")

    plt.title("Lowpass filter comparison (Cutoff-frequency = 180 Hz)")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Gain [dB]")
    plt.xscale("log")
    plt.grid()
    plt.ylim(-50, 10)
    plt.legend()

    plt.show()

def compareBandpassOrders(fq_low, fq_high, sr):

    orders = [1, 4, 10]

    plt.figure(figsize=(8,5))

    for order in orders:

        b, a = scipy.signal.butter(
            order,
            [fq_low, fq_high],
            btype='bandpass',
            fs=sr
        )

        f, h = scipy.signal.freqz(
            b, a,
            worN=4096,
            fs=sr
        )

        plt.plot(
            f,
            20*np.log10(np.maximum(np.abs(h), 1e-10)),
            label=f"Order {order}"
        )

    plt.title("Bandpass filter comparison (Low_freq = 6000 Hz, High_freq = 8000 Hz)")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Gain [dB]")
    plt.xscale("log")
    plt.grid()
    plt.ylim(-50, 10)
    plt.xlim(4000,10000)
    plt.legend()

    plt.show()   

compareLowpassOrders(fqcut=180, sr=44100)
compareBandpassOrders(fq_low=6000,fq_high=8000,sr=44100)    
