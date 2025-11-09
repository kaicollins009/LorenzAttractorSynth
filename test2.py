import numpy as np
import soundfile as sf
from scipy.integrate import odeint

#PARAMETERS
sr = 44100          # Sample rate
duration = 50       # Total duration of the audio (seconds)
fc = 440            # Carrier frequency (Hz)
mod_freq = 400      # Modulator frequency (Hz)
middle_time = 35     # Start using Lorenz data from 5 seconds in

#TIME VECTOR
t = np.linspace(0, duration, int(sr * duration), endpoint=False)

#LORENZ ATTRACTOR SETUP
def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

#Full attractor time range
dt = 1 / sr
t_vals = np.arange(0, duration + middle_time, dt)  # simulate enough time to reach middle + sound duration

#Integrating the Lorenz system
trajectory = odeint(lorenz, [1, 1, 1], t_vals)

#Get attractor data starting from middle_time
start_index = int(middle_time / dt)
z = trajectory[start_index:start_index + len(t), 2]  # trim to match audio duration

#Normalize and smooth z
z_norm = (z - np.min(z)) / (np.max(z) - np.min(z))

def smooth(arr, window_size=200):
    return np.convolve(arr, np.ones(window_size) / window_size, mode='same')

z_smooth = smooth(z_norm)

#FM TIMBRE MODULATION
mod_index = z_smooth * 5  #depth of modulation
modulator = np.sin(2 * np.pi * mod_freq * t) * mod_index[:len(t)]

#Carrier sine wave at constant pitch
carrier = np.sin(2 * np.pi * fc * t)

#Apply modulation (timbre-only)
modulated = carrier * (1 + modulator)

#Normalize and Save
modulated /= np.max(np.abs(modulated))
sf.write("fm_timbre_modulated_sine_middle_attractor.wav", modulated, sr)
print("Saved as 'fm_timbre_modulated_sine_middle_attractor.wav'")