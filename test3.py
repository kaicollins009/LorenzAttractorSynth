import numpy as np
import soundfile as sf
from scipy.integrate import odeint
from scipy.signal import sawtooth, square
import os
print(os.getcwd())

# PARAMETERS
sr = 44100
duration = 50
fc = 440
mod_freq = 400
middle_time = 35

# TIME VECTOR
t = np.linspace(0, duration, int(sr * duration), endpoint=False)
dt = 1 / sr
t_vals = np.arange(0, duration + middle_time, dt)

# LORENZ ATTRACTOR
def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

trajectory = odeint(lorenz, [1, 1, 1], t_vals)
start_index = int(middle_time / dt)

# Extract and normalize x, y, z data
x = trajectory[start_index:start_index + len(t), 0]
y = trajectory[start_index:start_index + len(t), 1]
z = trajectory[start_index:start_index + len(t), 2]

def normalize(arr):
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

def smooth(arr, window_size=200):
    return np.convolve(arr, np.ones(window_size) / window_size, mode='same')

x_smooth = smooth(normalize(x))
y_smooth = smooth(normalize(y))
z_smooth = smooth(normalize(z))

# MODULATORS WITH DIFFERENT WAVEFORMS
mod_index_x = x_smooth * 3     # Triangle wave depth
mod_index_y = y_smooth * 3     # sine depth
mod_index_z = z_smooth * 3     # Square depth

triangle_wave = sawtooth(2 * np.pi * mod_freq * t, 0.5)  # 0.5 = triangle
saw_wave = sawtooth(2 * np.pi * mod_freq * t)
square_wave = square(2 * np.pi * mod_freq * t)
sine_wave = np.sin(2 * np.pi * mod_freq * t)

mod_x = sine_wave * mod_index_x
mod_y = sine_wave * mod_index_y
mod_z = sine_wave * mod_index_z

# Combine all modulation components
total_modulator = (mod_x + mod_z) * mod_y

# FM synthesis (carrier phase modulated by the combined signal)
modulated = np.sin(2 * np.pi * fc * t + total_modulator)

# Normalize to prevent clipping
modulated /= np.max(np.abs(modulated))

# Save to file
sf.write("fm_timbre_multimod_lorenz2.wav", modulated, sr)
print("Saved as 'fm_timbre_multimod_lorenz2.wav'")