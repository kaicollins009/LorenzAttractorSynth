import numpy as np
import soundfile as sf
from scipy.integrate import odeint
from scipy.signal import sawtooth, square
import os
print(os.getcwd())
import librosa

piano_note, _ = librosa.load("viola.wav", sr=44100)
if piano_note.ndim > 1:
    piano_note = piano_note.mean(axis=1)


# PARAMETERS
sr = 44100
duration = 50
fc = 440
mod_freq = 400
middle_time = 35

#ffff
desired_length = int(sr * duration)

# If shorter, loop it
if len(piano_note) < desired_length:
    piano_note = np.tile(piano_note, int(np.ceil(desired_length / len(piano_note))))
    
piano_note = piano_note[:desired_length]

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
mod_index_x = x_smooth * 5     # Triangle wave depth
mod_index_y = y_smooth * 5     # sine depth
mod_index_z = z_smooth * 5     # Square depth

triangle_wave = sawtooth(2 * np.pi * mod_freq * t, 0.5)  # 0.5 = triangle
saw_wave = sawtooth(2 * np.pi * mod_freq * t)
square_wave = square(2 * np.pi * mod_freq * t)
sine_wave = np.sin(2 * np.pi * mod_freq * t)

mod_x = triangle_wave * mod_index_x
mod_y = sine_wave * mod_index_y
mod_z = square_wave * mod_index_z

# Combine all modulation components
#total_modulator = mod_y
total_modulator = (mod_x + mod_z) * mod_y
# FM synthesis (carrier phase modulated by the combined signal)
phase = 2 * np.pi * fc * t + total_modulator
modulated = piano_note * np.sin(phase)

# Normalize to prevent clipping
modulated /= np.max(np.abs(modulated))
modulated = modulated.astype('float32')
sf.write("fm_viola_carrier_lorenz.wav", modulated, sr)

# Save to file
print("Saved as 'fm_timbre_multimod_lorenz1.wav'")