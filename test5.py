import numpy as np
import soundfile as sf
from scipy.integrate import odeint
from scipy.signal import sawtooth, square
import os
import librosa
from scipy.interpolate import interp1d

print(os.getcwd())

# Load sample
piano_note, _ = librosa.load("BathC2.wav", sr=44100)
if piano_note.ndim > 1:
    piano_note = piano_note.mean(axis=1)

# PARAMETERS
sr = 44100
audio_duration = 5  # Final audio duration = 5 seconds
fc = 32
mod_freq = fc * 6

desired_length = int(sr * audio_duration)

# Loop or cut sample to desired length
if len(piano_note) < desired_length:
    piano_note = np.tile(piano_note, int(np.ceil(desired_length / len(piano_note))))
piano_note = piano_note[:desired_length]

# TIME VECTOR for sound
t = np.linspace(0, audio_duration, desired_length, endpoint=False)
dt = 1 / sr

# ---- Lorenz Attractor Simulation ----
# Simulate Lorenz for 50 seconds
lorenz_simulation_time = 400  # seconds
lorenz_dt = 1 / sr
t_vals_lorenz = np.arange(0, lorenz_simulation_time, lorenz_dt)

def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

trajectory = odeint(lorenz, [1, 1, 1], t_vals_lorenz)

# Normalize and smooth
def normalize(arr):
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

def smooth(arr, window_size=200):
    return np.convolve(arr, np.ones(window_size) / window_size, mode='same')
##MODULATION ENVELOPE
def make_modulation_envelope(length, attack_time=0.2, decay_time=4.9, sr=44100):
    total_samples = length
    attack_samples = int(attack_time * sr)
    decay_samples = int(decay_time * sr)
    
    # Attack phase: ramp from 0 to 1
    attack = np.linspace(0, 1, attack_samples)
    
    # Decay phase: ramp from 1 to 0
    decay = np.linspace(1, 0, decay_samples)
    
    # Combine
    envelope = np.concatenate((attack, decay))
    
    # If envelope is shorter than total length, pad
    if len(envelope) < total_samples:
        envelope = np.pad(envelope, (0, total_samples - len(envelope)), 'constant', constant_values=(0, 0))
    else:
        envelope = envelope[:total_samples]
    
    return envelope

# ---- NEW PART: Extract the middle 20 seconds ----
start_time = 100 # seconds
end_time = 115   # seconds
start_index = int(start_time * sr)
end_index = int(end_time * sr)

# Extract middle portion
trajectory_middle = trajectory[start_index:end_index, :]

# ---- Resample the 20 seconds down to 5 seconds ----
# Current middle length = 20 * sr samples
# We want desired_length samples
x_interp = interp1d(np.linspace(0, 1, trajectory_middle.shape[0]), trajectory_middle[:, 0])(np.linspace(0, 1, desired_length))
y_interp = interp1d(np.linspace(0, 1, trajectory_middle.shape[0]), trajectory_middle[:, 1])(np.linspace(0, 1, desired_length))
z_interp = interp1d(np.linspace(0, 1, trajectory_middle.shape[0]), trajectory_middle[:, 2])(np.linspace(0, 1, desired_length))

# Normalize and smooth after resampling
x = smooth(normalize(x_interp))
y = smooth(normalize(y_interp))
z = smooth(normalize(z_interp))

# ---- Carrier: Piano note + Sine based on Lorenz Y ----
sine_from_y = np.sin(2 * np.pi * (fc + 300 * (y - 0.5)) * t)

#carrier = piano_note * 1
carrier = np.sin(2 * np.pi * fc * t)
# ---- Modulation using X and Z ----
mod_index_x = x * 2
mod_index_z = z * 2
mod_index_y = y * 0.1

triangle_wave = sawtooth(2 * np.pi * mod_freq * t, 0.5)
square_wave = square(2 * np.pi * mod_freq * t)
sin_wave_x = np.sin(2 * np.pi * mod_freq * t)
sin_wave_z = np.sin(2 * np.pi * (mod_freq * 1.2) * t)

mod_x = triangle_wave * mod_index_x
mod_z = square_wave * mod_index_z
mod_y = square_wave * mod_index_y

mod_env = make_modulation_envelope(desired_length, attack_time=0.1, decay_time=3, sr=sr)

total_modulator = (mod_z + mod_x + mod_y) * mod_env

# FM synthesis (phase modulation)
phase = 2 * np.pi * fc * t + total_modulator
modulated = carrier * (1 + total_modulator)

# Normalize
modulated /= np.max(np.abs(modulated))
modulated = modulated.astype('float32')

# Save
sf.write("fm_bath_carrier_lorenz_middle24.wav", modulated, sr)
print("Saved as 'fm_bath_carrier_lorenz_middle24.wav'")
