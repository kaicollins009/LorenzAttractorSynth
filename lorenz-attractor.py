import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import sounddevice as sd
import threading

#Lorenz system
def lorenz(state, t, sigma=10, beta=8/3, rho=28, speed = 1):
    x, y, z = state
    dxdt = speed * sigma * (y - x)
    dydt = speed * x * (rho - z) - y
    dzdt = speed * x * y - beta * z
    return [dxdt, dydt, dzdt]

#Simulation parameters
dt = 0.05
duration = 20
t_vals = np.arange(0, duration, dt)
initial_state = [1.0, 1.0, 1.0]
trajectory = odeint(lorenz, initial_state, t_vals)

#Normalize z for FM mapping
z_vals = trajectory[:, 2]
z_norm = (z_vals - np.min(z_vals)) / (np.max(z_vals) - np.min(z_vals))

#Audio settings
sample_rate = 44100
samples_per_frame = int(sample_rate * dt)
total_samples = samples_per_frame * len(z_norm)
fc = 440  #Carrier frequency

#Precompute time array for full duration
t_audio = np.linspace(0, duration, total_samples, endpoint=False)

#Prebuild full audio array (or stream later)
audio = np.zeros(total_samples)

for i, z in enumerate(z_norm):
    fm = 200 + z * 800     # Modulator freq: 200–1000 Hz
    I = z * 10             # Modulation index
    t0 = i * samples_per_frame
    t1 = t0 + samples_per_frame
    t_segment = t_audio[t0:t1]

    if len(t_segment) == 0:
        continue

    audio[t0:t1] = np.sin(2 * np.pi * fc * t_segment + I * np.sin(2 * np.pi * fm * t_segment))

#Normalize audio
audio /= np.max(np.abs(audio))

#Start audio in a separate thread
def play_audio():
    sd.play(audio, sample_rate)
    sd.wait()

audio_thread = threading.Thread(target=play_audio)
audio_thread.start()

#Plot setup
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
line, = ax.plot([], [], [], lw=0.5)

ax.set_xlim(np.min(trajectory[:, 0]), np.max(trajectory[:, 0]))
ax.set_ylim(np.min(trajectory[:, 1]), np.max(trajectory[:, 1]))
ax.set_zlim(np.min(trajectory[:, 2]), np.max(trajectory[:, 2]))
ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")
ax.set_zlabel("Z Axis")
ax.set_title("Lorenz Attractor with FM Sonification")

#Animation functions
def init():
    line.set_data([], [])
    line.set_3d_properties([])
    return line,

def update(frame):
    line.set_data(trajectory[:frame, 0], trajectory[:frame, 1])
    line.set_3d_properties(trajectory[:frame, 2])
    ax.view_init(elev=30, azim=0.3 * frame)
    return line,

#Animate (sync with dt)
ani = FuncAnimation(
    fig,
    update,
    frames=len(t_vals),
    init_func=init,
    blit=False,
    interval=dt * 1000  # Convert dt to milliseconds
)

plt.show()

