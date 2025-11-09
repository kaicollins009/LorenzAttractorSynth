import numpy as np
from scipy.integrate import odeint
from pyo import *
from dearpygui.dearpygui import *

# --- PYO Server Setup ---
s = Server().boot()
s.start()

# --- Constants ---
sr = 44100
audio_duration = 100
samples = sr * audio_duration

# --- Lorenz Simulation ---
def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    return [
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ]

lorenz_t = np.linspace(0, 200, sr * 200)
lorenz_traj = odeint(lorenz, [1, 1, 1], lorenz_t)

# Normalize and resample
norm = lambda a: (a - np.min(a)) / (np.max(a) - np.min(a))

def resample(data):
    return np.interp(np.linspace(0, 1, samples), np.linspace(0, 1, len(data)), norm(data))

x_vals = resample(lorenz_traj[:, 0])
y_vals = resample(lorenz_traj[:, 1])
z_vals = resample(lorenz_traj[:, 2])

# --- NewTables ---
x_table = NewTable(length=audio_duration)
y_table = NewTable(length=audio_duration)
z_table = NewTable(length=audio_duration)

x_table.replace(x_vals.tolist())
y_table.replace(y_vals.tolist())
z_table.replace(z_vals.tolist())

# --- Synth Parameters ---
base_carrier_freq = Sig(71)
base_mod_freq = Sig(0)
base_mod_depth = Sig(5)

# --- Playback index ---
metro = Metro(time=1.0 / sr).play()  # Fires once per sample
counter = Counter(metro, min=0, max=samples-1).play()
index_sig = Sig(counter, mul=1.0)
x_ptr = Pointer(table=x_table, index=index_sig).play()
y_ptr = Pointer(table=y_table, index=index_sig).play()
z_ptr = Pointer(table=z_table, index=index_sig).play()

# --- Modulator ---
modulator = (
    (LFO(freq=base_mod_freq + (y_ptr * 5), type=2) * 2) +
    (LFO(freq=base_mod_freq + (z_ptr * 3), type=2) * 2) +
    (LFO(freq=base_mod_freq, type=2) * (y_ptr * 2))
)

# --- Carrier and Output ---
carrier = Sine(freq=base_carrier_freq)
modulated = carrier #* (1 + (modulator * base_mod_depth))
modulated.out()

# --- Table for visualization ---
buffer = NewTable(length=0.5, chnls=1)
TableRec(modulated, table=buffer).play()

# --- GUI ---
create_context()
create_viewport(title='Lorenz FM Synth', width=1000, height=800)
setup_dearpygui()

with window(label="Controls", width=1000, height=800):
    add_text("Real-Time Lorenz FM Synthesis")
    add_slider_float(label="Carrier Frequency", default_value=71, min_value=0, max_value=500,
                     callback=lambda s, d: base_carrier_freq.setValue(d))
    add_slider_float(label="Modulation Frequency", default_value=0, min_value=0, max_value=500,
                     callback=lambda s, d: base_mod_freq.setValue(d))
    add_slider_float(label="Modulation Depth", default_value=5, min_value=0, max_value=20,
                     callback=lambda s, d: base_mod_depth.setValue(d))

    add_separator()
    add_text("Waveform View")
    add_button(label="Refresh Plot", callback=lambda: update_waveform())

    with plot(label="Waveform Plot", tag="Waveform Plot", height=300, width=900):
        add_plot_axis(mvXAxis, tag="x_axis")
        y_axis = add_plot_axis(mvYAxis, tag="y_axis")
        add_line_series([0], [0], label="Wave", tag="Wave", parent="y_axis")
    add_text("y_ptr value:", tag="y_val_label")
    add_text("z_ptr value:", tag="z_val_label")

# --- Plot Update ---
def update_waveform():
    a = np.array(buffer.getTable())
    if len(a) > 10:
        t = np.linspace(0, 1, len(a))
        a /= np.max(np.abs(a)) + 1e-10
        set_value("Wave", [t.tolist(), a.tolist()])
    # Get current values from pointers
    y_val = y_ptr.get()
    z_val = z_ptr.get()

    # Update GUI labels
    set_value("y_val_label", f"y_ptr value: {y_val:.4f}")
    set_value("z_val_label", f"z_ptr value: {z_val:.4f}")

set_frame_callback(1, update_waveform)

# --- Run ---
show_viewport()
start_dearpygui()
destroy_context()
s.stop()
