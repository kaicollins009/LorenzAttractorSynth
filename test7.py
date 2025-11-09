import numpy as np
from scipy.integrate import odeint
from pyo import *
from dearpygui.dearpygui import *

# --- PYO Server Setup ---
s = Server().boot()
s.start()

# --- Audio & Lorenz Parameters ---
sr = 44100
audio_duration = 10
desired_length = sr * audio_duration

lorenz_sim_time = 100
sim_dt = 1.0 / sr
t_vals = np.arange(0, lorenz_sim_time, sim_dt)

# --- Lorenz Simulation ---
def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    return [
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ]

trajectory = odeint(lorenz, [1, 1, 1], t_vals)

def normalize(arr):
    return (arr - arr.min()) / (arr.max() - arr.min())

x = normalize(trajectory[:, 0])
y = normalize(trajectory[:, 1])
z = normalize(trajectory[:, 2])

# --- Extract & Resample ---
start_sec = 40
end_sec   = 60
s_idx = int(start_sec * sr)
e_idx = int(end_sec   * sr)

def resample_section(data):
    section = data[s_idx:e_idx]
    return np.interp(
        np.linspace(0, 1, desired_length),
        np.linspace(0, 1, len(section)),
        section
    )

x_res = resample_section(x)
y_res = resample_section(y)
z_res = resample_section(z)

# --- Load into DataTables ---
x_table = DataTable(size=desired_length, init=x_res.tolist())
y_table = DataTable(size=desired_length, init=y_res.tolist())
z_table = DataTable(size=desired_length, init=z_res.tolist())

# --- Table Readers (Lorenz scan) ---
rate     = Sig(1.0)        # Lorenz speed
x_reader = TableRead(x_table, freq=rate * sr, loop=True)
y_reader = TableRead(y_table, freq=rate * sr, loop=True)
z_reader = TableRead(z_table, freq=rate * sr, loop=True)

# --- Base Synth Parameters ---
base_carrier_freq = Sig(440)
base_mod_freq     = Sig(400)
base_mod_depth    = Sig(5)

# --- Modulators (triangle & square) at modulator frequency ---
triangle_wave = LFO(freq=base_mod_freq, type=3, mul=1)
square_wave   = LFO(freq=base_mod_freq, type=2, mul=1)

# --- Modulation Indices from Lorenz readers ---
mod_index_x = x_reader * 2
mod_index_z = z_reader * 2
mod_index_y = y_reader * 0.1

# --- Apply modulators to those indices ---
mod_x = triangle_wave * mod_index_x
mod_z = square_wave   * mod_index_z
mod_y = square_wave   * mod_index_y



# --- Total Modulator (matches offline code) ---
total_modulator = (mod_z + mod_x + mod_y)

# --- Carrier oscillator ---
carrier = Sine(freq=base_carrier_freq)

# --- Phase/Amplitude modulation ---
modulated = carrier * (1 + total_modulator)
modulated.out()

# --- Capture for waveform plot ---
buffer   = NewTable(length=0.05, chnls=1)
recorder = TableRec(modulated, table=buffer, fadetime=0.01).play()

# --- DearPyGui GUI Setup ---
create_context()
create_viewport(title='Lorenz FM Synth (TableRead Version)', width=1000, height=800)
setup_dearpygui()

with window(label="Controls", width=1000, height=800):
    add_text("Lorenz-driven FM synthesis (triangle/square modulators)")

    add_slider_float(label="Base Carrier Frequency", default_value=440, min_value=50, max_value=2000,
                     callback=lambda s,d: base_carrier_freq.setValue(d))
    add_slider_float(label="Base Modulation Frequency", default_value=400, min_value=10, max_value=5000,
                     callback=lambda s,d: base_mod_freq.setValue(d))
    add_slider_float(label="Base Modulation Depth", default_value=5, min_value=0.1, max_value=20.0,
                     callback=lambda s,d: base_mod_depth.setValue(d))
    add_slider_float(label="Lorenz Speed", default_value=1.0, min_value=0.1, max_value=5.0,
                     callback=lambda s,d: rate.setValue(d))

    add_separator()
    add_text("Waveform View")
    
    with plot(label="Waveform Plot", tag="Waveform Plot", height=300, width=900):
        add_plot_axis(mvXAxis, tag="x_axis")
        y_axis = add_plot_axis(mvYAxis, tag="y_axis")
        add_line_series([0], [0], label="Wave", tag="Wave", parent="y_axis")

# --- Update waveform plot ---
def update_waveform():
    samples = buffer.getTable()
    if samples:
        n = len(samples)
        t = np.linspace(0, 1, n)
        a = np.array(samples)
        a /= (np.max(np.abs(a)) + 1e-10)
        try:
            set_value("Wave", [t.tolist(), a.tolist()])
        except:
            pass

set_frame_callback(1, update_waveform)

# --- Launch ---
show_viewport()
start_dearpygui()
destroy_context()
s.stop()
