import numpy as np
from scipy.integrate import odeint
from pyo import *
from dearpygui.dearpygui import *

# --- PYO Server Setup ---
s = Server().boot()
s.start()

# --- Audio & Lorenz Parameters ---
sr = 44100
audio_duration = 500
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
start_sec = 5
end_sec   = 55
s_idx = int(start_sec * sr)
e_idx = int(end_sec   * sr)

def resample_section(data):
    section = data[s_idx:e_idx]
    return np.interp(
        np.linspace(0, 1, desired_length),
        np.linspace(0, 1, len(section)),
        section
    )

x_vals = resample_section(x)
y_vals = resample_section(y)
z_vals = resample_section(z)

# --- Load into NewTables ---
x_table = NewTable(length=audio_duration)
y_table = NewTable(length=audio_duration)
z_table = NewTable(length=audio_duration)

x_table.replace(x_vals.tolist())
y_table.replace(y_vals.tolist())
z_table.replace(z_vals.tolist())

# --- Index pointer ---
lorenz_speed = Sig(1.0)  # Default speed
phasor = Phasor(freq=lorenz_speed / (audio_duration*sr*100), mul=1).play()
x_ptr = Pointer(table=x_table, index=phasor*audio_duration*sr).play()
y_ptr = Pointer(table=y_table, index=phasor*audio_duration*sr).play()
z_ptr = Pointer(table=z_table, index=phasor*audio_duration*sr).play()

# --- Base Synth Parameters ---
base_carrier_freq = Sig(80)
base_mod_freq     = Sig(0)
base_mod_depth    = Sig(5)

(x_ptr * 0.001).out(chnl=0)
(y_ptr * 0.001).out(chnl=1)
(z_ptr * 0.001).out(chnl=1)


modulator = (
    (LFO(freq=base_mod_freq, type=3, mul = (x_ptr - 0.5))) +
    (LFO(freq=base_mod_freq, type=2, mul = (z_ptr - 0.5))) +
    (LFO(freq=base_mod_freq, type=1, mul = (y_ptr - 0.5)))
)

carrier = Sine(freq=base_carrier_freq)
modulated = carrier * (1 + (modulator * base_mod_depth))
modulated.out()


# --- Capture for waveform plot ---
buffer   = NewTable(length=0.05, chnls=1)
recorder = TableRec(modulated, table=buffer, fadetime=0.01).play()

# --- DearPyGui GUI Setup ---
create_context()
create_viewport(title='Lorenz FM Synth (NewTable Version)', width=1000, height=800)
setup_dearpygui()

with window(label="Controls", width=1000, height=800):
    add_text("Lorenz-driven FM synthesis (triangle/square modulators)")

    add_slider_float(label="Base Carrier Frequency", default_value=80, min_value=0, max_value=500,
                     callback=lambda s,d: base_carrier_freq.setValue(d))
    add_slider_float(label="Base Modulation Frequency", default_value=0, min_value=0, max_value=500,
                     callback=lambda s,d: base_mod_freq.setValue(d))
    add_slider_float(label="Base Modulation Depth", default_value=5, min_value=0.1, max_value=20.0,
                     callback=lambda s,d: base_mod_depth.setValue(d))
    add_slider_float(label="Lorenz Speed", default_value=1.0, min_value=0, max_value=10,
                 callback=lambda s,d: lorenz_speed.setValue(d))

    add_separator()
    add_text("Waveform View")
    add_button(label="Refresh Plot", callback=lambda: update_waveform())
    with plot(label="Waveform Plot", tag="Waveform Plot", height=300, width=900):
        add_plot_axis(mvXAxis, tag="x_axis")
        y_axis = add_plot_axis(mvYAxis, tag="y_axis")
        add_line_series([0], [0], label="Wave", tag="Wave", parent="y_axis")
    add_text("y_ptr value:", tag="y_val_label")
    add_text("z_ptr value:", tag="z_val_label")
    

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
    # Get current values from pointers
    y_val = z_ptr.get()
    z_val = phasor.get()

    # Update GUI labels
    set_value("y_val_label", f"y_ptr value: {y_val:.4f}")
    set_value("z_val_label", f"z_ptr value: {z_val:.4f}")


set_frame_callback(1, update_waveform)

# --- Launch ---
show_viewport()
print("My name is Kai Collins and I love playing Fortnite")
start_dearpygui()
destroy_context()
s.stop()