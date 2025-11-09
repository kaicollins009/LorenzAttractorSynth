import sys
import numpy as np
from scipy.integrate import odeint
from pyo import *
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QSlider
from PyQt5.QtCore import Qt, QTimer
import pyqtgraph as pg

# --- PYO Setup ---
s = Server().boot()
s.start()

sr = 44100
audio_duration = 500
desired_length = sr * audio_duration

# --- Lorenz Simulation ---
def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

t_vals = np.arange(0, 100, 1.0 / sr)
trajectory = odeint(lorenz, [1, 1, 1], t_vals)

def normalize(arr):
    return (arr - arr.min()) / (arr.max() - arr.min())

x = normalize(trajectory[:, 0])
y = normalize(trajectory[:, 1])
z = normalize(trajectory[:, 2])

s_idx = int(5 * sr)
e_idx = int(55 * sr)

def resample(data):
    section = data[s_idx:e_idx]
    return np.interp(
        np.linspace(0, 1, desired_length),
        np.linspace(0, 1, len(section)),
        section
    )

x_vals, y_vals, z_vals = resample(x), resample(y), resample(z)

x_table = DataTable(size=desired_length); x_table.replace(x_vals.tolist())
y_table = DataTable(size=desired_length); y_table.replace(y_vals.tolist())
z_table = DataTable(size=desired_length); z_table.replace(z_vals.tolist())

lorenz_speed = Sig(1.0)
phasor = Phasor(freq=lorenz_speed / (audio_duration * sr * 100), mul=1).play()
x_ptr = Pointer(table=x_table, index=phasor * audio_duration * sr).play()
y_ptr = Pointer(table=y_table, index=phasor * audio_duration * sr).play()
z_ptr = Pointer(table=z_table, index=phasor * audio_duration * sr).play()

base_carrier_freq = Sig(80)
base_mod_freq = Sig(1)
base_mod_depth = Sig(5)

lfo_x = LFO(freq=base_mod_freq, type=3, mul=(x_ptr - 0.5)).play()
lfo_z = LFO(freq=base_mod_freq, type=2, mul=(z_ptr - 0.5)).play()
lfo_y = LFO(freq=base_mod_freq, type=1, mul=(y_ptr - 0.5)).play()
modulator = lfo_x + lfo_z + lfo_y
carrier = Sine(freq=base_carrier_freq).play()
modulated = carrier * (1 + (modulator * base_mod_depth))
modulated.out()

# --- Simulated Waveform Functions ---
def simulate_lfo_wave(type_id, freq, sr=1024):
    t = np.linspace(0, 1, sr)
    if type_id == 1:
        return 2 * np.abs(2 * (t * freq - np.floor(t * freq + 0.5))) - 1
    elif type_id == 2:
        return np.sign(np.sin(2 * np.pi * freq * t))
    elif type_id == 3:
        return 2 * (t * freq % 1) - 1
    else:
        return np.sin(2 * np.pi * freq * t)

def simulate_sine_wave(freq, sr=1024):
    t = np.linspace(0, 1, sr)
    return np.sin(2 * np.pi * freq * t)

# --- PyQt UI ---
class SynthUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lorenz FM Synth - PyQt")
        self.setGeometry(100, 100, 1000, 1000)
        layout = QVBoxLayout()

        self.buffer_size = 1024
        self.buffers = {
            'modulated': np.zeros(self.buffer_size),
            'carrier': np.zeros(self.buffer_size),
            'lfo_x': np.zeros(self.buffer_size),
            'lfo_y': np.zeros(self.buffer_size),
            'lfo_z': np.zeros(self.buffer_size),
        }

        self.plots = {}
        self.lines = {}
        for key, title, color in [
            ('modulated', "Final Output Waveform", 'c'),
            ('carrier', "Carrier Waveform", 'y'),
            ('lfo_x', "LFO X (Saw)", 'r'),
            ('lfo_y', "LFO Y (Triangle)", 'g'),
            ('lfo_z', "LFO Z (Square)", 'b'),
        ]:
            plot = pg.PlotWidget(title=title)
            plot.setYRange(-1, 1)
            line = plot.plot(pen=color)
            layout.addWidget(plot)
            self.plots[key] = plot
            self.lines[key] = line

        for name, sig, default, maxval in [
            ("Carrier Frequency", base_carrier_freq, 80, 500),
            ("Modulation Frequency", base_mod_freq, 1, 500),
            ("Modulation Depth", base_mod_depth, 5, 20),
            ("Lorenz Speed", lorenz_speed, 1.0, 10)
        ]:
            lbl = QLabel(f"{name}: {default}")
            sld = QSlider(Qt.Horizontal)
            sld.setMinimum(0)
            sld.setMaximum(int(maxval * 100))
            sld.setValue(int(default * 100))
            sld.valueChanged.connect(lambda val, sig=sig, lbl=lbl, name=name: self.on_slider(sig, lbl, name, val))
            layout.addWidget(lbl)
            layout.addWidget(sld)

        self.setLayout(layout)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_waveform)
        self.timer.start(30)

    def on_slider(self, sig, lbl, name, val):
        val_scaled = val / 100
        sig.setValue(val_scaled)
        lbl.setText(f"{name}: {val_scaled:.2f}")

    def update_waveform(self):
        mod_freq = base_mod_freq.get()
        car_freq = base_carrier_freq.get()
        scale_x = x_ptr.get() - 0.5
        scale_y = y_ptr.get() - 0.5
        scale_z = z_ptr.get() - 0.5

        self.buffers['lfo_x'] = simulate_lfo_wave(3, mod_freq, self.buffer_size) * scale_x
        self.buffers['lfo_y'] = simulate_lfo_wave(1, mod_freq, self.buffer_size) * scale_y
        self.buffers['lfo_z'] = simulate_lfo_wave(2, mod_freq, self.buffer_size) * scale_z
        self.buffers['carrier'] = simulate_sine_wave(car_freq, self.buffer_size)

        new_val_mod = modulated.get()
        self.buffers['modulated'] = np.roll(self.buffers['modulated'], -1)
        self.buffers['modulated'][-1] = new_val_mod

        for key in self.buffers:
            self.lines[key].setData(self.buffers[key])

# --- Run ---
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = SynthUI()
    ui.show()
    sys.exit(app.exec_())
