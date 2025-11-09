import sys
import numpy as np
from scipy.integrate import odeint
from pyo import *
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QSlider, QComboBox
from PyQt5.QtCore import Qt, QTimer
import pyqtgraph as pg

# --- PYO Setup ---
s = Server().boot()
s.start()

sr = 44100
audio_duration = 500
desired_length = sr * audio_duration

# --- Attractor Definitions ---
def lorenz(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

def rossler(state, t, a=0.2, b=0.2, c=5.7):
    x, y, z = state
    return [-y - z, x + a * y, b + z * (x - c)]

def thomas(state, t, b=0.208186):
    x, y, z = state
    return [np.sin(y) - b * x, np.sin(z) - b * y, np.sin(x) - b * z]

def chen(state, t, a=35, c=28, b=3):
    x, y, z = state
    return [a*(y - x), (c - a)*x - x*z + c*y, x*y - b*z]

def halvorsen(state, t, a=1.4):
    x, y, z = state
    return [-a * x - 4 * y - 4 * z - y**2, -a * y - 4 * z - 4 * x - z**2, -a * z - 4 * x - 4 * y - x**2]

attractors = {
    "Lorenz": (lorenz, [1.0, 1.0, 1.0]),
    "Rossler": (rossler, [1.0, 1.0, 1.0]),
    "Thomas": (thomas, [0.1, 0.1, 0.1]),
    "Chen": (chen, [1.0, 1.0, 1.0]),
    "Halvorsen": (halvorsen, [1.0, 0.0, 0.0])
}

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
        self.setWindowTitle("Chaotic FM Synth - PyQt")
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

        self.selector = QComboBox()
        self.selector.addItems(attractors.keys())
        self.selector.currentTextChanged.connect(self.update_attractor)
        layout.addWidget(QLabel("Choose Attractor:"))
        layout.addWidget(self.selector)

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
            plot.setXRange(0, 500)
            plot.setYRange(-1, 1)
            line = plot.plot(pen=color)
            layout.addWidget(plot)
            self.plots[key] = plot
            self.lines[key] = line

        self.base_carrier_freq = Sig(80)
        self.base_mod_freq = Sig(80)  # dynamically set as multiplier * carrier
        self.base_mod_depth = Sig(5)
        self.lorenz_speed = Sig(1.0)

        self.multiplier = 1

        for name, sig, default, maxval in [
            ("Carrier Frequency", self.base_carrier_freq, 80, 500),
            ("Modulation Depth", self.base_mod_depth, 5, 20),
            ("Attractor Speed", self.lorenz_speed, 1.0, 10)
        ]:
            lbl = QLabel(f"{name}: {default}")
            sld = QSlider(Qt.Horizontal)
            sld.setMinimum(0)
            sld.setMaximum(int(maxval * 100))
            sld.setValue(int(default * 100))
            sld.valueChanged.connect(lambda val, sig=sig, lbl=lbl, name=name: self.on_slider(sig, lbl, name, val))
            layout.addWidget(lbl)
            layout.addWidget(sld)

        self.mod_lbl = QLabel("Modulation Frequency Multiplier: 1x")
        self.mod_combo = QComboBox()
        self.mod_combo.addItems(["1x", "2x", "3x", "4x", "5x", "6x"])
        self.mod_combo.currentIndexChanged.connect(self.on_multiplier_changed)
        layout.addWidget(self.mod_lbl)
        layout.addWidget(self.mod_combo)

        self.setLayout(layout)
        self.init_audio()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_waveform)
        self.timer.start(30)

    def simulate_attractor(self, func, initial):
        t_vals = np.arange(0, 100, 1.0 / sr)
        trajectory = odeint(func, initial, t_vals)
        x = (trajectory[:, 0] - np.min(trajectory[:, 0])) / np.ptp(trajectory[:, 0])
        y = (trajectory[:, 1] - np.min(trajectory[:, 1])) / np.ptp(trajectory[:, 1])
        z = (trajectory[:, 2] - np.min(trajectory[:, 2])) / np.ptp(trajectory[:, 2])
        return x, y, z

    def resample(self, data):
        s_idx = int(5 * sr)
        e_idx = int(55 * sr)
        section = data[s_idx:e_idx]
        return np.interp(
            np.linspace(0, 1, desired_length),
            np.linspace(0, 1, len(section)),
            section
        )

    def init_audio(self):
        self.x_table = DataTable(size=desired_length)
        self.y_table = DataTable(size=desired_length)
        self.z_table = DataTable(size=desired_length)

        self.phasor = Phasor(freq=self.lorenz_speed / (audio_duration * sr * 100), mul=1).play()
        self.x_ptr = Pointer(table=self.x_table, index=self.phasor * audio_duration * sr).play()
        self.y_ptr = Pointer(table=self.y_table, index=self.phasor * audio_duration * sr).play()
        self.z_ptr = Pointer(table=self.z_table, index=self.phasor * audio_duration * sr).play()

        self.lfo_x = LFO(freq=self.base_mod_freq, type=3, mul=(self.x_ptr - 0.5)).play()
        self.lfo_y = LFO(freq=self.base_mod_freq, type=1, mul=(self.y_ptr - 0.5)).play()
        self.lfo_z = LFO(freq=self.base_mod_freq, type=2, mul=(self.z_ptr - 0.5)).play()

        modulator = self.lfo_x + self.lfo_z + self.lfo_y
        self.carrier = Sine(freq=self.base_carrier_freq).play()
        self.modulated = self.carrier * (1 + (modulator * self.base_mod_depth))
        self.modulated.out()

        self.update_attractor()

    def update_attractor(self):
        name = self.selector.currentText()
        func, initial = attractors[name]
        x, y, z = self.simulate_attractor(func, initial)
        x_vals = self.resample(x)
        y_vals = self.resample(y)
        z_vals = self.resample(z)
        self.x_table.replace(x_vals.tolist())
        self.y_table.replace(y_vals.tolist())
        self.z_table.replace(z_vals.tolist())

    def on_slider(self, sig, lbl, name, val):
        val_scaled = val / 100
        sig.setValue(val_scaled)
        lbl.setText(f"{name}: {val_scaled:.2f}")
        if name == "Carrier Frequency":
            self.update_mod_freq()

    def on_multiplier_changed(self, index):
        self.multiplier = index + 1
        self.mod_lbl.setText(f"Modulation Frequency Multiplier: {self.multiplier}x")
        self.update_mod_freq()

    def update_mod_freq(self):
        mod_freq = self.base_carrier_freq.get() * self.multiplier
        self.base_mod_freq.setValue(mod_freq)

    def update_waveform(self):
        mod_freq = self.base_mod_freq.get()
        car_freq = self.base_carrier_freq.get()
        scale_x = self.x_ptr.get() - 0.5
        scale_y = self.y_ptr.get() - 0.5
        scale_z = self.z_ptr.get() - 0.5

        self.buffers['lfo_x'] = simulate_lfo_wave(3, mod_freq, self.buffer_size) * scale_x
        self.buffers['lfo_y'] = simulate_lfo_wave(1, mod_freq, self.buffer_size) * scale_y
        self.buffers['lfo_z'] = simulate_lfo_wave(2, mod_freq, self.buffer_size) * scale_z
        self.buffers['carrier'] = simulate_sine_wave(car_freq, self.buffer_size)

        new_val_mod = self.modulated.get()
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
