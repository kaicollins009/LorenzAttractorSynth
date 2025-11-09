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

x_table = NewTable(length=audio_duration); x_table.replace(x_vals.tolist())
y_table = NewTable(length=audio_duration); y_table.replace(y_vals.tolist())
z_table = NewTable(length=audio_duration); z_table.replace(z_vals.tolist())

lorenz_speed = Sig(1.0)
phasor = Phasor(freq=lorenz_speed / (audio_duration * sr * 100), mul=1).play()
x_ptr = Pointer(table=x_table, index=phasor * audio_duration * sr).play()
y_ptr = Pointer(table=y_table, index=phasor * audio_duration * sr).play()
z_ptr = Pointer(table=z_table, index=phasor * audio_duration * sr).play()

base_carrier_freq = Sig(80)
base_mod_freq = Sig(1)
base_mod_depth = Sig(5)

modulator = (
    LFO(freq=base_mod_freq, type=3, mul=(x_ptr - 0.5)) +
    LFO(freq=base_mod_freq, type=2, mul=(z_ptr - 0.5)) +
    LFO(freq=base_mod_freq, type=1, mul=(y_ptr - 0.5))
)
carrier = Sine(freq=base_carrier_freq)
modulated = carrier * (1 + (modulator * base_mod_depth))
modulated.out()

# --- Record for display ---
buffer = NewTable(length=0.05, chnls=1)
TableRec(modulated, table=buffer, fadetime=0.01).play()

# --- PyQt UI ---
class SynthUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lorenz FM Synth - PyQt")
        self.setGeometry(100, 100, 1000, 800)
        layout = QVBoxLayout()

        # --- Waveform Setup ---
        self.waveform_plot = pg.PlotWidget(title="Live Modulated Waveform")
        self.waveform_plot.setYRange(-1, 1)
        self.waveform_line = self.waveform_plot.plot(pen='c')
        layout.addWidget(self.waveform_plot)

        self.waveform_buffer_size = sr // 2  # 0.5 sec display
        self.waveform_buffer = np.zeros(self.waveform_buffer_size)

        # --- Sliders ---
        self.sliders = {}
        for name, sig, default, maxval in [
            ("Carrier Frequency", base_carrier_freq, 80, 500),
            ("Modulation Frequency", base_mod_freq, 1, 500),
            ("Modulation Depth", base_mod_depth, 5, 20),
            ("Lorenz Speed", lorenz_speed, 1.0, 10)
        ]:
            lbl = QLabel(f"{name}: {default}")
            sld = QSlider(Qt.Horizontal)
            sld.setMinimum(0)
            sld.setMaximum(int(maxval*100))
            sld.setValue(int(default*100))
            sld.valueChanged.connect(lambda val, sig=sig, lbl=lbl, name=name: self.on_slider(sig, lbl, name, val))
            layout.addWidget(lbl)
            layout.addWidget(sld)
            self.sliders[name] = (sld, lbl)

        self.setLayout(layout)

        # --- Update Timer ---
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_waveform)
        self.timer.start(30)

    def on_slider(self, sig, lbl, name, val):
        val_scaled = val / 100
        sig.setValue(val_scaled)
        lbl.setText(f"{name}: {val_scaled:.2f}")

    def update_waveform(self):
        new_samples = buffer.getTable()
        if new_samples:
            new_data = np.array(new_samples)
            if np.max(np.abs(new_data)) > 1e-6:
                new_data /= np.max(np.abs(new_data))
            num_new = len(new_data)
            self.waveform_buffer = np.roll(self.waveform_buffer, -num_new)
            self.waveform_buffer[-num_new:] = new_data
            self.waveform_line.setData(self.waveform_buffer)

# --- Run ---
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = SynthUI()
    ui.show()
    sys.exit(app.exec_())
