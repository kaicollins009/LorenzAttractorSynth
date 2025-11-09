import sys
import numpy as np
from scipy.integrate import odeint
from pyo import *
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QSlider, QComboBox
from PyQt5.QtCore import Qt, QTimer
import pyqtgraph as pg
import pyo

# --- Audio Setup ---
s = Server().boot()
s.start()

sr = 44100
audio_duration = 500
desired_length = sr * audio_duration

# --- Attractors ---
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

# --- FM Voice ---
class FMVoice:
    def __init__(self, freq, carrier_base, mod_depth, mod_mult, x_ptr, y_ptr, z_ptr):
        mod_freq = carrier_base * mod_mult
        self.lfo_x = LFO(freq=mod_freq, type=3, mul=(x_ptr - 0.5)).play()
        self.lfo_y = LFO(freq=mod_freq, type=1, mul=(y_ptr - 0.5)).play()
        self.lfo_z = LFO(freq=mod_freq, type=2, mul=(z_ptr - 0.5)).play()
        mod = self.lfo_x + self.lfo_y + self.lfo_z
        self.car = Sine(freq=freq).play()
        self.modulated = self.car * (1 + (mod * mod_depth))
        self.modulated.out()

    def stop(self):
        self.lfo_x.stop()
        self.lfo_y.stop()
        self.lfo_z.stop()
        self.car.stop()
        self.modulated.stop()

# --- Synth UI ---
class SynthUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chaotic FM Synth - MIDI")
        layout = QVBoxLayout()
        self.setLayout(layout)

        self.voices = {}

        self.base_carrier_freq = Sig(80)
        self.base_mod_depth = Sig(5)
        self.lorenz_speed = Sig(1.0)
        self.multiplier = 1

        self.selector = QComboBox()
        self.selector.addItems(attractors.keys())
        self.selector.currentTextChanged.connect(self.update_attractor)
        layout.addWidget(QLabel("Choose Attractor:"))
        layout.addWidget(self.selector)

        for name, sig, default, maxval in [
            ("Carrier Frequency", self.base_carrier_freq, 80, 500),
            ("Modulation Depth", self.base_mod_depth, 5, 20),
            ("Lorenz Speed", self.lorenz_speed, 1.0, 10)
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

        self.init_audio()
        self.update_attractor()

        self.timer = QTimer()
        self.timer.timeout.connect(lambda: None)
        self.timer.start(30)

        try:
            self.setMidiInputDevice(2)
            self.setMidiOutputDevice(4)
            self.midi = MidiListener(self.midi_callback)
        except Exception as e:
            print("⚠️ MIDI setup failed:", e)
            self.midi = None
        self.midi.start()

    def init_audio(self):
        self.x_table = DataTable(size=desired_length)
        self.y_table = DataTable(size=desired_length)
        self.z_table = DataTable(size=desired_length)

        self.phasor = Phasor(freq=self.lorenz_speed / (audio_duration * sr * 100), mul=1).play()
        self.x_ptr = Pointer(table=self.x_table, index=self.phasor * audio_duration * sr).play()
        self.y_ptr = Pointer(table=self.y_table, index=self.phasor * audio_duration * sr).play()
        self.z_ptr = Pointer(table=self.z_table, index=self.phasor * audio_duration * sr).play()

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

    def update_attractor(self):
        name = self.selector.currentText()
        func, initial = attractors[name]
        x, y, z = self.simulate_attractor(func, initial)
        self.x_table.replace(self.resample(x).tolist())
        self.y_table.replace(self.resample(y).tolist())
        self.z_table.replace(self.resample(z).tolist())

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
        pass  # The LFOs in each FMVoice compute mod_freq on instantiation

    def midi_callback(self, status, data1, data2):
        if status == 144 and data2 > 0:
            freq = self.base_carrier_freq.get() * (2 ** ((data1 - 69) / 12))
            voice = FMVoice(
                freq,
                self.base_carrier_freq.get(),
                self.base_mod_depth.get(),
                self.multiplier,
                self.x_ptr, self.y_ptr, self.z_ptr
            )
            self.voices[data1] = voice
        elif status in [128, 144] and data2 == 0:
            voice = self.voices.pop(data1, None)
            if voice:
                voice.stop()

# --- Run ---
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = SynthUI()
    ui.show()
    sys.exit(app.exec_())

