import numpy as np
from scipy.integrate import odeint
from PyQt5.QtWidgets import QApplication, QGridLayout, QWidget
from pyqtgraph.opengl import GLViewWidget, GLLinePlotItem
import pyqtgraph as pg

# Simulation constants
sr = 44100
sim_duration = 100
scale = 100

# Attractor definitions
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

def simulate(func, initial):
    t_vals = np.linspace(0, sim_duration, int(sim_duration * sr))
    traj = odeint(func, initial, t_vals)
    # Normalize and scale
    x = (traj[:, 0] - np.min(traj[:, 0])) / np.ptp(traj[:, 0])
    y = (traj[:, 1] - np.min(traj[:, 1])) / np.ptp(traj[:, 1])
    z = (traj[:, 2] - np.min(traj[:, 2])) / np.ptp(traj[:, 2])
    return np.column_stack([(x - 0.5) * scale, (y - 0.5) * scale, (z - 0.5) * scale])

# PyQt app and layout
app = QApplication([])
window = QWidget()
layout = QGridLayout()
window.setLayout(layout)

# Generate one GLViewWidget per attractor
for i, (name, (func, initial)) in enumerate(attractors.items()):
    view = GLViewWidget()
    view.setCameraPosition(distance=150, elevation=20, azimuth=45)
    view.setMinimumSize(300, 300)

    points = simulate(func, initial)
    plot = GLLinePlotItem(pos=points, color=(1, 1, 1, 1), width=2, antialias=True, mode='line_strip')
    view.addItem(plot)
    view.opts['center'] = pg.Vector(0, 0, 0)

    layout.addWidget(view, i // 2, i % 2)

window.setWindowTitle("All Chaotic Attractors")
window.resize(800, 800)
window.show()
app.exec_()

