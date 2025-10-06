# -*- coding: utf-8 -*-
"""
Dieses Skript simuliert ein invertiertes Pendel, dessen Wagen (Schlitten)
einer komplexen, orts- und geschwindigkeitsabhängigen Reibung unterliegt.

Ziel ist es, diese unbekannte Reibungsfunktion mithilfe eines neuronalen Netzes (NN)
zu erlernen.

Ablauf:
1.  **Konfiguration & Parameter**: Definition der System- und Reibungsparameter.
2.  **Modell & Datengenerierung**: Simulation des "Ground Truth"-Systems zur Erzeugung von Trajektorien.
3.  **Neuronales Netz & Training**: Aufbau und Training des NN zur Approximation der Schlittenreibung.
4.  **Validierung & Vergleich**:
    a. Vergleich der Systemtrajektorien (Ground Truth vs. Hybrides Modell).
    b. Visueller Vergleich der wahren und der vom NN gelernten Reibungs-Kennfläche.
"""

# =============================================================================
# 1. Importe und globale Konfiguration
# =============================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from tqdm import tqdm

# Prüfen, ob eine GPU verfügbar ist und das entsprechende Device auswählen
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Verwende folgendes Gerät: {DEVICE}")


# =============================================================================
# 2. Systemparameter und physikalisches Modell
# =============================================================================

# --- Physikalische Konstanten des Systems ---
M = 16.5        # Wagenmasse [kg]
m = 1.2491      # Pendelmasse [kg]
l = 0.562       # Pendellänge bis Schwerpunkt [m]
Jp = 0.014623   # Trägheitsmoment des Pendels [kg m^2]
g = 9.81        # Erdbeschleunigung [m/s^2]

# --- Reibungsparameter (Ground Truth) ---
# Pendel (einfaches Modell, wird als bekannt angenommen)
Mp_c = 0.15
dphi_v = 7.68e-3

# Wagen/Schlitten (komplexes Stribeck-Modell, dieses soll gelernt werden)
F_c = 10.0      # Coulomb-Reibung [N]
F_s = 15.0      # Maximale Haftreibung (static friction) [N]
v_s = 0.2       # Stribeck-Geschwindigkeit [m/s]
f = 4.0         # Viskoser Reibungskoeffizient [Ns/m]
A = 0.1         # Amplitude der Ortsabhängigkeit
lam = 2.0       # Wellenlänge der Ortsabhängigkeit [m]

def analytical_friction_pendulum(dphi):
    """Berechnet das bekannte Reibungsmoment Mr am Pendel."""
    return Mp_c * np.tanh(dphi / 0.01) + dphi_v * dphi

def analytical_friction_cart(x, dx):
    """
    Berechnet die komplexe "Ground Truth"-Reibungskraft Fr am Wagen.
    Diese Funktion ist dem NN unbekannt und dient nur zur Datengenerierung und zum Vergleich.
    """
    # Geschwindigkeitsabhängiger Teil (Stribeck-Effekt)
    F_stribeck = (F_c + (F_s - F_c) * np.exp(-(np.abs(dx) / v_s)**2)) * np.tanh(dx / 0.01) + f * dx
    # Ortsabhängiger Faktor
    pos_factor = 1 + A * np.sin(2 * np.pi * x / lam)
    return F_stribeck * pos_factor

def inverted_pendulum_dynamics(t, z, Fin, friction_model_cart):
    """
    Differentialgleichungen des Systems.
    Kann mit verschiedenen Reibungsmodellen für den Wagen aufgerufen werden.

    Args:
        t (float): Zeit.
        z (list): Zustandsvektor [x, dx, phi, dphi].
        Fin (float): Eingangskraft auf den Wagen.
        friction_model_cart (callable): Funktion zur Berechnung der Wagen-Reibungskraft.

    Returns:
        list: Ableitungen des Zustandsvektors [dx, ddx, dphi, ddphi].
    """
    x, dx, phi, dphi = z
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)

    # Reibungskräfte berechnen
    Mr = analytical_friction_pendulum(dphi) # Pendelreibung ist bekannt
    Fr = friction_model_cart(x, dx)         # Wagenreibung wird durch übergebenes Modell bestimmt

    # Systemgleichungen
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp
    numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                   (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
    ddx = numerator_x / denominator

    numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                     (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
    ddphi = numerator_phi / denominator

    return [dx, ddx, dphi, ddphi]

# Wrapper-Funktion für das "Ground Truth"-Modell
def ground_truth_model(t, z, Fin):
    return inverted_pendulum_dynamics(t, z, Fin, analytical_friction_cart)


# =============================================================================
# 3. Generierung der Trainingsdaten
# =============================================================================

# --- Simulationsparameter ---
T_END = 10.0
DT = 0.01
N_TRAJ = 25

# --- Daten-Container ---
states_list = []
accelerations_list = []

print("Generiere Trainingsdaten...")
for _ in tqdm(range(N_TRAJ)):
    # Start in der unteren Ruhelage mit zufälliger Eingangskraft
    z0 = [0, 0, np.pi, 0]
    Fin = np.random.uniform(15, 20)

    # Simulation durchführen
    sol = solve_ivp(
        ground_truth_model,
        (0, T_END),
        z0,
        t_eval=np.arange(0, T_END, DT),
        method='RK45',
        args=(Fin,)
    )

    # Datenpunkte sammeln
    for i in range(sol.y.shape[1]):
        current_state = sol.y[:, i]
        states_list.append(np.append(current_state, Fin))
        
        _, ddx, _, ddphi = ground_truth_model(sol.t[i], current_state, Fin)
        accelerations_list.append([ddx, ddphi])

inputs_np = np.array(states_list)
accelerations_np = np.array(accelerations_list)

print(f"\nAnzahl der generierten Trainingsbeispiele: {len(inputs_np)}")


# =============================================================================
# 4. Neuronales Netz und PyTorch-Dynamikmodell
# =============================================================================

# --- Hyperparameter für das Training ---
BATCH_SIZE = 100
HIDDEN_SIZE = 100
EPOCHS = 10
LEARNING_RATE = 1e-3
TRAIN_RATIO = 0.8

class FrictionCartNet(nn.Module):
    """NN zur Approximation der Reibungskraft Fr des Wagens."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, HIDDEN_SIZE),  # Input: x, dx
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, 1)   # Output: Fr
        )

    def forward(self, x_dx):
        return self.net(x_dx).squeeze(-1)

friction_nn = FrictionCartNet().to(DEVICE)

def hybrid_dynamics_pytorch(z, Fin, nn_model):
    """
    Dynamikmodell in PyTorch, das das NN für die Wagenreibung verwendet.
    Wird für die Loss-Berechnung im Training benötigt.
    """
    x, dx, phi, dphi = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
    sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

    # Reibung berechnen
    Mr = torch.tensor(analytical_friction_pendulum(dphi.cpu().numpy()), device=DEVICE)
    nn_input = torch.stack([x, dx], dim=1)  # Input für das NN ist [x, dx]
    Fr = nn_model(nn_input)

    # Systemgleichungen in PyTorch
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp
    numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                   (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
    ddx = numerator_x / denominator

    numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                     (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
    ddphi = numerator_phi / denominator

    return torch.stack([dx, ddx, dphi, ddphi], dim=1)


# =============================================================================
# 5. Training des Neuronalen Netzes
# =============================================================================

# --- Datenvorbereitung ---
inputs_tensor = torch.tensor(inputs_np, dtype=torch.float32)
acc_tensor = torch.tensor(accelerations_np, dtype=torch.float32)

states_tensor = inputs_tensor[:, :4]
fin_tensor = inputs_tensor[:, 4]

dataset = TensorDataset(states_tensor, fin_tensor, acc_tensor)
train_size = int(TRAIN_RATIO * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# --- Optimierer und Loss-Funktion ---
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(friction_nn.parameters(), lr=LEARNING_RATE)

# --- Trainingsschleife ---
train_losses, val_losses = [], []
print("\nStarte Training des NN...")
for epoch in range(EPOCHS):
    friction_nn.train()
    running_loss = 0.0
    for xb, fb, ab_true in train_loader:
        xb, fb, ab_true = xb.to(DEVICE), fb.to(DEVICE), ab_true.to(DEVICE)

        optimizer.zero_grad()
        dzdt_pred = hybrid_dynamics_pytorch(xb, fb, friction_nn)
        accel_pred = dzdt_pred[:, [1, 3]]
        
        # Loss wird auf die Wagen-Beschleunigung berechnet, da das NN dort wirkt
        loss = criterion(accel_pred[:, 0], ab_true[:, 0])

        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    train_losses.append(running_loss / len(train_loader))

    # Validierung
    friction_nn.eval()
    running_loss = 0.0
    with torch.no_grad():
        for xb, fb, ab_true in val_loader:
            xb, fb, ab_true = xb.to(DEVICE), fb.to(DEVICE), ab_true.to(DEVICE)
            dzdt_pred = hybrid_dynamics_pytorch(xb, fb, friction_nn)
            accel_pred = dzdt_pred[:, [1, 3]]
            loss = criterion(accel_pred[:, 0], ab_true[:, 0])
            running_loss += loss.item()
    val_losses.append(running_loss / len(val_loader))

    if (epoch + 1) % 20 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_losses[-1]:.8f} | Val Loss: {val_losses[-1]:.8f}")

# --- Plot der Trainingsverluste ---
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label="Trainingsverlust")
plt.plot(val_losses, label="Validierungsverlust", linestyle='--')
plt.xlabel("Epoche")
plt.ylabel("MSE Loss (log-Skala)")
plt.yscale("log")
plt.title("Trainings- und Validierungsverlust")
plt.legend()
plt.grid(True)
plt.show()


# =============================================================================
# 6. Validierung und Vergleich
# =============================================================================

def nn_friction_model_wrapper(x, dx):
    """Wrapper, um das NN in der SciPy-Simulation zu nutzen."""
    friction_nn.eval()
    nn_input = torch.tensor([[x, dx]], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        fr_pred = friction_nn(nn_input).cpu().item()
    return fr_pred

def hybrid_model_simulation(t, z, Fin):
    """Wrapper für die Simulation mit dem hybriden Modell."""
    return inverted_pendulum_dynamics(t, z, Fin, nn_friction_model_wrapper)

# --- Simulationsparameter für den Vergleich ---
t_eval = np.arange(0, T_END, DT)
z0_val = [0, 0, 2.9, 0]  # Neue Startbedingung
Fin_val = 17             # Neue Kraft

print("\nStarte Vergleichssimulationen...")
sol_truth = solve_ivp(ground_truth_model, (0, T_END), z0_val, t_eval=t_eval, args=(Fin_val,))
sol_hybrid = solve_ivp(hybrid_model_simulation, (0, T_END), z0_val, t_eval=t_eval, args=(Fin_val,))
print("Simulationen abgeschlossen.")

# --- 1. Vergleich der Trajektorien ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
labels = ["Position x", "Geschwindigkeit dx", "Winkel phi", "Winkelgeschw. dphi"]
for i, ax in enumerate(axes.flatten()):
    ax.plot(sol_truth.t, sol_truth.y[i], 'r-', label='Ground Truth')
    ax.plot(sol_hybrid.t, sol_hybrid.y[i], 'b--', label='Hybridmodell (NN)')
    ax.set_ylabel(labels[i])
    ax.grid(True)
    ax.legend()
axes[1,0].set_xlabel("Zeit [s]")
axes[1,1].set_xlabel("Zeit [s]")
fig.suptitle("Vergleich der Trajektorien: Ground Truth vs. Hybrides Modell", fontsize=16)
fig.tight_layout()
plt.show()

# --- 2. Vergleich der Reibungs-Kennfläche ---
x_range = np.linspace(sol_truth.y[0].min(), sol_truth.y[0].max(), 100)
dx_range = np.linspace(sol_truth.y[1].min(), sol_truth.y[1].max(), 100)
X_grid, DX_grid = np.meshgrid(x_range, dx_range)

# Berechnungen für die Heatmaps
Fr_true_surface = analytical_friction_cart(X_grid, DX_grid)
Fr_pred_surface = np.array([nn_friction_model_wrapper(x, dx) for x, dx in zip(X_grid.flatten(), DX_grid.flatten())]).reshape(X_grid.shape)
error_surface = Fr_true_surface - Fr_pred_surface

# Skalierung für die Farbbalken
vmin = min(Fr_true_surface.min(), Fr_pred_surface.min())
vmax = max(Fr_true_surface.max(), Fr_pred_surface.max())
v_err = np.max(np.abs(error_surface))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# Ground Truth
im1 = axes[0].contourf(X_grid, DX_grid, Fr_true_surface, levels=100, cmap="viridis", vmin=vmin, vmax=vmax)
axes[0].set_title("Wahre Reibungskraft (Ground Truth)")
fig.colorbar(im1, ax=axes[0], label='Reibungskraft Fr [N]')

# NN Vorhersage
im2 = axes[1].contourf(X_grid, DX_grid, Fr_pred_surface, levels=100, cmap="viridis", vmin=vmin, vmax=vmax)
axes[1].set_title("Gelernte Reibungskraft (NN)")
fig.colorbar(im2, ax=axes[1], label='Reibungskraft Fr [N]')

# Fehler
im3 = axes[2].contourf(X_grid, DX_grid, error_surface, levels=100, cmap="seismic", vmin=-v_err, vmax=v_err)
axes[2].set_title("Fehler (Wahrheit - Vorhersage)")
fig.colorbar(im3, ax=axes[2], label='Fehler in Fr [N]')

for ax in axes:
    ax.set_xlabel("Position x [m]")
    ax.set_ylabel("Geschwindigkeit dx [m/s]")
    # Trajektorie als Orientierung einzeichnen
    ax.plot(sol_truth.y[0], sol_truth.y[1], color="white", linewidth=1.5, alpha=0.8)

fig.suptitle("Vergleich der Reibungs-Kennflächen", fontsize=16)
plt.tight_layout()
plt.show()