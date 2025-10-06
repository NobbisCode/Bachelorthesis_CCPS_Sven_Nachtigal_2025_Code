# -*- coding: utf-8 -*-
"""
Dieses Skript simuliert ein invertiertes Pendel auf einem Wagen,
generiert daraus Trainingsdaten und trainiert ein neuronales Netz (NN),
um das Reibungsmoment im Gelenk des Pendels zu modellieren.
Anschließend wird die Performanz des hybriden Modells (analytische Gleichungen + NN)
mit dem "Ground Truth"-Modell verglichen.

Ablauf:
1.  **Konfiguration & Parameter**: Definition der Systemparameter und Simulations-Einstellungen.
2.  **Modell & Datengenerierung**: Simulation des Systems zur Erzeugung von Trajektorien.
3.  **Visualisierung der Rohdaten**: Darstellung der generierten Trajektorien.
4.  **Neuronales Netz & Training**: Aufbau, Training und Validierung des NN zur Reibungsapproximation.
5.  **Validierung & Vergleich**: Gegenüberstellung der Simulationsergebnisse des hybriden Modells
    und des Ground-Truth-Modells zur Bewertung der Genauigkeit des NN.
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
Fx_c = 13.43      # Coulomb-Reibungskoeffizient für den Wagen [N]
dx_v = 17.0       # Viskose Reibung für den Wagen [Ns/m]
Mp_c = 0.15       # Coulomb-Reibungskoeffizient für das Pendel [Nm]
dphi_v = 7.68e-3  # Viskose Reibung für das Pendel [Nms/rad]

def analytical_friction_cart(dx):
    """Berechnet die Reibungskraft Fr am Wagen."""
    # Stribeck-Modell: Kombination aus Coulomb-Reibung und viskoser Reibung
    return Fx_c * np.tanh(dx / 0.01) + dx_v * dx

def analytical_friction_pendulum(dphi):
    """Berechnet das Reibungsmoment Mr am Pendel."""
    # Stribeck-Modell: Kombination aus Coulomb-Reibung und viskoser Reibung
    return Mp_c * np.tanh(dphi / 0.01) + dphi_v * dphi

def inverted_pendulum_dynamics(t, z, Fin, friction_model_pendulum):
    """
    Differentialgleichungen des invertierten Pendels.
    Kann mit verschiedenen Reibungsmodellen für das Pendel aufgerufen werden.

    Args:
        t (float): Zeit.
        z (list): Zustandsvektor [x, dx, phi, dphi].
        Fin (float): Eingangskraft auf den Wagen.
        friction_model_pendulum (callable): Funktion zur Berechnung des Pendel-Reibungsmoments.

    Returns:
        list: Ableitungen des Zustandsvektors [dx, ddx, dphi, ddphi].
    """
    x, dx, phi, dphi = z
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)

    # Reibungskräfte berechnen
    Fr = analytical_friction_cart(dx)
    Mr = friction_model_pendulum(dphi)

    # Systemgleichungen (aus Lagrange-Formalismus abgeleitet)
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp

    numerator_x = (
        (m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
        (m * l * cos_phi) * (m * l * g * sin_phi - Mr)
    )
    ddx = numerator_x / denominator

    numerator_phi = (
        (M + m) * (m * l * g * sin_phi - Mr) +
        (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi)
    )
    ddphi = numerator_phi / denominator

    return [dx, ddx, dphi, ddphi]

# Wrapper-Funktion für das "Ground Truth"-Modell
def ground_truth_model(t, z, Fin):
    return inverted_pendulum_dynamics(t, z, Fin, analytical_friction_pendulum)


# =============================================================================
# 3. Generierung der Trainingsdaten
# =============================================================================

# --- Simulationsparameter ---
T_END = 25.0      # Dauer der Simulation [s]
DT = 0.01         # Zeitschritt [s]
N_TRAJ = 10       # Anzahl der zu generierenden Trajektorien

# --- Daten-Container ---
states_list = []
accelerations_list = []

# --- Hauptschleife zur Datengenerierung ---
for _ in tqdm(range(N_TRAJ), desc="Generiere Trainingsdaten"):
    # Zufällige Startbedingungen im Bereich der unteren Ruhelage
    z0 = np.random.uniform(low=[0, 0, np.pi - 0.5, 0], high=[0, 0, np.pi + 0.5, 0])
    Fin = 0  # Keine externe Kraft für diese Simulationen

    # Lösen der DGL für eine Trajektorie
    sol = solve_ivp(
        ground_truth_model,
        (0, T_END),
        z0,
        t_eval=np.arange(0, T_END, DT),
        method='RK45',
        args=(Fin,)
    )

    # Zustände [x, dx, phi, dphi] und zugehörige Eingangskraft [Fin] speichern
    for i in range(sol.y.shape[1]):
        current_state = sol.y[:, i]
        states_list.append(np.append(current_state, Fin))

        # Die dazugehörigen Beschleunigungen berechnen und speichern
        _, ddx, _, ddphi = ground_truth_model(sol.t[i], current_state, Fin)
        accelerations_list.append([ddx, ddphi])

# Umwandlung in NumPy-Arrays
inputs_np = np.array(states_list)
accelerations_np = np.array(accelerations_list)

print(f"\nAnzahl der generierten Trainingsbeispiele: {len(inputs_np)}")
print(f"Input-Shape: {inputs_np.shape}")
print(f"Beschleunigungs-Shape: {accelerations_np.shape}")


# =============================================================================
# 4. Datenvorbereitung und Definition des Neuronalen Netzes
# =============================================================================

# --- Hyperparameter für das Training ---
BATCH_SIZE = 100
HIDDEN_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3
TRAIN_RATIO = 0.8

class FrictionPendulumNet(nn.Module):
    """Neuronales Netz zur Approximation des Reibungsmoments Mr am Pendel."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, HIDDEN_SIZE),  # Input: dphi
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, 1)   # Output: Mr
        )

    def forward(self, dphi):
        return self.net(dphi).squeeze(-1)

# Initialisiere das Netz und verschiebe es auf das ausgewählte Gerät
friction_nn = FrictionPendulumNet().to(DEVICE)

def hybrid_dynamics_pytorch(z, Fin, nn_model):
    """
    Dynamikmodell in PyTorch, das das NN für die Reibung verwendet.
    Dies wird für die Loss-Berechnung im Training benötigt.

    Args:
        z (torch.Tensor): Batch von Zuständen [B, 4].
        Fin (torch.Tensor): Batch von Kräften [B].
        nn_model (nn.Module): Das trainierbare Reibungs-NN.

    Returns:
        torch.Tensor: Batch von Zustandsableitungen [B, 4].
    """
    dx, phi, dphi = z[:, 1], z[:, 2], z[:, 3]
    sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

    # Reibung berechnen (analytisch für Wagen, NN für Pendel)
    Fr = torch.tensor(analytical_friction_cart(dx.cpu().numpy()), device=DEVICE)
    Mr = nn_model(dphi.unsqueeze(1)) # NN erwartet [B, 1] Input

    # Systemgleichungen in PyTorch
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp

    numerator_x = (
        (m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
        (m * l * cos_phi) * (m * l * g * sin_phi - Mr)
    )
    ddx = numerator_x / denominator

    numerator_phi = (
        (M + m) * (m * l * g * sin_phi - Mr) +
        (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi)
    )
    ddphi = numerator_phi / denominator

    return torch.stack([dx, ddx, dphi, ddphi], dim=1)


# =============================================================================
# 5. Training des Neuronalen Netzes
# =============================================================================

# --- Daten in PyTorch Tensoren umwandeln ---
inputs_tensor = torch.tensor(inputs_np, dtype=torch.float32)
acc_tensor = torch.tensor(accelerations_np, dtype=torch.float32)

states_tensor = inputs_tensor[:, :4]  # [x, dx, phi, dphi]
fin_tensor = inputs_tensor[:, 4]      # Kraft

# --- Datensatz und DataLoader erstellen ---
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

for epoch in range(EPOCHS):
    friction_nn.train()
    running_loss = 0.0
    for xb, fb, ab_true in train_loader:
        xb, fb, ab_true = xb.to(DEVICE), fb.to(DEVICE), ab_true.to(DEVICE)

        optimizer.zero_grad()
        
        # Berechne die Beschleunigungen mit dem hybriden Modell
        dzdt_pred = hybrid_dynamics_pytorch(xb, fb, friction_nn)
        accel_pred = dzdt_pred[:, [1, 3]]  # Nur ddx und ddphi
        
        # Loss nur auf der Pendelbeschleunigung, da das NN nur dort wirkt
        loss = criterion(accel_pred[:, 1], ab_true[:, 1])

        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_losses.append(running_loss / len(train_loader))

    # --- Validierungsschritt ---
    friction_nn.eval()
    running_loss = 0.0
    with torch.no_grad():
        for xb, fb, ab_true in val_loader:
            xb, fb, ab_true = xb.to(DEVICE), fb.to(DEVICE), ab_true.to(DEVICE)
            
            dzdt_pred = hybrid_dynamics_pytorch(xb, fb, friction_nn)
            accel_pred = dzdt_pred[:, [1, 3]]
            
            loss = criterion(accel_pred[:, 1], ab_true[:, 1])
            running_loss += loss.item()

    val_losses.append(running_loss / len(val_loader))
    
    if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_losses[-1]:.8f} | Val Loss: {val_losses[-1]:.8f}")


# --- Plot der Trainingsverluste ---
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label="Trainingsverlust")
plt.plot(val_losses, label="Validierungsverlust", linestyle='--')
plt.xlabel("Epoche")
plt.ylabel("MSE Loss (log-Skala)")
plt.yscale("log")
plt.title("Trainings- und Validierungsverlust über die Epochen")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =============================================================================
# 6. Validierung und Vergleich der Modelle
# =============================================================================

def nn_friction_model_wrapper(dphi):
    """Wrapper, um das NN in der SciPy-Simulationsumgebung zu nutzen."""
    friction_nn.eval()
    dphi_tensor = torch.tensor([[dphi]], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        mr_pred = friction_nn(dphi_tensor).cpu().item()
    return mr_pred

def hybrid_model_simulation(t, z, Fin):
    """Wrapper-Funktion für die Simulation mit dem hybriden Modell."""
    return inverted_pendulum_dynamics(t, z, Fin, nn_friction_model_wrapper)

# --- Simulationsparameter für den Vergleich ---
t_eval = np.arange(0, T_END, DT)
z0_val = [0, 0, 2.7, 0] # Eine neue, feste Startbedingung für den Vergleich
Fin_val = 0

# --- Simulationen durchführen ---
print("\nStarte Vergleichssimulationen...")
sol_ground_truth = solve_ivp(ground_truth_model, (0, T_END), z0_val, t_eval=t_eval, args=(Fin_val,))
sol_hybrid = solve_ivp(hybrid_model_simulation, (0, T_END), z0_val, t_eval=t_eval, args=(Fin_val,))
print("Simulationen abgeschlossen.")

# --- Vergleich der Trajektorien plotten ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
axes = axes.flatten()
labels = ["Position x [m]", "Geschwindigkeit dx [m/s]", "Winkel phi [rad]", "Winkelgeschw. dphi [rad/s]"]

total_mse = 0
for i in range(4):
    # Trajektorien plotten
    axes[i].plot(sol_ground_truth.t, sol_ground_truth.y[i], 'r-', label='Ground Truth', linewidth=2)
    axes[i].plot(sol_hybrid.t, sol_hybrid.y[i], 'b--', label='Hybridmodell (NN)', linewidth=2)
    axes[i].set_ylabel(labels[i])
    axes[i].grid(True)
    
    # Fehler berechnen und plotten
    error = sol_ground_truth.y[i] - sol_hybrid.y[i]
    mse = np.mean(error**2)
    total_mse += mse
    print(f"MSE für {labels[i]}: {mse:.4e}")
    
    ax2 = axes[i].twinx()
    ax2.plot(sol_ground_truth.t, error, 'k:', alpha=0.5, label='Absoluter Fehler')
    ax2.set_ylabel('Fehler')
    
    # Legenden zusammenführen
    lines, labels_lines = axes[i].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels_lines + labels2, loc='upper right')

axes[2].set_xlabel("Zeit [s]")
axes[3].set_xlabel("Zeit [s]")
fig.suptitle("Vergleich: Ground Truth vs. Hybrides Modell", fontsize=16)
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

print(f"\nGesamt-MSE über alle Zustände: {total_mse:.4e}")

# --- Vergleich der gelernten Reibungskennlinie ---
dphi_range = np.linspace(np.min(sol_ground_truth.y[3]), np.max(sol_ground_truth.y[3]), 200)
mr_truth = analytical_friction_pendulum(dphi_range)
mr_pred = [nn_friction_model_wrapper(val) for val in dphi_range]

plt.figure(figsize=(8, 6))
plt.plot(dphi_range, mr_truth, 'r-', label='Ground Truth (analytisch)', linewidth=2)
plt.plot(dphi_range, mr_pred, 'b--', label='NN Vorhersage', linewidth=2)
plt.xlabel('Winkelgeschwindigkeit $\dot{\phi}$ [rad/s]')
plt.ylabel('Reibungsmoment $M_r$ [Nm]')
plt.title('Vergleich der gelernten und wahren Reibungskennlinie')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()