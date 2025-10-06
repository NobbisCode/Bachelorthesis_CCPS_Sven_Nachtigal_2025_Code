# -*- coding: utf-8 -*-
"""
Überarbeitetes Skript zur Simulation eines inversen Pendels,
Generierung von Trainingsdaten und Training eines hybriden Modells
zur Approximation der Reibungskräfte mittels neuronaler Netze.
"""

# =============================================================================
# 1. IMPORTE UND GLOBALE KONFIGURATION
# =============================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from scipy.integrate import solve_ivp
from tqdm import tqdm
import matplotlib.pyplot as plt
import time

# Bestimmt, ob die Berechnung auf einer GPU (falls verfügbar) oder CPU läuft
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Verwende Gerät: {device}")

# =============================================================================
# 2. PHYSIKALISCHES MODELL UND PARAMETER (GROUND TRUTH)
# =============================================================================

# --------------------
# Systemparameter des inversen Pendels
# --------------------
m = 1.2491      # Pendelmasse [kg]
M = 16.5        # Wagenmasse [kg]
l = 0.562       # Pendellänge bis Schwerpunkt [m]
Jp = 0.014623   # Trägheitsmoment des Pendels [kg m^2]
g = 9.81        # Erdbeschleunigung [m/s^2]

# --------------------
# Parameter für das analytische Reibungsmodell
# --------------------
# Pendel-Reibmoment (Mr)
Mp_c = 0.15       # Coulomb-Reibung [Nm]
dphi_v = 7.68e-3  # Viskose Reibung [Nms/rad]

# Schlitten-Reibkraft (Fr)
F_c = 10.0      # Coulomb-Reibung [N]
F_s = 15.0      # Maximale Haftreibung (stiction) [N]
v_s = 0.2       # Stribeck-Geschwindigkeit [m/s]
f = 4.0         # Viskoser Reibungskoeffizient [Ns/m]
A = 0.1         # Amplitude der ortsabhängigen Reibung
lam = 2.0       # Wellenlänge der ortsabhängigen Reibung

# --------------------
# Analytische Reibungsfunktionen (Ground Truth)
# --------------------
def mr_func_analytic(dphi: float) -> float:
    """Berechnet das Reibmoment am Pendelgelenk (analytisches Modell)."""
    return Mp_c * np.tanh(dphi / 0.01) + dphi_v * dphi

def fr_func_analytic(x: float, dx: float) -> float:
    """Berechnet die Reibkraft am Schlitten (analytisches Modell)."""
    # Stribeck-Reibung + Viskose Reibung
    F_stribeck = (F_c + (F_s - F_c) * np.exp(-(np.abs(dx) / v_s)**2)) * np.tanh(dx / 0.01) + f * dx
    # Ortsabhängige Modulation der Reibkraft
    f_x_modulation = 1 + A * np.sin(2 * np.pi * x / lam)
    return F_stribeck * f_x_modulation

# --------------------
# Kernfunktion der Systemdynamik
# --------------------
def calculate_accelerations(z: list, Fin: float, Fr: float, Mr: float) -> list:
    """
    Berechnet die Beschleunigungen (ddx, ddphi) basierend auf dem Zustand und den Kräften.
    Dies ist die zentrale Logik, die von allen Modellen (Ground Truth und Hybrid) genutzt wird.
    
    Args:
        z (list): Zustandsvektor [x, dx, phi, dphi].
        Fin (float): Eingangskraft am Schlitten.
        Fr (float): Reibkraft am Schlitten.
        Mr (float): Reibmoment am Pendel.
        
    Returns:
        list: Ableitungen des Zustandsvektors [dx, ddx, dphi, ddphi].
    """
    _, dx, phi, dphi = z
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)

    # Gemeinsamer Nenner in den Bewegungsgleichungen
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp

    # Zähler für die x-Beschleunigung (ddx)
    numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                   (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
    ddx = numerator_x / denominator

    # Zähler für die phi-Beschleunigung (ddphi)
    numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                     (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
    ddphi = numerator_phi / denominator

    return [dx, ddx, dphi, ddphi]

# --------------------
# Wrapper für den ODE-Solver (analytisches Modell)
# --------------------
def system_dynamics_ground_truth(t: float, z: list, Fin: float) -> list:
    """
    Differentialgleichungssystem für den ODE-Solver, das die analytischen
    Reibungsfunktionen verwendet.
    """
    x, dx, _, dphi = z
    Fr = fr_func_analytic(x, dx)
    Mr = mr_func_analytic(dphi)
    return calculate_accelerations(z, Fin, Fr, Mr)


# =============================================================================
# 3. GENERIERUNG DER TRAININGSDATEN
# =============================================================================
print("\n--- Teil 1: Generiere Trainingsdaten ---")

# --- Simulationsparameter ---
T_END = 10.0      # Dauer jeder Trajektorie [s]
DT = 0.01         # Zeitschritt [s]
N_TRAJ = 25       # Anzahl der zu generierenden Trajektorien

# --- Daten-Container ---
inputs_list = []      # Liste für Input-Zustände [x, dx, phi, dphi, Fin]
targets_list = []     # Liste für Ziel-Zustände (Zustand zum Zeitpunkt t+1)
accelerations_list = [] # Liste für die wahren Beschleunigungen [ddx, ddphi]

# --- Plot-Vorbereitung ---
fig_traj, axs_traj = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
plot_titles = ["x [m]", "phi [rad]", "dx [m/s]", "dphi [rad/s]", "ddx [m/s²]", "ddphi [rad/s²]"]
for i, ax in enumerate(axs_traj.flat):
    ax.set_title(plot_titles[i])
    ax.grid(True)
colors = plt.cm.viridis(np.linspace(0, 1, N_TRAJ))

# --- Hauptschleife zur Datengenerierung ---
for i in tqdm(range(N_TRAJ), desc="Generiere Trajektorien"):
    # Zufällige Anfangsbedingungen und eine konstante Eingangskraft pro Trajektorie
    z0 = np.random.uniform(low=[0, 0, np.pi - 0.2, 0], high=[0, 0, np.pi + 0.2, 0])
    Fin = np.random.uniform(15, 20)

    # Simulation der Trajektorie mit dem analytischen Modell
    sol = solve_ivp(
        system_dynamics_ground_truth,
        (0, T_END),
        z0,
        t_eval=np.arange(0, T_END, DT),
        method='RK45',
        args=(Fin,)
    )
    
    # Berechne die Beschleunigungen für jeden Zeitschritt explizit
    derivatives = np.array([system_dynamics_ground_truth(t, sol.y[:, j], Fin) for j, t in enumerate(sol.t)]).T
    ddx_vals = derivatives[1]
    ddphi_vals = derivatives[3]

    # Daten für das Training aufbereiten
    for t_idx in range(len(sol.t) - 1):
        z_t = sol.y[:, t_idx]
        z_t1 = sol.y[:, t_idx + 1]
        
        inputs_list.append(np.append(z_t, Fin))
        targets_list.append(z_t1)
        accelerations_list.append([ddx_vals[t_idx], ddphi_vals[t_idx]])

    # Trajektorien plotten
    for j in range(2):
        axs_traj[0, j].plot(sol.t, sol.y[j*2, :], color=colors[i])       # x, phi
        axs_traj[1, j].plot(sol.t, sol.y[j*2+1, :], color=colors[i])   # dx, dphi
    axs_traj[2, 0].plot(sol.t, ddx_vals, color=colors[i])
    axs_traj[2, 1].plot(sol.t, ddphi_vals, color=colors[i])

# Finalisierung des Plots
fig_traj.suptitle("Übersicht der generierten Trainingstrajektorien", fontsize=16)
fig_traj.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Konvertiere Listen in numpy-Arrays
inputs_np = np.array(inputs_list)
targets_np = np.array(targets_list)
accelerations_np = np.array(accelerations_list)

print(f"Anzahl an Trainingsbeispielen generiert: {len(inputs_np)}")
print(f"Input-Shape: {inputs_np.shape}")
print(f"Target-Shape: {targets_np.shape}")
print(f"Accelerations-Shape: {accelerations_np.shape}")


# =============================================================================
# 4. HYBRIDES MODELL: DEFINITION UND TRAINING
# =============================================================================
print("\n--- Teil 2: Hybrides Modell und Training ---")

# --- Hyperparameter ---
BATCH_SIZE = 100
HIDDEN_SIZE = 100
EPOCHS = 10
LEARNING_RATE = 1e-3
TRAIN_RATIO = 0.8

# --------------------
# Hilfsklasse zur Datenskalierung
# --------------------
class StandardScaler:
    """Standardisiert Daten durch Subtraktion des Mittelwerts und Division durch die Standardabweichung."""
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, data: torch.Tensor):
        self.mean = data.mean(dim=0)
        self.std = data.std(dim=0)
        self.std[self.std == 0] = 1.0  # Verhindert Division durch Null

    def transform(self, data: torch.Tensor):
        return (data - self.mean) / self.std

    def inverse_transform(self, data: torch.Tensor):
        return data * self.std + self.mean

# --------------------
# Neuronales Netz Architektur
# --------------------
class FrictionNet(nn.Module):
    """Ein einfaches Feedforward-Netz zur Approximation der Reibung."""
    def __init__(self, input_size=5, hidden_size=100, output_size=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# --------------------
# PyTorch-Version der Systemdynamik für das Training
# --------------------
def hybrid_dynamics_pytorch(z, Fin, net_fr, net_mr):
    """
    Berechnet die Beschleunigungen mit PyTorch-Tensoren. Die Reibung wird
    durch die übergebenen neuronalen Netze approximiert.
    
    Args:
        z (torch.Tensor): Batch von Zuständen [B, 4].
        Fin (torch.Tensor): Batch von Eingangskräften [B].
        net_fr (nn.Module): Trainiertes Netz für die Schlittenreibung Fr.
        net_mr (nn.Module): Trainiertes Netz für das Pendelreibmoment Mr.
        
    Returns:
        torch.Tensor: Batch von Zustandsableitungen [B, 4].
    """
    x, dx, phi, dphi = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
    sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

    # Input für die NNs erstellen: [x, dx, phi, dphi, Fin]
    nn_input = torch.stack([x, dx, phi, dphi, Fin], dim=1)
    
    # Reibung durch die Netze vorhersagen
    Fr = net_fr(nn_input)
    Mr = net_mr(nn_input)

    # Die restliche Berechnung ist identisch zur analytischen Version
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp
    numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                   (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
    ddx = numerator_x / denominator

    numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                     (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
    ddphi = numerator_phi / denominator

    return torch.stack([dx, ddx, dphi, ddphi], dim=1)

# --------------------
# Datenvorbereitung für PyTorch
# --------------------
# Konvertiere Numpy-Arrays zu PyTorch-Tensoren
inputs_tensor = torch.tensor(inputs_np, dtype=torch.float32)
acc_tensor = torch.tensor(accelerations_np, dtype=torch.float32)

# Trenne Zustände und Kräfte
states_tensor = inputs_tensor[:, :4]  # [x, dx, phi, dphi]
fin_tensor = inputs_tensor[:, 4]      # Eingangskraft Fin

# Erstelle und fitte Skalierer (wird in diesem Skript nicht aktiv im Training genutzt, aber gut für die Zukunft)
state_scaler = StandardScaler()
force_scaler = StandardScaler()
state_scaler.fit(states_tensor)
force_scaler.fit(fin_tensor.unsqueeze(1))

# Erstelle Datensätze und Dataloader
dataset = TensorDataset(states_tensor, fin_tensor, acc_tensor)
train_size = int(TRAIN_RATIO * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# --------------------
# Initialisierung des Trainings
# --------------------
# Zwei separate Netz-Instanzen, eine für Fr, eine für Mr
nn_fr_model = FrictionNet().to(device)
nn_mr_model = FrictionNet().to(device)

# Separate Optimierer für jedes Netz
optimizer_fr = torch.optim.Adam(nn_fr_model.parameters(), lr=LEARNING_RATE)
optimizer_mr = torch.optim.Adam(nn_mr_model.parameters(), lr=LEARNING_RATE)

# Verlustfunktion
criterion = nn.MSELoss()

train_losses_fr, val_losses_fr = [], []
train_losses_mr, val_losses_mr = [], []

# --------------------
# Trainingsschleife
# --------------------
for epoch in range(EPOCHS):
    # --- Trainingsphase ---
    nn_fr_model.train()
    nn_mr_model.train()
    running_loss_fr, running_loss_mr = 0.0, 0.0

    for xb, fb, ab_true in train_loader:
        xb, fb, ab_true = xb.to(device), fb.to(device), ab_true.to(device)

        # Gradienten zurücksetzen
        optimizer_fr.zero_grad()
        optimizer_mr.zero_grad()

        # Vorhersage der Beschleunigungen mit dem aktuellen hybriden Modell
        pred_dzdt = hybrid_dynamics_pytorch(xb, fb, nn_fr_model, nn_mr_model)
        pred_accel = pred_dzdt[:, [1, 3]]  # [ddx, ddphi]

        # Berechne separate Verluste für jede Beschleunigungskomponente
        loss_fr = criterion(pred_accel[:, 0], ab_true[:, 0]) # Verlust bzgl. ddx
        loss_mr = criterion(pred_accel[:, 1], ab_true[:, 1]) # Verlust bzgl. ddphi

        # Backpropagation: Der Gradient des Gesamtverlustes wird aufgeteilt.
        # `loss_fr` beeinflusst hauptsächlich `nn_fr_model`, `loss_mr` hauptsächlich `nn_mr_model`.
        loss_fr.backward(retain_graph=True) # `retain_graph` ist nötig, da Teile des Graphen wiederverwendet werden
        loss_mr.backward()

        # Update der Gewichte für jedes Netz separat
        optimizer_fr.step()
        optimizer_mr.step()
        
        running_loss_fr += loss_fr.item()
        running_loss_mr += loss_mr.item()

    train_losses_fr.append(running_loss_fr / len(train_loader))
    train_losses_mr.append(running_loss_mr / len(train_loader))

    # --- Validierungsphase ---
    nn_fr_model.eval()
    nn_mr_model.eval()
    val_loss_fr, val_loss_mr = 0.0, 0.0
    with torch.no_grad():
        for xb, fb, ab_true in val_loader:
            xb, fb, ab_true = xb.to(device), fb.to(device), ab_true.to(device)
            pred_dzdt = hybrid_dynamics_pytorch(xb, fb, nn_fr_model, nn_mr_model)
            pred_accel = pred_dzdt[:, [1, 3]]
            
            val_loss_fr += criterion(pred_accel[:, 0], ab_true[:, 0]).item()
            val_loss_mr += criterion(pred_accel[:, 1], ab_true[:, 1]).item()

    val_losses_fr.append(val_loss_fr / len(val_loader))
    val_losses_mr.append(val_loss_mr / len(val_loader))

    if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Fr Loss: {train_losses_fr[-1]:.6f} | Val Fr Loss: {val_losses_fr[-1]:.6f} | "
              f"Train Mr Loss: {train_losses_mr[-1]:.6f} | Val Mr Loss: {val_losses_mr[-1]:.6f}")

# --- Plot der Trainingsverluste ---
plt.figure(figsize=(10, 6))
plt.plot(train_losses_fr, label="Trainingsverlust (Schlitten Fr)", color="tab:blue")
plt.plot(val_losses_fr, label="Validierungsverlust (Schlitten Fr)", linestyle='--', color="tab:blue")
plt.plot(train_losses_mr, label="Trainingsverlust (Pendel Mr)", color="tab:orange")
plt.plot(val_losses_mr, label="Validierungsverlust (Pendel Mr)", linestyle='--', color="tab:orange")
plt.xlabel("Epoche")
plt.ylabel("MSE Loss (log-Skala)")
plt.yscale("log")
plt.title("Trainings- und Validierungsverluste")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# 5. VALIDIERUNG UND ANALYSE DES TRAINIERTEN MODELLS
# =============================================================================
print("\n--- Teil 3: Validierung und Analyse ---")

# --------------------
# Wrapper für den ODE-Solver (hybrides Modell)
# --------------------
def system_dynamics_hybrid(t: float, z: np.ndarray, Fin: float) -> list:
    """
    Differentialgleichungssystem für den ODE-Solver, das die trainierten
    neuronalen Netze zur Berechnung der Reibung verwendet.
    """
    z_tensor = torch.tensor(z, dtype=torch.float32, device=device).unsqueeze(0) # [1, 4]
    fin_tensor = torch.full((1,), Fin, device=device) # [1]
    
    # Input für die NNs erstellen: [x, dx, phi, dphi, Fin]
    nn_input = torch.cat([z_tensor, fin_tensor.unsqueeze(1)], dim=1)
    
    # Reibung mit den trainierten Netzen vorhersagen
    with torch.no_grad():
        Fr = nn_fr_model(nn_input).cpu().item()
        Mr = nn_mr_model(nn_input).cpu().item()
        
    return calculate_accelerations(z, Fin, Fr, Mr)

# --- Test-Simulation ---
t_start, t_end = 0, 10
t_eval = np.arange(t_start, t_end, DT)
z0_test = [0, 0, 0.5, 0]  # Neue Anfangsbedingungen für den Test
Fin_test = 17.0

print("Simuliere Trajektorie mit Ground-Truth-Modell...")
sol_ground_truth = solve_ivp(system_dynamics_ground_truth, (t_start, t_end), z0_test, t_eval=t_eval, method="RK45", args=(Fin_test,))
print("Simuliere Trajektorie mit Hybrid-Modell...")
sol_hybrid = solve_ivp(system_dynamics_hybrid, (t_start, t_end), z0_test, t_eval=t_eval, method="RK45", args=(Fin_test,))

# ----------------------------------------------------
# 5.1 Vergleich der simulierten Trajektorien
# ----------------------------------------------------
fig_comp, axes_comp = plt.subplots(2, 2, figsize=(14, 10))
labels = ["x [m]", "dx [m/s]", "phi [rad]", "dphi [rad/s]"]
total_mse = 0.0

for i, ax in enumerate(axes_comp.flat):
    # Plot der Trajektorien
    ax.plot(sol_ground_truth.t, sol_ground_truth.y[i], 'r-', label='Ground Truth')
    ax.plot(sol_hybrid.t, sol_hybrid.y[i], 'b--', label='Hybrid-Modell (NN)')
    ax.set_xlabel('Zeit [s]')
    ax.set_ylabel(labels[i])
    ax.grid(True)
    
    # Berechnung der Abweichung
    diff = sol_ground_truth.y[i] - sol_hybrid.y[i]
    mse = np.mean(diff**2)
    total_mse += mse
    print(f"MSE für {labels[i]}: {mse:.4e}")

    # Zweite Y-Achse für die absolute Abweichung
    ax2 = ax.twinx()
    ax2.plot(sol_ground_truth.t, np.abs(diff), 'k:', alpha=0.5, label='Abs. Abweichung')
    ax2.set_ylabel('Abweichung')
    
    # Kombinierte Legende
    lines, labs = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labs + labs2, loc='best')

fig_comp.suptitle("Vergleich der Trajektorien: Ground Truth vs. Hybrid-Modell", fontsize=16)
fig_comp.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
print(f"Totaler MSE über alle Zustände: {total_mse:.4e}")

# ----------------------------------------------------
# 5.2 Analyse der gelernten Reibungskräfte
# ----------------------------------------------------
# Hilfsfunktion für Batch-Vorhersagen
def predict_friction_batch(net, nn_input_tensor):
    with torch.no_grad():
        pred = net(nn_input_tensor.to(device)).cpu().numpy()
    return pred

# Datenbereiche für die Plots definieren
x_range = np.linspace(sol_ground_truth.y[0].min(), sol_ground_truth.y[0].max(), 100)
dx_range = np.linspace(sol_ground_truth.y[1].min(), sol_ground_truth.y[1].max(), 100)
dphi_range = np.linspace(sol_ground_truth.y[3].min(), sol_ground_truth.y[3].max(), 200)

# Mittlere Werte der "uninteressanten" Zustände für die Plots
x_mean = sol_ground_truth.y[0].mean()
dx_mean = sol_ground_truth.y[1].mean()
phi_mean = sol_ground_truth.y[2].mean()
dphi_mean = sol_ground_truth.y[3].mean()

# --- Heatmap für Schlittenreibung Fr ---
X_grid, DX_grid = np.meshgrid(x_range, dx_range)
Fr_true = fr_func_analytic(X_grid, DX_grid)

# Input für NN-Vorhersage vorbereiten
nn_input_fr = torch.tensor(np.stack([
    X_grid.flatten(),
    DX_grid.flatten(),
    np.full_like(X_grid.flatten(), phi_mean),
    np.full_like(X_grid.flatten(), dphi_mean),
    np.full_like(X_grid.flatten(), Fin_test)
], axis=1), dtype=torch.float32)
Fr_pred = predict_friction_batch(nn_fr_model, nn_input_fr).reshape(X_grid.shape)

# Plotting
vmin = min(Fr_true.min(), Fr_pred.min())
vmax = max(Fr_true.max(), Fr_pred.max())
fig_hm, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
c1 = ax1.contourf(X_grid, DX_grid, Fr_true, levels=50, cmap="viridis", vmin=vmin, vmax=vmax)
ax1.plot(sol_ground_truth.y[0], sol_ground_truth.y[1], 'w-', lw=1.5, label="Test-Trajektorie")
ax1.set_title("Ground Truth Reibkraft $F_r$")
ax1.set_xlabel("x [m]"), ax1.set_ylabel("dx [m/s]"), ax1.legend()
fig_hm.colorbar(c1, ax=ax1, label='$F_r$ [N]')

c2 = ax2.contourf(X_grid, DX_grid, Fr_pred, levels=50, cmap="viridis", vmin=vmin, vmax=vmax)
ax2.plot(sol_ground_truth.y[0], sol_ground_truth.y[1], 'w-', lw=1.5, label="Test-Trajektorie")
ax2.set_title("NN-approximierte Reibkraft $F_r$")
ax2.set_xlabel("x [m]"), ax2.set_ylabel("dx [m/s]"), ax2.legend()
fig_hm.colorbar(c2, ax=ax2, label='$F_r$ [N]')
plt.show()

# --- Plot für Pendelreibung Mr ---
Mr_true = mr_func_analytic(dphi_range)
nn_input_mr = torch.tensor(np.stack([
    np.full_like(dphi_range, x_mean),
    np.full_like(dphi_range, dx_mean),
    np.full_like(dphi_range, phi_mean),
    dphi_range,
    np.full_like(dphi_range, Fin_test)
], axis=1), dtype=torch.float32)
Mr_pred = predict_friction_batch(nn_mr_model, nn_input_mr)

plt.figure(figsize=(8, 6))
plt.plot(dphi_range, Mr_true, 'r-', label='Ground Truth')
plt.plot(dphi_range, Mr_pred, 'b--', label='NN-Approximation')
plt.title(f'Vergleich des Pendelreibmoments $M_r$')
plt.xlabel('Winkelgeschwindigkeit $\dot{\phi}$ [rad/s]')
plt.ylabel('Reibmoment $M_r$ [Nm]')
plt.legend(), plt.grid(True), plt.tight_layout(), plt.show()


# ----------------------------------------------------
# 5.3 Performance-Benchmark
# ----------------------------------------------------
def benchmark(func, n_runs=10):
    """Misst die Ausführungszeit einer Funktion über mehrere Läufe."""
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        func()
        end = time.perf_counter()
        times.append(end - start)
    return np.array(times)

# Führe Benchmark für beide Modelle durch
n_runs = 10
times_ground_truth = benchmark(lambda: solve_ivp(system_dynamics_ground_truth, (t_start, t_end), z0_test, t_eval=t_eval, method="RK45", args=(Fin_test,)), n_runs)
times_hybrid = benchmark(lambda: solve_ivp(system_dynamics_hybrid, (t_start, t_end), z0_test, t_eval=t_eval, method="RK45", args=(Fin_test,)), n_runs)

print("\n--- Performance-Benchmark ---")
print(f"Analytisches Modell: Mean = {times_ground_truth.mean():.4f}s, Std = {times_ground_truth.std():.4f}s")
print(f"Hybrides Modell (NN): Mean = {times_hybrid.mean():.4f}s, Std = {times_hybrid.std():.4f}s")

if times_hybrid.mean() < times_ground_truth.mean():
    print("➡️ Das Hybrid-Modell ist im Mittel schneller.")
else:
    print("➡️ Das analytische Modell ist im Mittel schneller.")