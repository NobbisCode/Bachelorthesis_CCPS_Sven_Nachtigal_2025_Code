# -*- coding: utf-8 -*-
"""
Dieses Skript demonstriert einen hybriden Modellierungsansatz für ein
Wagen-Pendel-System (Inverted Pendulum on a Cart).

1.  Es wird ein detailliertes physikalisches Modell mit komplexer Reibung
    verwendet, um Trainingsdaten zu generieren.
2.  Zwei neuronale Netze werden trainiert, um die Reibungskraft am Wagen (Fr)
    und das Reibungsmoment am Pendel (Mr) aus den Daten zu lernen.
3.  Ein hybrides Modell wird erstellt, das die bekannte Systemdynamik mit den
    gelernten Reibungs-NNs kombiniert.
4.  Die Leistung des hybriden Modells wird mit dem "Ground Truth"-Modell
    verglichen.
"""

# =============================================================================
# 1. IMPORTE UND GLOBALE EINSTELLUNGEN
# =============================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from scipy.integrate import solve_ivp
from tqdm import tqdm
import matplotlib.pyplot as plt

# Wähle das Rechengerät (GPU, falls verfügbar, sonst CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Verwende Gerät: {DEVICE}")


# =============================================================================
# 2. SYSTEMPARAMETER UND KONFIGURATION
# =============================================================================
# Physikalische Konstanten des Wagen-Pendel-Systems
M = 16.5        # Wagenmasse [kg]
m = 1.2491      # Pendelmasse [kg]
l = 0.562       # Pendellänge bis Schwerpunkt [m]
Jp = 0.014623   # Trägheitsmoment des Pendels [kg m^2]
g = 9.81        # Erdbeschleunigung [m/s^2]

# Reibungsparameter des Pendels (Mr)
Mp_c = 0.15     # Coulomb-Reibung [Nm]
dphi_v = 7.68e-3 # Viskose Reibung [Nms/rad]

# Reibungsparameter des Wagens (Fr) - Stribeck-Modell mit Ortsabhängigkeit
F_c = 10.0      # Coulomb-Reibung [N]
F_s = 15.0      # Maximale Haftreibung [N]
v_s = 0.2       # Stribeck-Geschwindigkeit [m/s]
f = 4.0         # Viskoser Reibungskoeffizient [Ns/m]
A = 0.1         # Amplitude der ortsabhängigen Reibung
lam = 2.0       # Wellenlänge der ortsabhängigen Reibung

# Simulationsparameter für die Datengenerierung
T_END = 10.0      # Dauer einer Trajektorie [s]
DT = 0.01         # Zeitschritt [s]
N_TRAJ = 20       # Anzahl der zu generierenden Trajektorien

# Hyperparameter für das Training des Neuronalen Netzes
BATCH_SIZE = 100
HIDDEN_SIZE = 100
EPOCHS = 10
LEARNING_RATE = 1e-3
TRAIN_RATIO = 0.8 # 80% der Daten für Training, 20% für Validierung


# =============================================================================
# 3. PHYSIKALISCHES MODELL (GROUND TRUTH)
# =============================================================================

def mr_func(dphi: float) -> float:
    """
    Berechnet das Reibungsmoment am Pendelgelenk (Mr).
    Modell: Coulomb-Reibung + viskose Reibung.
    """
    return Mp_c * np.tanh(dphi / 0.01) + dphi_v * dphi

def fr_func(x: float, dx: float) -> float:
    """
    Berechnet die Reibungskraft am Wagen (Fr).
    Modell: Stribeck-Reibung mit periodischer Ortsabhängigkeit.
    """
    # Stribeck-Reibungsanteil
    F_stribeck = (F_c + (F_s - F_c) * np.exp(-(np.abs(dx) / v_s)**2)) * np.tanh(dx / 0.01) + f * dx
    # Periodische Ortsabhängigkeit
    f_x = 1 + A * np.sin(2 * np.pi * x / lam)
    return F_stribeck * f_x

def system_dynamics(t: float, z: np.ndarray, Fin: float, friction_fr: callable, friction_mr: callable) -> list:
    """
    Differentialgleichungen des Wagen-Pendel-Systems.
    Diese Funktion kann sowohl mit den analytischen Reibungsfunktionen als auch
    mit den gelernten NN-Funktionen verwendet werden.

    Args:
        t (float): Zeit (wird von solve_ivp benötigt, hier ungenutzt).
        z (np.ndarray): Zustandsvektor [x, dx, phi, dphi].
        Fin (float): Äußere Kraft auf den Wagen [N].
        friction_fr (callable): Funktion zur Berechnung der Wagenreibung Fr.
        friction_mr (callable): Funktion zur Berechnung der Pendelreibung Mr.

    Returns:
        list: Ableitung des Zustandsvektors [dx, ddx, dphi, ddphi].
    """
    x, dx, phi, dphi = z
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)

    # Berechne Reibungsterme
    Fr = friction_fr(x, dx)
    Mr = friction_mr(dphi)

    # Systemgleichungen (aus Herleitung)
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp
    numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                   (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
    numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                     (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))

    ddx = numerator_x / denominator
    ddphi = numerator_phi / denominator

    return [dx, ddx, dphi, ddphi]

# Wrapper für solve_ivp mit der "Ground Truth"-Reibung
def ground_truth_model(t, z, Fin):
    return system_dynamics(t, z, Fin, friction_fr=fr_func, friction_mr=mr_func)


# =============================================================================
# 4. DATENGENERIERUNG
# =============================================================================

def generate_training_data(n_traj: int, t_end: float, dt: float, plot_trajectories: bool = False):
    """
    Generiert Trainingsdaten durch Simulation des "Ground Truth"-Modells.
    """
    n_steps = int(t_end / dt)
    time_eval = np.arange(0, t_end + dt, dt)
    
    all_inputs = []  # Zustände z_t und Kraft Fin
    all_accels = []  # Beschleunigungen [ddx, ddphi] bei z_t

    if plot_trajectories:
        fig, axs = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
        plot_titles = ["x [m]", "phi [rad]", "dx [m/s]", "dphi [rad/s]", "ddx [m/s²]", "ddphi [rad/s²]"]
        colors = plt.cm.viridis(np.linspace(0, 1, n_traj))

    for i in tqdm(range(n_traj), desc="Generiere Trajektorien"):
        # Zufällige Anfangsbedingungen und konstante Kraft pro Trajektorie
        z0 = np.random.uniform(low=[0, 0, np.pi - 0.2, 0], high=[0, 0, np.pi + 0.2, 0])
        Fin = np.random.uniform(15, 20)

        # Simulation
        sol = solve_ivp(
            ground_truth_model, (0, t_end), z0, t_eval=time_eval,
            method='RK45', args=(Fin,)
        )
        states = sol.y.T  # Transponieren zu (n_steps, 4)

        # Berechne die wahren Beschleunigungen für jeden Zeitschritt
        accels = np.array([ground_truth_model(sol.t[j], states[j], Fin)[1::2] for j in range(len(sol.t))])

        # Daten für das NN speichern
        for t_idx in range(len(states)):
            input_with_force = np.append(states[t_idx], Fin)
            all_inputs.append(input_with_force)
            all_accels.append(accels[t_idx])
        
        # Optionales Plotten der generierten Daten
        if plot_trajectories:
            for j in range(2): # Spalten: x, phi
                axs[0, j].plot(sol.t, states[:, j*2], color=colors[i])
                axs[1, j].plot(sol.t, states[:, j*2+1], color=colors[i])
                axs[2, j].plot(sol.t, accels[:, j], color=colors[i])

    if plot_trajectories:
        for i, ax in enumerate(axs.flatten()):
            ax.set_title(plot_titles[i])
            ax.grid(True)
        axs[2, 0].set_xlabel("Zeit [s]")
        axs[2, 1].set_xlabel("Zeit [s]")
        fig.suptitle("Übersicht der generierten Trainingstrajektorien", fontsize=16)
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

    return np.array(all_inputs), np.array(all_accels)


# =============================================================================
# 5. NEURONALE NETZE UND HILFSKLASSEN
# =============================================================================

class StandardScaler:
    """Einfacher Skalierer zur Normalisierung von Daten (z-score)."""
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, data: torch.Tensor):
        self.mean = data.mean(dim=0)
        self.std = data.std(dim=0)
        # Verhindert Division durch Null bei konstanter Feature-Spalte
        self.std[self.std == 0] = 1.0

    def transform(self, data: torch.Tensor) -> torch.Tensor:
        return (data - self.mean) / self.std

    def inverse(self, data: torch.Tensor) -> torch.Tensor:
        return data * self.std + self.mean

class SledFrictionNet(nn.Module):
    """NN zur Approximation der Wagenreibung Fr(x, dx)."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input-Shape: [Batch, 2] für [x, dx]
        return self.net(x).squeeze(-1)

class PendulumFrictionNet(nn.Module):
    """NN zur Approximation der Pendelreibung Mr(dphi)."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input-Shape: [Batch, 1] für [dphi]
        return self.net(x).squeeze(-1)


# =============================================================================
# 6. HYBRID-MODELL UND TRAINING
# =============================================================================

def make_hybrid_dynamics(net_fr: nn.Module, net_mr: nn.Module) -> callable:
    """
    Erstellt eine Dynamikfunktion für das Training, die PyTorch-Tensoren verarbeitet
    und die gelernten Reibungsmodelle verwendet.
    """
    def dynamics(z: torch.Tensor, Fin: torch.Tensor) -> torch.Tensor:
        x, dx, phi, dphi = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

        # Reibungsterme durch NN-Aufrufe ersetzen
        fr_input = torch.stack([x, dx], dim=1)
        mr_input = dphi.unsqueeze(1)
        Fr = net_fr(fr_input)
        Mr = net_mr(mr_input)

        # Systemgleichungen (identisch zum physikalischen Modell, aber mit PyTorch)
        denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp
        numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                       (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
        numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                         (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
        
        ddx = numerator_x / denominator
        ddphi = numerator_phi / denominator

        return torch.stack([dx, ddx, dphi, ddphi], dim=1)

    return dynamics

def train_model(train_loader, val_loader, net_fr, net_mr, epochs, lr):
    """Führt die Trainings- und Validierungsschleife aus."""
    net_fr.to(DEVICE)
    net_mr.to(DEVICE)
    
    criterion = nn.MSELoss()
    optimizer_fr = torch.optim.Adam(net_fr.parameters(), lr=lr)
    optimizer_mr = torch.optim.Adam(net_mr.parameters(), lr=lr)

    history = {'train_loss_fr': [], 'train_loss_mr': [], 'val_loss_fr': [], 'val_loss_mr': []}
    hybrid_dynamics = make_hybrid_dynamics(net_fr, net_mr)

    for epoch in range(epochs):
        # --- Trainingsphase ---
        net_fr.train()
        net_mr.train()
        running_loss_fr, running_loss_mr = 0.0, 0.0
        
        for states_b, forces_b, accels_b in train_loader:
            states_b, forces_b, accels_b = states_b.to(DEVICE), forces_b.to(DEVICE), accels_b.to(DEVICE)

            # Vorhersage der Beschleunigungen mit dem hybriden Modell
            pred_dzdt = hybrid_dynamics(states_b, forces_b)
            pred_accel = pred_dzdt[:, [1, 3]]  # [ddx, ddphi]
            
            loss_fr = criterion(pred_accel[:, 0], accels_b[:, 0])
            loss_mr = criterion(pred_accel[:, 1], accels_b[:, 1])
            total_loss = loss_fr + loss_mr

            # Backpropagation und Optimierung
            optimizer_fr.zero_grad()
            optimizer_mr.zero_grad()
            total_loss.backward()
            optimizer_fr.step()
            optimizer_mr.step()

            running_loss_fr += loss_fr.item()
            running_loss_mr += loss_mr.item()
        
        history['train_loss_fr'].append(running_loss_fr / len(train_loader))
        history['train_loss_mr'].append(running_loss_mr / len(train_loader))

        # --- Validierungsphase ---
        net_fr.eval()
        net_mr.eval()
        val_loss_fr, val_loss_mr = 0.0, 0.0
        with torch.no_grad():
            for states_b, forces_b, accels_b in val_loader:
                states_b, forces_b, accels_b = states_b.to(DEVICE), forces_b.to(DEVICE), accels_b.to(DEVICE)
                pred_dzdt = hybrid_dynamics(states_b, forces_b)
                pred_accel = pred_dzdt[:, [1, 3]]
                val_loss_fr += criterion(pred_accel[:, 0], accels_b[:, 0]).item()
                val_loss_mr += criterion(pred_accel[:, 1], accels_b[:, 1]).item()
        
        history['val_loss_fr'].append(val_loss_fr / len(val_loader))
        history['val_loss_mr'].append(val_loss_mr / len(val_loader))
        
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Fr: {history['train_loss_fr'][-1]:.6f} | "
                  f"Train Mr: {history['train_loss_mr'][-1]:.6f} | "
                  f"Val Fr: {history['val_loss_fr'][-1]:.6f} | "
                  f"Val Mr: {history['val_loss_mr'][-1]:.6f}")
    return history

def plot_loss(history):
    """Plottet die Trainings- und Validierungsverluste."""
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss_fr'], label="Train Loss – Sled (Fr)", color="tab:blue")
    plt.plot(history['val_loss_fr'], label="Val Loss – Sled (Fr)", linestyle='--', color="tab:blue")
    plt.plot(history['train_loss_mr'], label="Train Loss – Pendulum (Mr)", color="tab:orange")
    plt.plot(history['val_loss_mr'], label="Val Loss – Pendulum (Mr)", linestyle='--', color="tab:orange")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (log scale)")
    plt.yscale("log")
    plt.title("Trainings- und Validierungsverluste")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# =============================================================================
# 7. VALIDIERUNG UND VISUALISIERUNG
# =============================================================================

def create_hybrid_scipy_model(net_fr, net_mr):
    """
    Erstellt einen Wrapper um die trainierten NNs, der mit `scipy.solve_ivp`
    kompatibel ist (arbeitet mit NumPy-Arrays).
    """
    net_fr.to('cpu') # Für Inferenz auf CPU
    net_mr.to('cpu')
    net_fr.eval()
    net_mr.eval()

    def nn_fr(x, dx):
        with torch.no_grad():
            t_in = torch.tensor([[x, dx]], dtype=torch.float32)
            return net_fr(t_in).item()
            
    def nn_mr(dphi):
        with torch.no_grad():
            t_in = torch.tensor([[dphi]], dtype=torch.float32)
            return net_mr(t_in).item()

    def hybrid_model(t, z, Fin):
        return system_dynamics(t, z, Fin, friction_fr=nn_fr, friction_mr=nn_mr)

    return hybrid_model

def plot_trajectory_comparison(sol_true, sol_hybrid):
    """Vergleicht die Trajektorien des Ground-Truth- und des Hybrid-Modells."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    labels = ["x [m]", "dx [m/s]", "phi [rad]", "dphi [rad/s]"]
    total_mse = 0.0

    for i, ax in enumerate(axes.flatten()):
        ax.plot(sol_true.t, sol_true.y[i], 'r-', label='Ground Truth', linewidth=2)
        ax.plot(sol_hybrid.t, sol_hybrid.y[i], 'b--', label='Hybridmodell (NN)', alpha=0.9)
        ax.set_xlabel('Zeit [s]')
        ax.set_ylabel(labels[i])
        ax.grid(True)
        ax.legend()
        
        mse = np.mean((sol_true.y[i] - sol_hybrid.y[i])**2)
        total_mse += mse
        print(f"MSE für {labels[i]}: {mse:.4e}")

    fig.suptitle("Vergleich: Ground Truth vs. gelerntes Hybridmodell", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    print(f"Totaler MSE über alle Zustände: {total_mse:.4e}")

def plot_friction_surfaces(net_fr, net_mr, sol_true):
    """Visualisiert die gelernten Reibungskennlinien im Vergleich zur Wahrheit."""
    net_fr.to(DEVICE).eval()
    net_mr.to(DEVICE).eval()
    
    # --- 1. Schlittenreibung (Fr) als Heatmap ---
    x_range = np.linspace(np.min(sol_true.y[0]), np.max(sol_true.y[0]), 100)
    dx_range = np.linspace(np.min(sol_true.y[1]), np.max(sol_true.y[1]), 100)
    X, DX = np.meshgrid(x_range, dx_range)

    Fr_true = fr_func(X, DX)
    
    with torch.no_grad():
        nn_input = torch.tensor(np.stack([X.flatten(), DX.flatten()], axis=1), dtype=torch.float32).to(DEVICE)
        Fr_pred = net_fr(nn_input).cpu().numpy().reshape(X.shape)

    fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    vmin = min(Fr_true.min(), Fr_pred.min())
    vmax = max(Fr_true.max(), Fr_pred.max())
    
    # Ground Truth
    c1 = ax1.contourf(X, DX, Fr_true, levels=50, cmap="seismic", vmin=vmin, vmax=vmax)
    ax1.set_title("Wahre Schlittenreibung $F_r$")
    ax1.set_xlabel('Position x [m]')
    ax1.set_ylabel('Geschwindigkeit dx [m/s]')
    fig1.colorbar(c1, ax=ax1, label='Kraft [N]')

    # NN Vorhersage
    c2 = ax2.contourf(X, DX, Fr_pred, levels=50, cmap="seismic", vmin=vmin, vmax=vmax)
    ax2.set_title("NN-Vorhersage für $F_r$")
    ax2.set_xlabel('Position x [m]')
    fig1.colorbar(c2, ax=ax2, label='Kraft [N]')
    
    # Fehler
    error = Fr_true - Fr_pred
    v_err = np.max(np.abs(error))
    c3 = ax3.contourf(X, DX, error, levels=50, cmap="bwr", vmin=-v_err, vmax=v_err)
    ax3.set_title("Fehler (Wahrheit - Vorhersage)")
    ax3.set_xlabel('Position x [m]')
    fig1.colorbar(c3, ax=ax3, label='Fehler [N]')

    for ax in (ax1, ax2, ax3):
        ax.plot(sol_true.y[0], sol_true.y[1], color="yellow", linewidth=1.5, label="Test-Trajektorie")
        ax.legend()

    fig1.tight_layout()
    plt.show()

    # --- 2. Pendelreibung (Mr) als 1D-Plot ---
    dphi_range = np.linspace(np.min(sol_true.y[3]), np.max(sol_true.y[3]), 200)
    Mr_true = np.array([mr_func(val) for val in dphi_range])
    
    with torch.no_grad():
        nn_input = torch.tensor(dphi_range, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        Mr_pred = net_mr(nn_input).cpu().numpy()

    plt.figure(figsize=(8, 6))
    plt.plot(dphi_range, Mr_true, 'r-', label='Wahre Pendelreibung $M_r$', linewidth=2)
    plt.plot(dphi_range, Mr_pred, 'b--', label='NN-Vorhersage für $M_r$')
    plt.xlabel('Winkelgeschwindigkeit $\dot{\phi}$ [rad/s]')
    plt.ylabel('Reibungsmoment $M_r$ [Nm]')
    plt.title('Vergleich der Pendelreibung')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# =============================================================================
# 8. HAUPTSKRIPT (Ausführung der Schritte)
# =============================================================================
if __name__ == "__main__":
    # Schritt 1: Trainingsdaten generieren
    inputs, accels = generate_training_data(N_TRAJ, T_END, DT, plot_trajectories=True)
    print(f"Datengenerierung abgeschlossen. {len(inputs)} Samples erstellt.")

    # Schritt 2: Daten für PyTorch vorbereiten
    inputs_tensor = torch.tensor(inputs, dtype=torch.float32)
    accels_tensor = torch.tensor(accels, dtype=torch.float32)

    states_tensor = inputs_tensor[:, :4]  # [x, dx, phi, dphi]
    forces_tensor = inputs_tensor[:, 4]   # [Fin]

    dataset = TensorDataset(states_tensor, forces_tensor, accels_tensor)
    train_size = int(TRAIN_RATIO * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    print("Daten in DataLoader aufgeteilt.")

    # Schritt 3: Modelle initialisieren und trainieren
    net_fr = SledFrictionNet(HIDDEN_SIZE)
    net_mr = PendulumFrictionNet(HIDDEN_SIZE)
    
    print("\nBeginne Training...")
    history = train_model(train_loader, val_loader, net_fr, net_mr, EPOCHS, LEARNING_RATE)
    print("Training abgeschlossen.")
    
    plot_loss(history)

    # Schritt 4: Validierung auf einer neuen Trajektorie
    print("\nBeginne Validierung...")
    # Test-Parameter
    t_eval = np.arange(0, 10, DT)
    z0_test = [0, 0, 0.5, 0]
    Fin_test = 17

    # Simulation mit Ground-Truth-Modell
    sol_true = solve_ivp(
        ground_truth_model, (0, 10), z0_test, t_eval=t_eval,
        method="RK45", args=(Fin_test,)
    )
    
    # Simulation mit gelerntem Hybrid-Modell
    hybrid_model_scipy = create_hybrid_scipy_model(net_fr, net_mr)
    sol_hybrid = solve_ivp(
        hybrid_model_scipy, (0, 10), z0_test, t_eval=t_eval,
        method="RK45", args=(Fin_test,)
    )
    
    # Schritt 5: Ergebnisse visualisieren
    plot_trajectory_comparison(sol_true, sol_hybrid)
    plot_friction_surfaces(net_fr, net_mr, sol_true)

    print("\nSkript erfolgreich beendet.")