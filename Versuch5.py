# -*- coding: utf-8 -*-
"""
Dieses Skript trainiert zwei neuronale Netze zur Approximation von Reibungseffekten
(Kraft und Moment) in einem physikalischen Modell (z.B. invertiertes Pendel auf einem Wagen).
Anschließend wird das trainierte hybride Modell durch eine Simulation validiert und
mit realen Messdaten verglichen.
"""

### ======================================================================================
### 1. IMPORTE UND GLOBALE KONFIGURATION
### ======================================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Bestimmt, ob eine GPU für das Training verfügbar ist, andernfalls wird die CPU verwendet.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Verwendetes Gerät für das Training: {DEVICE}")


### ======================================================================================
### 2. KONFIGURATION (PARAMETER UND HYPERPARAMETER)
### ======================================================================================
# In diesem Abschnitt sind alle wichtigen Parameter zentral an einer Stelle gebündelt.

CONFIG = {
    "physical_params": {
        "m": 1.2491,    # Masse des Pendels [kg]
        "M": 16.5,      # Masse des Wagens [kg]
        "l": 0.562,     # Länge bis zum Schwerpunkt des Pendels [m]
        "Jp": 0.014623, # Trägheitsmoment des Pendels [kg*m^2]
        "g": 9.81       # Erdbeschleunigung [m/s^2]
    },
    "hyperparams": {
        "batch_size": 100,
        "hidden_size": 10,  # Anzahl der Neuronen in den versteckten Schichten
        "epochs": 200,
        "learning_rate": 1e-4,
        "train_ratio": 0.8  # 80% der Daten für das Training, 20% für die Validierung
    },
    "data_paths": {
        "training_inputs": "Messdaten/inputs.npy",
        "training_targets": "Messdaten/targets.npy",
        "simulation_data": "Messdaten/Verlauf_17.npy"
    },
    "simulation_params": {
        "t_start": 0,
        "t_end": 10,
        "dt": 0.1,
        "const_force_fin": 17.0 # Konstante Eingangskraft für die Simulation [N]
    }
}


### ======================================================================================
### 3. DATENVERARBEITUNG
### ======================================================================================

def load_and_clean_data(inputs_path, targets_path=None):
    """
    Lädt Input- und optional Target-Daten, flacht die Inputs ab und entfernt
    Zeilen, die NaN-Werte enthalten.

    Args:
        inputs_path (str): Pfad zur .npy-Datei mit den Input-Daten.
        targets_path (str, optional): Pfad zur .npy-Datei mit den Target-Daten.

    Returns:
        tuple: Ein Tupel mit den bereinigten Numpy-Arrays (inputs_clean, targets_clean).
               Wenn targets_path None ist, wird (inputs_clean, None) zurückgegeben.
    """
    inputs = np.load(inputs_path)
    # Flacht die Input-Daten von (samples, timesteps, features) zu (samples, timesteps*features) ab.
    inputs = inputs.reshape(inputs.shape[0], -1)

    if targets_path:
        targets = np.load(targets_path)
        # Erstellt eine Maske, um Zeilen zu finden, in denen weder in inputs noch in targets ein NaN vorkommt.
        valid_mask = ~np.isnan(inputs).any(axis=1) & ~np.isnan(targets).any(axis=1)
        targets_clean = targets[valid_mask]
    else:
        valid_mask = ~np.isnan(inputs).any(axis=1)
        targets_clean = None

    inputs_clean = inputs[valid_mask]
    
    print(f"Daten aus '{inputs_path}' geladen.")
    print(f"Anzahl der Datenpunkte vor der Bereinigung: {len(inputs)}")
    print(f"Anzahl der gültigen Datenpunkte nach der Bereinigung: {len(inputs_clean)}")
    
    return inputs_clean, targets_clean

# Lade und bereinige die Trainingsdaten
inputs_train_np, targets_train_np = load_and_clean_data(
    CONFIG["data_paths"]["training_inputs"],
    CONFIG["data_paths"]["training_targets"]
)

# Konvertiere Numpy-Arrays zu PyTorch-Tensoren
# Zustandsvektor z = [x, dx, phi, dphi]
states_tensor = torch.tensor(inputs_train_np[:, 0:4], dtype=torch.float32)
# Externe Kraft F_in
extras_tensor = torch.tensor(inputs_train_np[:, 4:5], dtype=torch.float32)
# Zielwerte [ddx, ddphi]
targets_tensor = torch.tensor(targets_train_np, dtype=torch.float32)

# Erstelle ein PyTorch Dataset und teile es in Trainings- und Validierungssets auf
dataset = TensorDataset(states_tensor, targets_tensor, extras_tensor)
train_size = int(CONFIG["hyperparams"]["train_ratio"] * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Erstelle DataLoader für effizientes Laden der Daten in Batches
train_loader = DataLoader(train_dataset, batch_size=CONFIG["hyperparams"]["batch_size"], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=CONFIG["hyperparams"]["batch_size"])


### ======================================================================================
### 4. MODELLDEFINITION (NEURONALES NETZ UND PHYSIKALISCHE DYNAMIK)
### ======================================================================================

class FrictionNN(nn.Module):
    """
    Ein neuronales Netz zur Approximation einer nichtlinearen Reibungsfunktion
    (entweder Reibkraft Fr oder Reibmoment Mr).
    """
    def __init__(self, input_size=5, hidden_size=CONFIG["hyperparams"]["hidden_size"]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        """Gibt den skalierten Output des Netzes zurück."""
        return self.net(x).squeeze(-1)

def hybrid_dynamics_tensor(states, Fin, model_x, model_phi, params):
    """
    Berechnet die Beschleunigungen (ddx, ddphi) basierend auf dem physikalischen Modell
    und den von den NNs approximierten Reibungseffekten.
    Diese Funktion ist die zentrale Logik und arbeitet mit PyTorch-Tensoren.

    Args:
        states (torch.Tensor): Tensor der Form (batch_size, 4) mit [x, dx, phi, dphi].
        Fin (torch.Tensor): Tensor der Form (batch_size, 1) mit der externen Kraft.
        model_x (FrictionNN): Das trainierte Modell für die Reibkraft Fr.
        model_phi (FrictionNN): Das trainierte Modell für das Reibmoment Mr.
        params (dict): Ein Dictionary mit den physikalischen Parametern.

    Returns:
        torch.Tensor: Ein Tensor der Form (batch_size, 2) mit den berechneten [ddx, ddphi].
    """
    x, dx, phi, dphi = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    Fin_squeezed = Fin.squeeze(1)

    sin_phi = torch.sin(phi)
    cos_phi = torch.cos(phi)

    # Erstelle die Eingabe für die neuronalen Netze
    nn_input = torch.cat([states, Fin], dim=1)
    
    # Prädiziere Reibkraft und Reibmoment
    Fr = model_x(nn_input)
    Mr = model_phi(nn_input)

    # Physische Parameter extrahieren
    m, M, l, Jp, g = params["m"], params["M"], params["l"], params["Jp"], params["g"]

    # Berechnung gemäß den Bewegungsgleichungen
    denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp

    # Zähler für die x-Beschleunigung (ddx)
    numerator_x = ((m * l**2 + Jp) * (Fin_squeezed - Fr - m * l * dphi**2 * sin_phi) +
                   (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
    ddx = numerator_x / denominator

    # Zähler für die phi-Beschleunigung (ddphi)
    numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                     (m * l * cos_phi) * (Fin_squeezed - Fr - m * l * dphi**2 * sin_phi))
    ddphi = numerator_phi / denominator

    return torch.stack([ddx, ddphi], dim=1)


### ======================================================================================
### 5. TRAININGSPROZESS
### ======================================================================================

# Initialisiere die beiden Modelle für Reibkraft und Reibmoment
model_x = FrictionNN().to(DEVICE)
model_phi = FrictionNN().to(DEVICE)

# Definiere die Verlustfunktion und die Optimizer
criterion = nn.MSELoss()
optimizer_x = torch.optim.Adam(model_x.parameters(), lr=CONFIG["hyperparams"]["learning_rate"])
optimizer_phi = torch.optim.Adam(model_phi.parameters(), lr=CONFIG["hyperparams"]["learning_rate"])

# Listen zur Speicherung der Verlustwerte für die spätere Visualisierung
history = {
    'train_loss_x': [], 'train_loss_phi': [],
    'val_loss_x': [], 'val_loss_phi': []
}

print("\n--- Beginne Training ---")
for epoch in range(CONFIG["hyperparams"]["epochs"]):
    # --- Trainingsphase ---
    model_x.train()
    model_phi.train()
    running_loss_x, running_loss_phi = 0.0, 0.0

    for states, targets, extras in train_loader:
        states, targets, extras = states.to(DEVICE), targets.to(DEVICE), extras.to(DEVICE)

        # Berechne die prädizierten Beschleunigungen
        pred_accels = hybrid_dynamics_tensor(states, extras, model_x, model_phi, CONFIG["physical_params"])
        
        # Berechne die Verluste für jede Komponente separat
        loss_x = criterion(pred_accels[:, 0], targets[:, 0])
        loss_phi = criterion(pred_accels[:, 1], targets[:, 1])

        # Zurücksetzen der Gradienten
        optimizer_x.zero_grad()
        optimizer_phi.zero_grad()

        # Da beide Verluste von den Ausgaben beider Modelle abhängen, müssen die
        # Gradienten sorgfältig berechnet werden. `retain_graph=True` sorgt dafür, dass
        # der Rechengraph nach dem ersten backward() nicht gelöscht wird, damit der
        # zweite backward() ebenfalls ausgeführt werden kann.
        loss_x.backward(retain_graph=True)
        loss_phi.backward()

        # Aktualisiere die Gewichte der Modelle
        optimizer_x.step()
        optimizer_phi.step()

        running_loss_x += loss_x.item()
        running_loss_phi += loss_phi.item()

    history['train_loss_x'].append(running_loss_x / len(train_loader))
    history['train_loss_phi'].append(running_loss_phi / len(train_loader))

    # --- Validierungsphase ---
    model_x.eval()
    model_phi.eval()
    running_loss_x, running_loss_phi = 0.0, 0.0
    
    with torch.no_grad():
        for states, targets, extras in val_loader:
            states, targets, extras = states.to(DEVICE), targets.to(DEVICE), extras.to(DEVICE)
            pred_accels = hybrid_dynamics_tensor(states, extras, model_x, model_phi, CONFIG["physical_params"])
            loss_x = criterion(pred_accels[:, 0], targets[:, 0])
            loss_phi = criterion(pred_accels[:, 1], targets[:, 1])
            running_loss_x += loss_x.item()
            running_loss_phi += loss_phi.item()
            
    history['val_loss_x'].append(running_loss_x / len(val_loader))
    history['val_loss_phi'].append(running_loss_phi / len(val_loader))

    if (epoch + 1) % 10 == 0 or (epoch + 1) == CONFIG["hyperparams"]["epochs"]:
        print(f"Epoch {epoch+1:03d}/{CONFIG['hyperparams']['epochs']} | "
              f"Train Loss X: {history['train_loss_x'][-1]:.8f} | "
              f"Val Loss X: {history['val_loss_x'][-1]:.8f} | "
              f"Train Loss Phi: {history['train_loss_phi'][-1]:.8f} | "
              f"Val Loss Phi: {history['val_loss_phi'][-1]:.8f}")

print("--- Training abgeschlossen ---\n")


### ======================================================================================
### 6. VISUALISIERUNG DER TRAININGSVERLUSTE
### ======================================================================================

plt.figure(figsize=(12, 7))
plt.plot(history['train_loss_x'], label="Trainingsverlust - X", color="blue")
plt.plot(history['val_loss_x'], label="Validierungsverlust - X", linestyle='--', color="dodgerblue")
plt.plot(history['train_loss_phi'], label="Trainingsverlust - Phi", color="orange")
plt.plot(history['val_loss_phi'], label="Validierungsverlust - Phi", linestyle='--', color="sandybrown")
plt.xlabel("Epoche")
plt.ylabel("Mittlerer quadratischer Fehler (MSE)")
plt.yscale("log")
plt.title("Trainings- und Validierungsverluste")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.tight_layout()
plt.show()


### ======================================================================================
### 7. VALIDIERUNG DURCH SIMULATION
### ======================================================================================

def simulation_wrapper(t, z, Fin, model_x, model_phi, params):
    """
    Wrapper-Funktion, die die Tensor-basierte Dynamikfunktion für den
    Numpy-basierten `solve_ivp`-Integrator von SciPy nutzbar macht.

    Args:
        t (float): Zeit (wird vom Integrator übergeben, hier nicht verwendet).
        z (np.ndarray): Zustandsvektor [x, dx, phi, dphi].
        Fin (float): Externe Kraft.
        model_x, model_phi: Die trainierten NN-Modelle.
        params: Dictionary mit physikalischen Parametern.

    Returns:
        list: Liste der Ableitungen [dx, ddx, dphi, ddphi].
    """
    # Stelle sicher, dass die Modelle im Evaluationsmodus sind
    model_x.eval()
    model_phi.eval()
    
    # Konvertiere Numpy-Inputs in PyTorch-Tensoren mit Batch-Dimension 1
    z_tensor = torch.tensor([z], dtype=torch.float32, device=DEVICE)
    fin_tensor = torch.tensor([[Fin]], dtype=torch.float32, device=DEVICE)
    
    with torch.no_grad():
        # Berechne Beschleunigungen mit der zentralen Dynamikfunktion
        ddx_ddphi = hybrid_dynamics_tensor(z_tensor, fin_tensor, model_x, model_phi, params)
    
    # Extrahiere Ergebnisse und konvertiere sie zurück zu Numpy
    ddx = ddx_ddphi[0, 0].cpu().numpy()
    ddphi = ddx_ddphi[0, 1].cpu().numpy()
    
    # Gib die Ableitungen des Zustandsvektors als Liste zurück
    dx, dphi = z[1], z[3]
    return [dx, ddx, dphi, ddphi]


print("\n--- Beginne Simulation zur Validierung ---")
try:
    # Lade Messdaten für den Vergleich
    messdaten, _ = load_and_clean_data(CONFIG["data_paths"]["simulation_data"])
    
    # Initialisiere Simulation mit dem ersten Zustand aus den Messdaten
    z0 = messdaten[0, :4]
    print(f"Simulationsstart mit Anfangszustand z0 = {z0}")

    # Definiere den Zeitvektor für die Simulation
    t_eval = np.arange(
        CONFIG["simulation_params"]["t_start"],
        CONFIG["simulation_params"]["t_end"],
        CONFIG["simulation_params"]["dt"]
    )

    # Führe die Integration mit dem hybriden Modell durch
    sol_hybrid = solve_ivp(
        fun=simulation_wrapper,
        t_span=(CONFIG["simulation_params"]["t_start"], CONFIG["simulation_params"]["t_end"]),
        y0=z0,
        method="RK45",
        t_eval=t_eval,
        args=(CONFIG["simulation_params"]["const_force_fin"], model_x, model_phi, CONFIG["physical_params"])
    )

    # Plot der Simulationsergebnisse im Vergleich zu den Messdaten
    num_steps = min(len(messdaten), len(t_eval))
    t_messung = t_eval[:num_steps]
    messdaten_plot = messdaten[:num_steps, :]
    
    labels = ["Position x [m]", "Geschwindigkeit dx [m/s]", "Winkel phi [rad]", "Winkelgeschw. dphi [rad/s]"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i in range(4):
        axes[i].plot(sol_hybrid.t, sol_hybrid.y[i], 'b-', label='Simulierte Trajektorie (Hybridmodell)')
        axes[i].plot(t_messung, messdaten_plot[:, i], 'r--', label='Reale Messdaten')
        axes[i].set_xlabel('Zeit [s]')
        axes[i].set_ylabel(labels[i])
        axes[i].grid(True)
        axes[i].legend()

    fig.suptitle("Vergleich der simulierten Trajektorie mit Messdaten", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

except FileNotFoundError:
    print(f"FEHLER: Messdaten-Datei '{CONFIG['data_paths']['simulation_data']}' nicht gefunden. Simulation wird übersprungen.")
except Exception as e:
    print(f"Ein unerwarteter Fehler während der Simulation ist aufgetreten: {e}")