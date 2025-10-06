# -*- coding: utf-8 -*-
"""
Dieses Skript trainiert zwei GRU-Netzwerke, um die Reibungskräfte (Fr für den Schlitten,
Mr für das Pendel) eines inversen Pendels auf einem Wagen zu modellieren.
Die gelernten Reibungskräfte werden in die physikalischen Differentialgleichungen
des Systems integriert (hybrides Modell). Anschließend wird das trainierte Modell
verwendet, um das Systemverhalten zu simulieren und mit realen Messdaten zu vergleichen.
"""

# =============================================================================
# 1. IMPORTS UND KONFIGURATION
# =============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from collections import deque

# --- Globale Konfiguration ---
# Trainingsparameter
TRAIN_RATIO = 0.8
BATCH_SIZE = 100
EPOCHS = 10
LEARNING_RATE = 1e-3

# GRU-Modell-Hyperparameter
INPUT_SIZE = 4      # Anzahl der Zustandsvariablen (x, dx, phi, dphi)
HIDDEN_SIZE = 50
NUM_LAYERS = 1
OUTPUT_SIZE = 1     # Jedes Netz sagt eine skalare Reibungskraft voraus
SEQUENCE_LENGTH = 50 # Länge der Sequenzen für das GRU-Gedächtnis

# Physikalische Parameter des Systems
M = 16.5     # Masse des Wagens [kg]
m = 1.2491   # Masse des Pendels [kg]
l = 0.562    # Länge bis zum Schwerpunkt des Pendels [m]
Jp = 0.014623# Trägheitsmoment des Pendels [kg*m^2]
g = 9.81     # Erdbeschleunigung [m/s^2]

# Pfade zu den Datendateien
INPUTS_FILE = "Messdaten/inputs.npy"
TARGETS_FILE = "Messdaten/targets.npy"
SIMULATION_DATA_FILE = 'Messdaten/Verlauf_17.npy'

# Wähle das Rechengerät (GPU, falls verfügbar, sonst CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Verwende Gerät: {DEVICE}")


# =============================================================================
# 2. DATENVERARBEITUNG
# =============================================================================
def prepare_dataloaders(inputs_path, targets_path, train_ratio, batch_size):
    """
    Lädt die Daten, teilt sie in Zustände und Kräfte, berechnet Normalisierungs-
    parameter und erstellt die DataLoader für Training und Validierung.

    Args:
        inputs_path (str): Pfad zur .npy-Datei mit den Eingangssequenzen.
        targets_path (str): Pfad zur .npy-Datei mit den Zielsequenzen (Beschleunigungen).
        train_ratio (float): Anteil der Daten für das Trainingsset.
        batch_size (int): Batch-Größe für die DataLoader.

    Returns:
        tuple: Enthält train_loader, val_loader, state_mean, state_std.
    """
    # Lade die als Sequenzen formatierten .npy-Dateien
    inputs_array = np.load(inputs_path)   # Shape: (Anzahl_Sequenzen, SEQ_LENGTH, 5)
    targets_array = np.load(targets_path) # Shape: (Anzahl_Sequenzen, SEQ_LENGTH, 2)

    # Konvertiere NumPy-Arrays in PyTorch-Tensoren
    inputs_tensor = torch.tensor(inputs_array, dtype=torch.float32)
    targets_tensor = torch.tensor(targets_array, dtype=torch.float32)

    # Trenne den Input-Tensor in Zustände (states) und die externe Kraft (Fin)
    # states_seq -> (x, dx, phi, dphi)
    states_seq = inputs_tensor[:, :, :4]  # Shape: [N, SEQ_LENGTH, 4]
    # Fin_seq -> (F_set)
    fin_seq = inputs_tensor[:, :, 4]      # Shape: [N, SEQ_LENGTH]

    # Berechne Skalierungsparameter (Mittelwert/Standardabweichung) nur auf dem Trainingsdatensatz
    # Dies verhindert Datenlecks (Data Leakage) von der Validierungsmenge in das Training.
    num_train_samples = int(train_ratio * len(inputs_array))
    train_inputs_array = inputs_array[:num_train_samples]

    state_mean = train_inputs_array[:, :, :4].reshape(-1, 4).mean(axis=0)
    state_std = train_inputs_array[:, :, :4].reshape(-1, 4).std(axis=0) + 1e-8 # Epsilon für Stabilität

    # Konvertiere Skalierer in Tensoren und sende sie an das Zielgerät
    state_mean_tensor = torch.tensor(state_mean, dtype=torch.float32).to(DEVICE)
    state_std_tensor = torch.tensor(state_std, dtype=torch.float32).to(DEVICE)

    print(f"Zustands-Mittelwert: {state_mean}")
    print(f"Zustands-Standardabweichung: {state_std}")

    # Erstelle ein PyTorch-TensorDataset
    dataset = TensorDataset(states_seq, fin_seq, targets_tensor)

    # Teile den Datensatz in Trainings- und Validierungssets auf
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Erstelle die DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    return train_loader, val_loader, state_mean_tensor, state_std_tensor


# =============================================================================
# 3. MODELLDEFINITION
# =============================================================================
class FrictionGRUNet(nn.Module):
    """
    Ein rekurrierendes neuronales Netz (GRU), das aus einer Sequenz von
    Systemzuständen eine Sequenz von Reibungskräften vorhersagt.
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(FrictionGRUNet, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # GRU-Schicht: `batch_first=True` erwartet Input der Form [Batch, Sequenzlänge, Features]
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)

        # Vollverknüpfte Schicht, die den Output der GRU auf die Reibkraft abbildet
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Definiert den Forward-Pass des Modells.
        Args:
            x (torch.Tensor): Input-Tensor der Form [Batch, Sequenzlänge, Input_Size].
        Returns:
            torch.Tensor: Output-Tensor der Form [Batch, Sequenzlänge, Output_Size].
        """
        # Forward-Pass durch die GRU. Der Hidden State wird standardmäßig mit Nullen initialisiert.
        # gru_out enthält die Hidden States für jeden Zeitschritt der Sequenz.
        gru_out, _ = self.gru(x)

        # Die vollverknüpfte Schicht wird auf den Output jedes Zeitschritts angewendet.
        out = self.fc(gru_out)
        return out


# =============================================================================
# 4. PHYSIK-INFORMIERTE DYNAMIK
# =============================================================================
def make_hybrid_dynamics(Fin, Fr, Mr):
    """
    Erstellt eine Funktion, die die Differentialgleichungen (DGLs) des Systems
    berechnet, basierend auf der externen Kraft (Fin) und den von den NNs
    vorhergesagten Reibungskräften (Fr, Mr).

    Args:
        Fin (torch.Tensor): Externe Kraft auf den Wagen.
        Fr (torch.Tensor): Vorhergesagte Reibungskraft des Wagens.
        Mr (torch.Tensor): Vorhergesagtes Reibungsmoment des Pendels.

    Returns:
        function: Eine Funktion, die den Zustandsvektor `z` als Eingabe nimmt
                  und dessen zeitliche Ableitung `dz/dt` zurückgibt.
    """
    def dynamics(z):
        # Entpacke den Zustandsvektor z = [x, dx, phi, dphi]
        x, dx, phi, dphi = z[:, 0], z[:, 1], z[:, 2], z[:, 3]
        sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

        # Berechnung der Beschleunigungen ddx und ddphi gemäß den DGLs des Systems
        denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp

        numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                       (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
        ddx = numerator_x / denominator

        numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                         (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
        ddphi = numerator_phi / denominator

        # Kombiniere die Ableitungen zum Vektor dz/dt
        dzdt = torch.stack([dx, ddx, dphi, ddphi], dim=1)
        return dzdt
    return dynamics


# =============================================================================
# 5. TRAININGS- UND VALIDIERUNGSFUNKTIONEN
# =============================================================================
def run_training(train_loader, val_loader, state_mean, state_std):
    """
    Führt den gesamten Trainings- und Validierungsprozess durch.

    Args:
        train_loader (DataLoader): DataLoader für die Trainingsdaten.
        val_loader (DataLoader): DataLoader für die Validierungsdaten.
        state_mean (torch.Tensor): Mittelwert-Tensor zur Normalisierung.
        state_std (torch.Tensor): Standardabweichungs-Tensor zur Normalisierung.

    Returns:
        tuple: Die trainierten Modelle (NN_net_sled, NN_net_pend) und die Loss-Historie.
    """
    # --- Modelle, Verlustfunktion und Optimierer instanziieren ---
    # Modell für Schlittenreibung Fr
    NN_net_sled = FrictionGRUNet(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE).to(DEVICE)
    # Modell für Pendelreibung Mr
    NN_net_pend = FrictionGRUNet(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer_sled = torch.optim.Adam(NN_net_sled.parameters(), lr=LEARNING_RATE)
    optimizer_pend = torch.optim.Adam(NN_net_pend.parameters(), lr=LEARNING_RATE)

    history = {
        'train_loss_sled': [], 'train_loss_pend': [],
        'val_loss_sled': [], 'val_loss_pend': []
    }

    print("Starte Training...")
    for epoch in range(EPOCHS):
        # --- Trainingsphase ---
        NN_net_sled.train()
        NN_net_pend.train()
        running_loss_sled, running_loss_pend = 0.0, 0.0

        for xb_seq, fb_seq, ab_seq in train_loader:
            xb_seq, fb_seq, ab_seq = xb_seq.to(DEVICE), fb_seq.to(DEVICE), ab_seq.to(DEVICE)

            # Normalisiere die Input-Sequenz
            input_seq_norm = (xb_seq - state_mean) / state_std

            # Reibungskräfte für die gesamte Sequenz vorhersagen
            pred_Fr_seq = NN_net_sled(input_seq_norm)
            pred_Mr_seq = NN_net_pend(input_seq_norm)

            # Tensoren für die DGL "flachklopfen" (jede Sequenz in einzelne Zeitschritte auflösen)
            num_elements = xb_seq.shape[0] * xb_seq.shape[1]
            xb_flat = xb_seq.reshape(num_elements, 4)
            fb_flat = fb_seq.reshape(num_elements)
            ab_flat = ab_seq.reshape(num_elements, 2)
            pred_Fr_flat = pred_Fr_seq.reshape(num_elements)
            pred_Mr_flat = pred_Mr_seq.reshape(num_elements)

            # Beschleunigungen mit der DGL berechnen
            dynamics_fn = make_hybrid_dynamics(fb_flat, pred_Fr_flat, pred_Mr_flat)
            pred_dzdt = dynamics_fn(xb_flat)
            pred_accel = pred_dzdt[:, [1, 3]]  # Nur ddx und ddphi extrahieren

            # Verlust berechnen
            loss_sled = criterion(pred_accel[:, 0], ab_flat[:, 0])
            loss_pend = criterion(pred_accel[:, 1], ab_flat[:, 1])
            total_loss = loss_sled + loss_pend

            # Backpropagation
            optimizer_sled.zero_grad()
            optimizer_pend.zero_grad()
            total_loss.backward()
            optimizer_sled.step()
            optimizer_pend.step()

            running_loss_sled += loss_sled.item()
            running_loss_pend += loss_pend.item()

        history['train_loss_sled'].append(running_loss_sled / len(train_loader))
        history['train_loss_pend'].append(running_loss_pend / len(train_loader))

        # --- Validierungsphase ---
        NN_net_sled.eval()
        NN_net_pend.eval()
        val_loss_sled, val_loss_pend = 0.0, 0.0
        with torch.no_grad():
            for xb_seq, fb_seq, ab_seq in val_loader:
                xb_seq, fb_seq, ab_seq = xb_seq.to(DEVICE), fb_seq.to(DEVICE), ab_seq.to(DEVICE)

                input_seq_norm = (xb_seq - state_mean) / state_std
                pred_Fr_seq = NN_net_sled(input_seq_norm)
                pred_Mr_seq = NN_net_pend(input_seq_norm)

                num_elements = xb_seq.shape[0] * xb_seq.shape[1]
                xb_flat = xb_seq.reshape(num_elements, 4)
                fb_flat = fb_seq.reshape(num_elements)
                ab_flat = ab_seq.reshape(num_elements, 2)
                pred_Fr_flat = pred_Fr_seq.reshape(num_elements)
                pred_Mr_flat = pred_Mr_seq.reshape(num_elements)

                dynamics_fn = make_hybrid_dynamics(fb_flat, pred_Fr_flat, pred_Mr_flat)
                pred_dzdt = dynamics_fn(xb_flat)
                pred_accel = pred_dzdt[:, [1, 3]]

                val_loss_sled += criterion(pred_accel[:, 0], ab_flat[:, 0]).item()
                val_loss_pend += criterion(pred_accel[:, 1], ab_flat[:, 1]).item()

        history['val_loss_sled'].append(val_loss_sled / len(val_loader))
        history['val_loss_pend'].append(val_loss_pend / len(val_loader))

        # Gib den Fortschritt aus
        print(f"Epoche {epoch+1}/{EPOCHS} | "
              f"Train Sled: {history['train_loss_sled'][-1]:.8f} | "
              f"Train Pend: {history['train_loss_pend'][-1]:.8f} | "
              f"Val Sled: {history['val_loss_sled'][-1]:.8f} | "
              f"Val Pend: {history['val_loss_pend'][-1]:.8f}")

    return NN_net_sled, NN_net_pend, history

def plot_loss(history):
    """Zeichnet die Trainings- und Validierungsverluste."""
    plt.figure(figsize=(12, 7))
    plt.plot(history['train_loss_sled'], label="Trainingsverlust - Schlitten (Fr)", color="tab:blue")
    plt.plot(history['val_loss_sled'], label="Validierungsverlust - Schlitten (Fr)", linestyle='--', color="tab:blue")
    plt.plot(history['train_loss_pend'], label="Trainingsverlust - Pendel (Mr)", color="tab:orange")
    plt.plot(history['val_loss_pend'], label="Validierungsverlust - Pendel (Mr)", linestyle='--', color="tab:orange")
    plt.xlabel("Epoche")
    plt.ylabel("Mittlerer quadratischer Fehler (MSE)")
    plt.yscale("log")
    plt.title("Trainings- und Validierungsverluste")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.show()


# =============================================================================
# 6. SIMULATIONSKLASSE
# =============================================================================
class RNNSimulator:
    """
    Kapselt die Logik für die schrittweise Simulation des Systems mit den
    trainierten GRU-Modellen.
    """
    def __init__(self, nn_sled, nn_pend, sequence_length, norm_mean, norm_std, train_sequences=None):
        self.nn_sled = nn_sled
        self.nn_pend = nn_pend
        self.seq_len = sequence_length
        self.device = next(nn_sled.parameters()).device
        self.norm_mean = norm_mean.cpu() # Normalisierung auf der CPU
        self.norm_std = norm_std.cpu()

        # `deque` ist eine effiziente Datenstruktur für das "Gedächtnis".
        # Es entfernt automatisch die ältesten Einträge, wenn neue hinzukommen.
        self.history = deque(maxlen=self.seq_len)
        self.train_sequences = train_sequences

    def _normalize(self, x):
        """Normalisiert einen Zustandsvektor."""
        return (x - self.norm_mean) / self.norm_std

    def warm_up(self, z0, use_training_seq=True):
        """
        Initialisiert den internen Zustand (die History) des GRU-Modells,
        um stabile Anfangsvorhersagen zu gewährleisten.
        """
        self.history.clear()
        initial_states = None

        if use_training_seq and self.train_sequences is not None:
            print("Verwende zufällige Trainingssequenz für den Warm-up...")
            # Wähle eine zufällige Sequenz aus den Trainingsdaten
            idx = np.random.randint(0, self.train_sequences.shape[0])
            initial_states = self.train_sequences[idx] # Shape: [SEQ_LEN, 4]
        else:
            print(f"Verwende wiederholten Anfangszustand für den Warm-up ({self.seq_len} Schritte)...")
            initial_state_tensor = torch.tensor(z0, dtype=torch.float32)
            # Wiederhole den Anfangszustand, um eine Sequenz zu füllen
            initial_states = initial_state_tensor.unsqueeze(0).repeat(self.seq_len, 1)

        # Fülle die History mit den normalisierten Zuständen
        for state in initial_states:
            self.history.append(self._normalize(state))
        print("Warm-up abgeschlossen.")

    def simulation_step(self, t, z, Fin):
        """
        Führt einen einzelnen Simulationsschritt aus. Diese Methode wird von
        `solve_ivp` für jeden Zeitschritt aufgerufen.

        Args:
            t (float): Aktueller Zeitpunkt (von solve_ivp bereitgestellt).
            z (np.array): Aktueller Zustandsvektor [x, dx, phi, dphi].
            Fin (float): Externe Kraft.

        Returns:
            list: Die Ableitung des Zustandsvektors [dx, ddx, dphi, ddphi].
        """
        # 1. Aktuellen Zustand normalisieren und zur History hinzufügen
        current_input_tensor = torch.tensor(z, dtype=torch.float32)
        current_input_norm = self._normalize(current_input_tensor)
        self.history.append(current_input_norm)

        # 2. Die Sequenz für die Modellvorhersage vorbereiten
        #    - deque in einen Tensor umwandeln
        #    - Batch-Dimension hinzufügen -> [1, seq_len, features]
        sequence_tensor = torch.stack(list(self.history)).unsqueeze(0).to(self.device)

        # 3. Reibungskräfte mit den GRU-Modellen vorhersagen
        with torch.no_grad():
            pred_Fr_seq = self.nn_sled(sequence_tensor)
            pred_Mr_seq = self.nn_pend(sequence_tensor)

            # Nur die Vorhersage für den *letzten* Zeitschritt ist relevant
            Fr = pred_Fr_seq[0, -1, 0].cpu().item()
            Mr = pred_Mr_seq[0, -1, 0].cpu().item()

        # 4. Physikalische DGLs mit den vorhergesagten Reibungskräften berechnen
        #    (Hier wird NumPy verwendet, da solve_ivp damit arbeitet)
        x, dx, phi, dphi = z
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)

        denominator = (M + m * sin_phi**2) * m * l**2 + (M + m) * Jp
        numerator_x = ((m * l**2 + Jp) * (Fin - Fr - m * l * dphi**2 * sin_phi) +
                       (m * l * cos_phi) * (m * l * g * sin_phi - Mr))
        ddx = numerator_x / denominator
        numerator_phi = ((M + m) * (m * l * g * sin_phi - Mr) +
                         (m * l * cos_phi) * (Fin - Fr - m * l * dphi**2 * sin_phi))
        ddphi = numerator_phi / denominator

        return [dx, ddx, dphi, ddphi]


# =============================================================================
# 7. HAUPTSKRIPT
# =============================================================================
if __name__ == "__main__":
    # --- 1. Daten laden und vorbereiten ---
    train_loader, val_loader, state_mean, state_std = prepare_dataloaders(
        INPUTS_FILE, TARGETS_FILE, TRAIN_RATIO, BATCH_SIZE
    )

    # --- 2. Modelle trainieren ---
    nn_sled, nn_pend, history = run_training(train_loader, val_loader, state_mean, state_std)
    plot_loss(history)

    # --- 3. Simulation vorbereiten und durchführen ---
    print("\nStarte Simulation mit trainiertem Modell...")
    # Lade Messdaten für den Vergleich
    try:
        messdaten = np.load(SIMULATION_DATA_FILE)
        messdaten = messdaten.reshape(messdaten.shape[0], -1)
        # Entferne Zeilen mit NaN-Werten
        messdaten = messdaten[~np.isnan(messdaten).any(axis=1)]
        print("Messdaten für Simulation erfolgreich geladen.")
    except FileNotFoundError:
        print(f"Fehler: Simulationsdaten '{SIMULATION_DATA_FILE}' nicht gefunden. Überspringe Simulation.")
        messdaten = None

    if messdaten is not None:
        # Extrahiere Startzustand z0 aus der ersten Zeile der Messdaten
        z0 = messdaten[0, :4]
        print(f"Simulation startet mit z0 = {z0}")

        # Erstelle Instanz des Simulators
        # Lade eine Kopie der Trainingssequenzen, um den Simulator aufzuwärmen
        inputs_array = np.load("Messdaten/inputs.npy")
        inputs_seq_tensor = torch.tensor(inputs_array, dtype=torch.float32)
        train_sequences_for_sim = inputs_seq_tensor[:, :, :4]

        simulator = RNNSimulator(
            nn_sled, nn_pend, SEQUENCE_LENGTH,
            state_mean, state_std, train_sequences=train_sequences_for_sim
        )
        simulator.warm_up(z0, use_training_seq=True)

        # Definiere Simulationszeit und konstanten Kraft-Input
        t_start, t_end, dt = 0, 10, 0.1
        t_eval = np.arange(t_start, t_end, dt)
        Fin_const = 17.0 # Konstanter Kraft-Input

        # Starte die Integration mit `solve_ivp`
        sol_hybrid = solve_ivp(
            fun=simulator.simulation_step,
            t_span=(t_start, t_end),
            y0=z0,
            t_eval=t_eval,
            method="RK45",
            args=(Fin_const,)
        )

        # --- 4. Ergebnisse plotten ---
        print("Plotte Simulationsergebnisse...")
        labels = ["x [m]", "dx [m/s]", "phi [rad]", "dphi [rad/s]"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        axes = axes.flatten()

        # Schneide Messdaten auf die Länge des Simulationszeitraums zu
        num_steps = min(len(messdaten), len(t_eval))
        t_messung = t_eval[:num_steps]
        messdaten_plot = messdaten[:num_steps, :]

        for i in range(4):
            ax = axes[i]
            ax.plot(sol_hybrid.t, sol_hybrid.y[i], 'b-', label='Hybrides Modell (Simulation)')
            ax.plot(t_messung, messdaten_plot[:, i], 'r--', label='Messdaten (Real)')
            ax.set_ylabel(labels[i])
            ax.grid(True)
            ax.legend()
        axes[2].set_xlabel('Zeit [s]')
        axes[3].set_xlabel('Zeit [s]')

        fig.suptitle(f'Vergleich von Simulation und Messdaten (Fin = {Fin_const} N)', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()