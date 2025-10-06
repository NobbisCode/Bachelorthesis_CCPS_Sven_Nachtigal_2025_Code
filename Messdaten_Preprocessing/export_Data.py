# -----------------------------------------------------------------------------
# 1. Import der benötigten Bibliotheken
# -----------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os  # Importiert für robustere Pfad-Erstellung

# -----------------------------------------------------------------------------
# 2. Globale Konfiguration und Parameter
# -----------------------------------------------------------------------------
# Abtastzeit des ursprünglichen Signals in Sekunden
SAMPLING_TIME = 0.001

# Faktor, um den die Daten reduziert werden (Downsampling)
# Ein Faktor von 100 bedeutet, dass nur jeder 100. Datenpunkt verwendet wird.
DOWNSAMPLE_FACTOR = 100

# Definiert das gültige Intervall für die Position 'x'.
# Datenpunkte, deren 'x'-Wert außerhalb dieses Bereichs liegt, werden entfernt.
FILTER_INTERVAL_X = (-0.49, 0.49)

# Schwellenwert für die Kraft 'F_set'. Werte nahe Null werden herausgefiltert.
FILTER_THRESHOLD_F_SET = 1e-3

# Glättungsfenster für die gleitende Mittelwertbildung der abgeleiteten Signale
SMOOTHING_WINDOW = 5

# Basisverzeichnis für die Messdaten
BASE_DIR = "Messdaten"

# -----------------------------------------------------------------------------
# 3. Liste der zu verarbeitenden CSV-Dateien
# -----------------------------------------------------------------------------
# Die Pfade werden betriebssystemunabhängig mit os.path.join erstellt.
FILENAMES = [
    os.path.join(BASE_DIR, "Run1", "Left_Right_17.csv"),
    os.path.join(BASE_DIR, "Run1", "Left_Right_17_1.csv"),
    os.path.join(BASE_DIR, "Run1", "Left_Right_17_2.csv"),
    # ... (füge hier bei Bedarf weitere Dateien hinzu)
    os.path.join(BASE_DIR, "Run2", "Right_Left_17_9.csv"),
    os.path.join(BASE_DIR, "Run2", "Right_Left_18.csv")
]

# -----------------------------------------------------------------------------
# 4. Funktion zur Verarbeitung einer einzelnen Messdatei
# -----------------------------------------------------------------------------
def process_measurement_file(filepath: str) -> pd.DataFrame or None:
    """
    Liest eine einzelne CSV-Messdatei ein, verarbeitet sie und gibt die bereinigten
    Daten als Pandas DataFrame zurück.

    Die Verarbeitung umfasst:
    - Einlesen der Daten und Zuweisung von Spaltennamen.
    - Hinzufügen eines Zeitvektors.
    - Filtern der Daten basierend auf den globalen Konfigurationen.
    - Downsampling zur Reduzierung der Datenmenge.
    - Berechnung und Glättung der ersten und zweiten Ableitungen (Geschwindigkeit, Beschleunigung).
    - Entfernen von Zeilen mit NaN-Werten, die durch die Glättung entstehen.

    Args:
        filepath (str): Der Pfad zur CSV-Datei.

    Returns:
        pd.DataFrame or None: Ein DataFrame mit den verarbeiteten Daten oder None,
                              wenn die Datei nicht gefunden wurde oder leer ist.
    """
    try:
        # Einlesen der CSV-Datei, ignoriere die ersten 30 Zeilen (Header-Infos)
        df = pd.read_csv(filepath, header=None, skiprows=30)
        
        # Wähle nur die letzten drei Spalten aus und benenne sie
        df = df.iloc[:, -3:]
        df.columns = ["F_set", "phi", "x"]

        # Erstelle einen Zeitvektor basierend auf der Abtastrate
        df["Time"] = np.arange(0, len(df) * SAMPLING_TIME, SAMPLING_TIME)

        # Wende die definierten Filter an
        df = df[(df["x"] >= FILTER_INTERVAL_X[0]) & (df["x"] <= FILTER_INTERVAL_X[1])]
        df = df[np.abs(df["F_set"]) > FILTER_THRESHOLD_F_SET]

        # Führe das Downsampling durch
        df_down = df.iloc[::DOWNSAMPLE_FACTOR].reset_index(drop=True)

        # Berechne und glätte die Ableitungen für 'x' und 'phi'
        time_step = DOWNSAMPLE_FACTOR * SAMPLING_TIME
        derivatives = {}
        for signal in ["x", "phi"]:
            # Erste Ableitung (Geschwindigkeit)
            d_signal = f"d{signal}"
            derivatives[d_signal] = np.gradient(df_down[signal], time_step)
            derivatives[d_signal] = pd.Series(derivatives[d_signal]).rolling(window=SMOOTHING_WINDOW, center=True).mean()
            
            # Zweite Ableitung (Beschleunigung)
            dd_signal = f"dd{signal}"
            derivatives[dd_signal] = np.gradient(derivatives[d_signal], time_step)
            derivatives[dd_signal] = pd.Series(derivatives[dd_signal]).rolling(window=SMOOTHING_WINDOW, center=True).mean()
        
        # Füge die berechneten Ableitungen dem DataFrame hinzu
        for key, value in derivatives.items():
            df_down[key] = value

        # Entferne Zeilen mit NaN-Werten, die durch die gleitende Mittelwertbildung entstanden sind
        rows_before = len(df_down)
        df_down.dropna(inplace=True)
        rows_after = len(df_down)
        if rows_before > rows_after:
            print(f"Info für '{os.path.basename(filepath)}': {rows_before - rows_after} Zeilen mit NaN-Werten entfernt.")
            
        return df_down

    except FileNotFoundError:
        print(f"Warnung: Datei '{filepath}' nicht gefunden. Wird übersprungen.")
        return None

# -----------------------------------------------------------------------------
# 5. Hauptskript: Daten laden, verarbeiten, plotten und speichern
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Liste zum Sammeln der verarbeiteten Daten von allen Dateien
    all_processed_data = []

    # Definiere die Signale, die geplottet werden sollen
    signals_to_plot = ["F_set", "x", "dx", "ddx", "phi", "dphi", "ddphi"]

    # Erstelle die Subplots für die Visualisierung
    fig, axs = plt.subplots(len(signals_to_plot), 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Visualisierung der aufbereiteten Messdaten", fontsize=16)

    # Iteriere durch alle Dateinamen und verarbeite jede Datei
    for file in FILENAMES:
        processed_df = process_measurement_file(file)

        # Füge die Daten der Liste hinzu und plotte sie, wenn sie gültig sind
        if processed_df is not None and not processed_df.empty:
            all_processed_data.append(processed_df)
            
            # Plotte jedes Signal in seinem zugewiesenen Subplot
            for i, signal in enumerate(signals_to_plot):
                axs[i].plot(processed_df["Time"], processed_df[signal], alpha=0.7)
                axs[i].set_ylabel(signal)
                axs[i].grid(True)

    # Konfiguriere die finale Plot-Ansicht
    axs[-1].set_xlabel("Zeit [s]")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # Verbinde alle einzelnen DataFrames zu einem großen DataFrame
    if all_processed_data:
        combined_df = pd.concat(all_processed_data, ignore_index=True)

        # Speichere die kombinierten Daten in einer neuen CSV-Datei
        output_path = os.path.join(BASE_DIR, "gesamtdaten_filtered.csv")
        combined_df.to_csv(output_path, index=False)
        
        print(f"\n✅ Gesamtdaten erfolgreich in '{output_path}' gespeichert ({len(combined_df)} Einträge).")
        print(f"Verbleibende NaN-Werte im finalen DataFrame: {combined_df.isnull().sum().sum()}")
    else:
        print("\nKeine Daten zum Speichern vorhanden, da keine Dateien verarbeitet werden konnten.")