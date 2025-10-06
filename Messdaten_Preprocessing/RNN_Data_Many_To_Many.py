# -*- coding: utf-8 -*-
"""
Dieses Skript dient der Vorverarbeitung von Zeitreihendaten aus einer CSV-Datei.
Es wandelt eine kontinuierliche Aufzeichnung von Messwerten in überlappende
Sequenzen fester Länge um. Dieser "Sliding Window"-Ansatz ist eine typische
Vorbereitung für das Training von rekurrente neuronalen Netzen (RNNs, LSTMs etc.),
die sequentielle Daten als Eingabe erwarten. Das Ergebnis wird in Form von
.npy-Dateien gespeichert.
"""

### ======================================================================================
### 1. IMPORTE
### ======================================================================================
import pandas as pd
import numpy as np

### ======================================================================================
### 2. KONFIGURATION
### ======================================================================================
# Hier werden alle wichtigen Parameter zentral definiert.

CONFIG = {
    "input_filepath": "Messdaten/gesamtdaten_filtered.csv",
    "output_path_inputs": "Messdaten/inputs.npy",
    "output_path_targets": "Messdaten/targets.npy",
    "sequence_length": 50,  # Die Länge n jeder einzelnen Sequenz (Anzahl der Zeitschritte)
    "input_features": ["x", "dx", "phi", "dphi", "F_set"], # Spalten für die Eingabedaten
    "target_features": ["ddx", "ddphi"] # Spalten für die Zieldaten
}

### ======================================================================================
### 3. FUNKTION ZUR SEQUENZERSTELLUNG
### ======================================================================================

def create_sequences(data_df, config):
    """
    Erstellt überlappende Sequenzen aus einem DataFrame.

    Diese Funktion nimmt einen DataFrame mit Zeitreihendaten und erzeugt daraus
    Input- und Target-Sequenzen basierend auf der "Sliding Window"-Methode.
    
    Args:
        data_df (pd.DataFrame): Der DataFrame, der die Rohdaten enthält.
        config (dict): Ein Konfigurations-Dictionary, das Parameter wie 
                       `sequence_length`, `input_features` und `target_features` enthält.

    Returns:
        tuple[np.ndarray, np.ndarray] or tuple[None, None]: 
        Ein Tupel, das (input_sequences, target_sequences) als NumPy-Arrays enthält.
        Gibt (None, None) zurück, wenn nicht genügend Daten vorhanden sind.
    """
    n = config["sequence_length"]
    
    # Konvertiere die relevanten Spalten in NumPy-Arrays für eine effiziente Verarbeitung
    source_inputs = data_df[config["input_features"]].to_numpy()
    source_targets = data_df[config["target_features"]].to_numpy()

    # Überprüfen, ob genügend Daten für mindestens eine Sequenz vorhanden sind
    if len(source_inputs) < n:
        print(f"Fehler: Nicht genügend Daten ({len(source_inputs)} Zeilen), "
              f"um eine Sequenz der Länge {n} zu erstellen.")
        return None, None

    # Leere Listen zum Sammeln der erstellten Sequenzen
    input_sequences = []
    target_sequences = []

    # Iteriere über die Daten mit einem "gleitenden Fenster" (Sliding Window)
    # Die Schleife stoppt, sobald das Fenster über das Ende der Daten hinausragen würde.
    for i in range(len(source_inputs) - n + 1):
        # Extrahiere ein Fenster der Länge n für die Inputs
        input_window = source_inputs[i : i + n]
        input_sequences.append(input_window)

        # Extrahiere das entsprechende Fenster der Länge n für die Targets
        target_window = source_targets[i : i + n]
        target_sequences.append(target_window)

    # Konvertiere die Listen von Arrays in ein einziges, mehrdimensionales NumPy-Array
    return np.array(input_sequences), np.array(target_sequences)


### ======================================================================================
### 4. HAUPTSKRIPT: DATEN LADEN, VERARBEITEN UND SPEICHERN
### ======================================================================================

def main():
    """
    Hauptfunktion, die den gesamten Prozess steuert.
    """
    print("--- Starte Datenvorverarbeitung für Sequenzerstellung ---")

    # --- Daten laden ---
    try:
        df = pd.read_csv(CONFIG["input_filepath"])
        print(f"Datei '{CONFIG['input_filepath']}' erfolgreich geladen.")
    except FileNotFoundError:
        print(f"WARNUNG: Datei '{CONFIG['input_filepath']}' nicht gefunden.")
        # Erstelle einen Dummy-DataFrame, falls die Datei nicht existiert, um das Skript testbar zu machen
        num_dummy_rows = 200
        all_columns = CONFIG["input_features"] + CONFIG["target_features"]
        df = pd.DataFrame(np.random.randn(num_dummy_rows, len(all_columns)), columns=all_columns)
        print(f"Ein Dummy-DataFrame mit {num_dummy_rows} Zeilen wurde zur Demonstration erstellt.")

    # --- Sequenzen erstellen ---
    inputs, targets = create_sequences(df, CONFIG)

    # Führe den restlichen Code nur aus, wenn die Sequenzerstellung erfolgreich war
    if inputs is not None and targets is not None:
        # --- Daten speichern ---
        np.save(CONFIG["output_path_inputs"], inputs)
        np.save(CONFIG["output_path_targets"], targets)
        print(f"Daten erfolgreich gespeichert unter:\n  -> {CONFIG['output_path_inputs']}\n  -> {CONFIG['output_path_targets']}")

        # --- Ausgabe zur Überprüfung ---
        print(f"\nErfolgreich {len(inputs)} Sequenzen mit der Länge {CONFIG['sequence_length']} erstellt.")
        print(f"Shape der Inputs: {inputs.shape}")  # Erwartet: (Anzahl_Sequenzen, Sequenzlänge, Anzahl_Input_Features)
        print(f"Shape der Targets: {targets.shape}") # Erwartet: (Anzahl_Sequenzen, Sequenzlänge, Anzahl_Target_Features)

        # --- Logik-Verifizierung ---
        # Vergleiche die erste erstellte Target-Sequenz mit dem entsprechenden Abschnitt aus den Rohdaten
        print("\n--- Verifizierung ---")
        first_target_slice_from_source = df[CONFIG["target_features"]].to_numpy()[0:CONFIG['sequence_length']]
        # np.allclose prüft auf elementweise Gleichheit mit einer Toleranz für Fließkommazahlen
        is_identical = np.allclose(targets[0], first_target_slice_from_source)
        
        if is_identical:
            print(f"✅ Test bestanden: Die erste Ziel-Sequenz entspricht den ersten {CONFIG['sequence_length']} Zielwerten der Quelldaten.")
        else:
            print(f"❌ Test fehlgeschlagen: Die erste Ziel-Sequenz stimmt nicht mit den Quelldaten überein.")
            print("\nErstes Element aus 'targets':\n", targets[0])
            print(f"\nErste {CONFIG['sequence_length']} Elemente aus Quelldaten:\n", first_target_slice_from_source)

# Führe das Hauptskript aus
if __name__ == "__main__":
    main()