# -----------------------------------------------------------------------------
# 1. Import der benötigten Bibliotheken
# -----------------------------------------------------------------------------
import pandas as pd
import numpy as np
import os # Importiert für robustere Pfad-Erstellung

# -----------------------------------------------------------------------------
# 2. Konfiguration
# -----------------------------------------------------------------------------
# Basisverzeichnis, in dem die Daten gelesen und gespeichert werden.
BASE_DIR = "Messdaten"

# Dateiname der Eingabedaten.
INPUT_CSV_FILE = os.path.join(BASE_DIR, "gesamtdaten_filtered.csv")

# Dateinamen für die zu speichernden NumPy-Arrays.
OUTPUT_INPUTS_FILE = os.path.join(BASE_DIR, "inputs.npy")
OUTPUT_TARGETS_FILE = os.path.join(BASE_DIR, "targets.npy")

# Definiere die Spaltennamen für die Eingabedaten (Features).
# Diese Spalten werden als Input für ein potenzielles Machine-Learning-Modell verwendet.
INPUT_COLUMNS = ["x", "dx", "phi", "dphi", "F_set"]

# Definiere die Spaltennamen für die Zieldaten (Labels).
# Diese Spalten repräsentieren die Werte, die das Modell vorhersagen soll.
TARGET_COLUMNS = ["ddx", "ddphi"]

# -----------------------------------------------------------------------------
# 3. Hauptskript: Daten laden, umwandeln und speichern
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        # Lade die vorverarbeiteten Daten aus der CSV-Datei in einen DataFrame.
        print(f"Lade Daten aus '{INPUT_CSV_FILE}'...")
        df = pd.read_csv(INPUT_CSV_FILE)

        # Extrahiere die relevanten Spalten und konvertiere sie direkt in NumPy-Arrays.
        # Jeder Zeile des DataFrames wird zu einem Vektor in den Arrays.
        
        # 'inputs' wird ein 2D-Array der Form (Anzahl_Zeilen, Anzahl_Input_Spalten)
        inputs_array = df[INPUT_COLUMNS].to_numpy()
        
        # 'targets' wird ein 2D-Array der Form (Anzahl_Zeilen, Anzahl_Target_Spalten)
        targets_array = df[TARGET_COLUMNS].to_numpy()

        # Sicherheitsüberprüfung: Stelle sicher, dass für jeden Input ein passender Target-Wert existiert.
        assert len(inputs_array) == len(targets_array), \
            "Fehler: Die Anzahl der Input- und Target-Proben stimmt nicht überein!"

        # Speichere die erstellten NumPy-Arrays im .npy-Format.
        # Dieses Format ist sehr effizient für das Speichern und Laden von NumPy-Arrays.
        np.save(OUTPUT_INPUTS_FILE, inputs_array)
        np.save(OUTPUT_TARGETS_FILE, targets_array)

        # Gib eine Erfolgsmeldung mit den Dimensionen der erstellten Arrays aus.
        print(f"\n✅ Daten erfolgreich verarbeitet und gespeichert.")
        print(f"   {len(inputs_array)} Datenpaare (Input/Target) erstellt.")
        print(f"   Input-Array gespeichert unter: '{OUTPUT_INPUTS_FILE}' (Shape: {inputs_array.shape})")
        print(f"   Target-Array gespeichert unter: '{OUTPUT_TARGETS_FILE}' (Shape: {targets_array.shape})")

    except FileNotFoundError:
        print(f"❌ Fehler: Die Datei '{INPUT_CSV_FILE}' wurde nicht gefunden.")
        print("   Stelle sicher, dass das vorherige Skript erfolgreich durchgelaufen ist.")
    except KeyError as e:
        print(f"❌ Fehler: Eine oder mehrere der angegebenen Spalten wurden nicht in der CSV-Datei gefunden: {e}")