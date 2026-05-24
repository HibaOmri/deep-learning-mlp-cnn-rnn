import os
import sys
import subprocess

# Reconfigure standard output streams to handle UTF-8 symbols on Windows consoles
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except AttributeError:
    pass

def run_script(script_name):
    print("=" * 70)
    print(f"Exécution de : {script_name}")
    print("=" * 70)
    
    try:
        # Run process and capture output
        process = subprocess.Popen(
            [sys.executable, script_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace'
        )
        
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                # print safely using string encode/decode if needed, or direct print with utf-8 reconfigure
                try:
                    print(output.strip())
                except UnicodeEncodeError:
                    print(output.strip().encode('ascii', errors='replace').decode('ascii'))
                
        rc = process.poll()
        if rc == 0:
            print(f"\n[SUCCÈS] {script_name} s'est exécuté avec succès.\n")
        else:
            print(f"\n[ERREUR] {script_name} a échoué avec le code de retour {rc}.\n")
            
    except Exception as e:
        print(f"\n[ERREUR] Impossible de lancer le script {script_name} : {e}\n")

if __name__ == "__main__":
    print("*" * 70)
    print("EMSI - PROJET DE FIN DE MODULE - DEEP LEARNING")
    print("Script principal exécutable de validation")
    print("*" * 70)
    
    scripts = ["part1_mlp.py", "part2_cnn.py", "part3_rnn.py"]
    
    # Exécution séquentielle de chaque partie
    for script in scripts:
        if os.path.exists(script):
            run_script(script)
        else:
            print(f"[ERREUR] Le fichier {script} est manquant dans le dossier courant.\n")
            
    # Vérification des fichiers générés
    print("=" * 70)
    print("Vérification des livrables expérimentaux générés :")
    print("=" * 70)
    
    expected_outputs = {
        "best_mlp_model.pth": "Poids du meilleur modèle MLP (Partie I)",
        "figures/mlp_loss_curve.png": "Courbe d'apprentissage du MLP (Partie I)",
        "figures/confusion_matrix_mlp.png": "Matrice de confusion du MLP (Partie I)",
        "figures/feature_maps.png": "Cartes de caractéristiques LeNet (Partie II)",
        "figures/rnn_loss_curves.png": "Comparaison des courbes de perte RNN/LSTM/GRU (Partie III)"
    }
    
    missing_count = 0
    for filename, desc in expected_outputs.items():
        if os.path.exists(filename):
            print(f"  [OK] {filename:<25} -> {desc} (Taille: {os.path.getsize(filename)} octets)")
        else:
            print(f"  [X]  {filename:<25} -> {desc} [MANQUANT]")
            missing_count += 1
            
    print("-" * 70)
    if missing_count == 0:
        print("Félicitations ! Tous les fichiers expérimentaux sont présents et à jour.")
    else:
        print(f"Attention : {missing_count} fichier(s) manquant(s). Veuillez vérifier les logs ci-dessus.")
    print("*" * 70)
