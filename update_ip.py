import socket
import yaml
import subprocess
import os
import time

def get_current_ip():
    # Crée une connexion UDP (qui ne sera pas réellement établie)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Ne se connecte pas réellement, mais permet d'obtenir l'interface par défaut
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        return ip
    except Exception as e:
        print(f"Erreur lors de la détection de l'IP: {e}")
        return None
    finally:
        s.close()

hostname = "DESKTOP-L8F1F7M.local"
prometheus_config_path = "./prometheus/prometheus.yml"
job_name = "windows"
port = 9182
docker_service = "prometheus"
last_ip_file = "./last_known_ip.txt"

# Vérification du chemin du fichier prometheus.yml
abs_config_path = os.path.abspath(prometheus_config_path)
if not os.path.exists(abs_config_path):
    print(f"Erreur : Le fichier {abs_config_path} n'existe pas")
    exit(1)
print(f"Utilisation du fichier de configuration : {abs_config_path}")

def get_last_known_ip():
    if os.path.exists(last_ip_file):
        with open(last_ip_file, 'r') as f:
            return f.read().strip()
    return None

def save_current_ip(ip):
    with open(last_ip_file, 'w') as f:
        f.write(ip)

def read_yaml_file(file_path):
    with open(file_path, 'r') as f:
        return yaml.safe_load(f)

def write_yaml_file(file_path, data):
    with open(file_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

def verify_yaml_changes(file_path, expected_ip, port):
    config = read_yaml_file(file_path)
    for job in config['scrape_configs']:
        if job['job_name'] == job_name:
            current_target = job['static_configs'][0]['targets'][0]
            expected_target = f"{expected_ip}:{port}"
            if current_target != expected_target:
                print(f"Erreur : La cible n'a pas été mise à jour correctement")
                print(f"Attendu : {expected_target}")
                print(f"Actuel : {current_target}")
                return False
    return True

try:
    ip = get_current_ip()
    if not ip:
        print("Erreur: Impossible de trouver l'adresse IP active")
        exit(1)
    print(f"IP active trouvée : {ip}")
    
    last_ip = get_last_known_ip()
    if last_ip == ip:
        print("L'IP n'a pas changé, aucune action nécessaire")
        exit(0)
        
    # Lecture de la configuration
    config = read_yaml_file(prometheus_config_path)
    print(f"Configuration actuelle : {config}")

    # Mise à jour de la configuration
    for job in config['scrape_configs']:
        if job['job_name'] == job_name:
            old_target = job['static_configs'][0]['targets'][0]
            job['static_configs'][0]['targets'] = [f"{ip}:{port}"]
            print(f"Mise à jour de la cible : {old_target} -> {ip}:{port}")

    # Sauvegarde de la configuration
    write_yaml_file(prometheus_config_path, config)
    print("prometheus.yml mis à jour")

    # Vérification des changements
    if not verify_yaml_changes(prometheus_config_path, ip, port):
        print("Erreur : Les changements n'ont pas été sauvegardés correctement")
        exit(1)

    print(f"Redémarrage de {docker_service}...")
    result = subprocess.run(["docker-compose", "restart", docker_service], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Erreur lors du redémarrage : {result.stderr}")
        exit(1)
    print(f"Sortie de docker-compose : {result.stdout}")

    # Attente pour s'assurer que Prometheus redémarre complètement
    print("Attente de 10 secondes pour le redémarrage complet...")
    time.sleep(10)

    # Vérification que Prometheus est bien redémarré
    check_result = subprocess.run(["docker-compose", "ps", docker_service], capture_output=True, text=True)
    if "Up" not in check_result.stdout:
        print(f"Erreur : {docker_service} ne semble pas être correctement démarré")
        print(f"État actuel : {check_result.stdout}")
        exit(1)

    print(f"{docker_service} redémarré avec succès")
    
    save_current_ip(ip)
    print("Nouvelle IP sauvegardée")

except Exception as e:
    print(f"Erreur: {str(e)}")
    exit(1)
