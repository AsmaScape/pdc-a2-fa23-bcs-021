#!/usr/bin/env bash
# One-time setup of the cloud VM (Ubuntu 22.04/24.04, e.g. AWS EC2 t3.medium,
# 4 GB RAM, 30 GB disk). Installs Docker, Jenkins LTS (+Java 21), the Kaggle CLI
# and a 2 GB swap file.   Usage:  bash scripts/setup_vm.sh
set -euo pipefail

sudo apt-get update
sudo apt-get install -y ca-certificates curl git python3 python3-venv fontconfig \
                        openjdk-21-jre-headless docker.io

# 2 GB swap: Jenkins + the app + a docker build fit comfortably in 4 GB RAM
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# Jenkins LTS (repository key rotated in Dec 2025 -> jenkins.io-2026.key)
sudo install -d -m 0755 /etc/apt/keyrings
sudo curl -fsSL -o /etc/apt/keyrings/jenkins-keyring.asc \
     https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list >/dev/null
sudo apt-get update
sudo apt-get install -y jenkins

# Kaggle CLI in its own virtualenv, available to every user (incl. jenkins)
sudo python3 -m venv /opt/kaggle
# (six: the Kaggle CLI imports it but does not declare it -> fails on Python 3.14 without it)
sudo /opt/kaggle/bin/pip install -q --upgrade pip kaggle six
sudo ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle

# jenkins (and you) may use docker
sudo usermod -aG docker jenkins
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker
sudo systemctl enable jenkins
sudo systemctl restart jenkins

echo
echo "Done. Log out and back in once (docker group), then open http://<this-vm-ip>:8080"
echo "Initial Jenkins admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword || true
kaggle --version || true
