#!/usr/bin/env bash
# ── Vultr Ubuntu 24.04 — one-shot server bootstrap ──────────────────────────
# Run this as root immediately after first SSH login.
# It installs Docker, hardens the firewall, and creates the app directory.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

echo "=== [1/5] Updating system packages ==="
apt-get update -y && apt-get upgrade -y

echo "=== [2/5] Installing Docker Engine ==="
apt-get install -y ca-certificates curl gnupg lsb-release

install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
    | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu \
  $(lsb_release -cs) stable" \
  | tee /etc/apt/sources.list.d/docker.list > /dev/null

apt-get update -y
apt-get install -y \
    docker-ce \
    docker-ce-cli \
    containerd.io \
    docker-buildx-plugin \
    docker-compose-plugin

systemctl enable --now docker
docker --version
docker compose version

echo "=== [3/5] Configuring firewall (ufw) ==="
ufw allow OpenSSH
ufw allow 80/tcp
# Port 443 reserved for future HTTPS / Let's Encrypt
ufw allow 443/tcp
ufw --force enable
ufw status verbose

echo "=== [4/5] Creating application directory ==="
mkdir -p /opt/pixel2mesh
# Ensure media directories exist so Docker bind-mounts never fail
mkdir -p /opt/pixel2mesh/backend/media/uploads
mkdir -p /opt/pixel2mesh/backend/media/meshes
mkdir -p /opt/pixel2mesh/ml/weights
mkdir -p /opt/pixel2mesh/backend/static/presets
mkdir -p /opt/pixel2mesh/nginx

echo "=== [5/5] Tuning system for PyTorch CPU inference ==="
# Increase file-descriptor limits (large OBJ/GLB files in /media)
cat >> /etc/security/limits.conf <<'EOF'
*    soft nofile 65536
*    hard nofile 65536
EOF

# Bump Docker daemon limits
mkdir -p /etc/docker
cat > /etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "50m",
    "max-file": "3"
  }
}
EOF
systemctl restart docker

echo ""
echo "✅  Server bootstrap complete."
echo "    Next: rsync your project files from your Mac (see DEPLOY.md)."
