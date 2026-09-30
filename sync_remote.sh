#!/usr/bin/env bash
set -euo pipefail

# Run on your laptop. Fill in the VM details and the directory containing the
# Makefile on the VM (its programming/ directory is the bind-mount source).
VM_HOST="root@95.86.4.209"
VM_PORT="40646"
VM_REPO_DIR="/workspace/programming/diffusion-from-scratch/model/"
LOCAL_DIR="/Users/woutvossen/Documents/programming/diffusion-from-scratch/model/"

mkdir -p "$LOCAL_DIR"
rsync -av --progress -e "ssh -p ${VM_PORT}" \
  "${VM_HOST}:${VM_REPO_DIR}" \
  "${LOCAL_DIR}/"
