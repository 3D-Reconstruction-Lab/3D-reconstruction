#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT/frontend"

echo "🎨 Starting Pixel2Mesh React Frontend on http://localhost:5173..."
npm run dev -- --host 0.0.0.0
