#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

echo "=========================================================="
echo "   Pixel2Mesh 3D Object Reconstruction Full-Stack Demo    "
echo "=========================================================="
echo "Backend:  http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"
echo "Frontend: http://localhost:5173"
echo "----------------------------------------------------------"
echo "Press Ctrl+C to stop all services."
echo "=========================================================="

# Start backend in background
./run_backend.sh &
BACKEND_PID=$!

# Start frontend
./run_frontend.sh &
FRONTEND_PID=$!

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT INT TERM

wait
