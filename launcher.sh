#!/usr/bin/env bash
set -euo pipefail

# Usage: ./launcher.sh <lower_bound> <upper_bound> <entity/project/sweep_id>
# Example: ./launcher.sh 0 3 my_entity/offline-to-online-fgh/6qba9q6f

# Check for the correct number of arguments
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <lower_bound> <upper_bound> <entity/project/sweep_id>"
    exit 1
fi

# Read arguments
LOWER_BOUND=$1
UPPER_BOUND=$2
SWEEP_PATH=$3

# Loop over the CUDA devices in the specified range
for ((DEVICE=LOWER_BOUND; DEVICE<=UPPER_BOUND; DEVICE++)); do
    echo "Starting wandb agent on CUDA device $DEVICE with sweep $SWEEP_PATH"
    CUDA_VISIBLE_DEVICES=$DEVICE nohup wandb agent "$SWEEP_PATH" > "wandb_agent_gpu${DEVICE}.log" 2>&1 &
    echo "Process started for CUDA device $DEVICE with PID $!"
done

echo "All processes started."
