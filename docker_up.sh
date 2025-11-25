#!/bin/bash

CONTAINER_NAME="determined_kepler"

# Usage function
usage() {
  echo "Usage: $0 --container_name <container_name>"
  exit 1
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --container_name)
      CONTAINER_NAME="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      usage
      ;;
  esac
done

# Check if required argument is provided
if [[ -z "$CONTAINER_NAME" ]]; then
  echo "Error: Missing required argument --container_name"
  usage
fi

# Stop the container
echo "Stopping the container: $CONTAINER_NAME"
docker stop "$CONTAINER_NAME"

# Start the container
echo "Starting the container: $CONTAINER_NAME"
docker start "$CONTAINER_NAME"

# Execute a command inside the container
echo "Executing command inside the container: $CONTAINER_NAME"
docker exec -it "$CONTAINER_NAME" /bin/bash -c "streamlit run RF_engine_.py --server.port 8501"
