#!/bin/bash

# Change to the directory where the script is located
cd "$(dirname "$0")"

# Execute the python script using the virtual environment's python directly
.venv/bin/python enrich_prompt.py "$@"
