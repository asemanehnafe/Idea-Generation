#!/bin/bash

# Jupyter Notebook Multi-Parameter Runner
# Usage: ./run_notebook_with_params.sh <notebook_path> --param1 value1 value2 ... --param2 valueA valueB ...

set -e  # Exit on any error

# Function to display usage
usage() {
    echo "Usage: $0 <notebook_path> --param1 value1 value2 ... --param2 valueA valueB ..."
    echo "Example: $0 my_notebook.ipynb --learning_rate 0.01 0.1 1.0 --batch_size 32 64 128 --epochs 10 20 50"
    echo ""
    echo "Each parameter must be prefixed with '--' and followed by one or more values"
    exit 1
}

# Check if enough arguments are provided
if [ $# -lt 3 ]; then
    usage
fi

NOTEBOOK_PATH="$1"
shift 1  # Remove the notebook path

# Check if notebook exists
if [ ! -f "$NOTEBOOK_PATH" ]; then
    echo "Error: Notebook '$NOTEBOOK_PATH' not found!"
    exit 1
fi

# Check if papermill is installed
if ! command -v papermill &> /dev/null; then
    echo "Error: papermill is required but not installed."
    echo "Install it with: pip install papermill"
    exit 1
fi

# Parse command line arguments
declare -A PARAM_VALUES
CURRENT_PARAM=""
VALUES=()

echo "Parsing parameters..."
for arg in "$@"; do
    if [[ "$arg" == --* ]]; then
        # This is a parameter name
        if [ -n "$CURRENT_PARAM" ]; then
            PARAM_VALUES["$CURRENT_PARAM"]="${VALUES[@]}"
            VALUES=()
        fi
        CURRENT_PARAM="${arg:2}"  # Remove the '--' prefix
    else
        # This is a parameter value
        if [ -z "$CURRENT_PARAM" ]; then
            echo "Error: Value '$arg' found without a parameter name!"
            usage
        fi
        VALUES+=("$arg")
    fi
done

# Add the last parameter
if [ -n "$CURRENT_PARAM" ] && [ ${#VALUES[@]} -gt 0 ]; then
    PARAM_VALUES["$CURRENT_PARAM"]="${VALUES[@]}"
fi

# Check if we have any parameters
if [ ${#PARAM_VALUES[@]} -eq 0 ]; then
    echo "Error: No parameters specified!"
    usage
fi

# Display parameters
echo "Running notebook: $NOTEBOOK_PATH"
echo "Parameters:"
for param in "${!PARAM_VALUES[@]}"; do
    echo "  $param: ${PARAM_VALUES[$param]}"
done
echo "----------------------------------------"

# Create output directory for results
OUTPUT_DIR="notebook_runs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"
echo "Output directory: $OUTPUT_DIR"

# Function to generate all combinations of parameters
generate_combinations() {
    local params=("$@")
    local n=${#params[@]}
    
    if [ $n -eq 0 ]; then
        echo ""
        return
    fi
    
    local first_param="${params[0]}"
    local rest_params=("${params[@]:1}")
    
    local rest_combinations
    rest_combinations=$(generate_combinations "${rest_params[@]}")
    
    if [ -z "$rest_combinations" ]; then
        for value in ${PARAM_VALUES[$first_param]}; do
            echo "$first_param=$value"
        done
    else
        while IFS= read -r combination; do
            for value in ${PARAM_VALUES[$first_param]}; do
                echo "$first_param=$value $combination"
            done
        done <<< "$rest_combinations"
    fi
}

# Get all parameter names
PARAM_NAMES=("${!PARAM_VALUES[@]}")

# Generate and run all combinations
echo "Generating parameter combinations..."
COMBINATIONS=$(generate_combinations "${PARAM_NAMES[@]}")
TOTAL_COMBINATIONS=$(echo "$COMBINATIONS" | wc -l)
echo "Total combinations to run: $TOTAL_COMBINATIONS"
echo "----------------------------------------"

COUNT=1
while IFS= read -r combination; do
    if [ -z "$combination" ]; then
        continue
    fi
    
    echo "[$COUNT/$TOTAL_COMBINATIONS] Running combination: $combination"
    
    # Build papermill command
    PAPERMILL_CMD="papermill '$NOTEBOOK_PATH'"
    
    # Parse the combination into parameter values
    declare -A CURRENT_VALUES
    for pair in $combination; do
        IFS='=' read -r param value <<< "$pair"
        CURRENT_VALUES["$param"]="$value"
    done
    
    # Generate output filename
    OUTPUT_FILE="$OUTPUT_DIR/$(basename "$NOTEBOOK_PATH" .ipynb)"
    for param in "${PARAM_NAMES[@]}"; do
        OUTPUT_FILE="${OUTPUT_FILE}_${param}${CURRENT_VALUES[$param]}"
    done
    OUTPUT_FILE="${OUTPUT_FILE}.ipynb"
    
    # Add parameters to papermill command
    for param in "${PARAM_NAMES[@]}"; do
        PAPERMILL_CMD="$PAPERMILL_CMD -p $param '${CURRENT_VALUES[$param]}'"
    done
    
    PAPERMILL_CMD="$PAPERMILL_CMD '$OUTPUT_FILE' --log-output --progress-bar"
    
    # Execute the command
    echo "Command: $PAPERMILL_CMD"
    eval $PAPERMILL_CMD
    
    # Check if execution was successful
    if [ $? -eq 0 ]; then
        echo "✓ Successfully completed: $OUTPUT_FILE"
    else
        echo "✗ Failed to execute combination: $combination"
        # Optional: uncomment next line to stop on first error
        # exit 1
    fi
    
    echo "----------------------------------------"
    ((COUNT++))
    
done <<< "$COMBINATIONS"

echo "All $TOTAL_COMBINATIONS runs completed!"
echo "Results saved in: $OUTPUT_DIR"