#!/bin/bash -l
## "%j" es el JobID, un numero asignado por el sistema a su proceso
## Runnable either directly (./tools/compute_normalization_stats.sh -- fine
## for a handful of steps, a few minutes) or via `sbatch` for a large step
## range; the #SBATCH lines below are plain comments when run directly.
#SBATCH --job-name=comp_norm         #Nombre del Trabajo
#SBATCH --cluster=fisica           #nombre de los cluster a donde envia a procesar
#SBATCH -wmaxwell               #Nombre del nodo a usar (opcional)
#SBATCH --partition=gpu.cecc            #Particion que contiene maxwell. cpu.cecc NO lo
                                        #contiene, y boltzmann.cpu rechaza con "Invalid qos".
##SBATCH --time=1-01:00:00       #Tiempo que usara los recursos(--time=DD-:HH:MM:SS)
#SBATCH --nodes=1                       #Numberode nodos a usar
#SBATCH --ntasks=1               #CPU por tarea >1 si usa multihilado(threads)
#SBATCH --mem=24G                       #Total de memoria RAM por nodo en Gbytes
#SBATCH --output=/scratchsan/observatorio/juagudeloo/MUISCA/output/synthesis/comp_norm_%j.out
#SBATCH --error=/scratchsan/observatorio/juagudeloo/MUISCA/output/synthesis/comp_norm_%j.err
###SBATCH --mail-type=begin             #Send email when job begins
###SBATCH --mail-type=end               #Send email when job ends
###SBATCH --mail-user=juagudeloo@unal.edu.co

module purge
module load envs/anaconda3
conda activate /homes/observatorio/juagudeloo/.conda/envs/pytorch_jupyter

# Absolute project root. Everything below addresses the repo through it, so this script can
# be submitted from anywhere -- including `cd tools && sbatch compute_normalization_stats.sh`,
# which keeps SLURM from staging the whole repo just to run one job.
MUISCA_ROOT="/scratchsan/observatorio/juagudeloo/MUISCA"
cd "${MUISCA_ROOT}" || exit 1

# ==============================================================================
# NORMALIZATION STATS CONFIGURATION
# ==============================================================================

# Explicit step list -- overrides MIN_STEP/MAX_STEP scanning below. Leave
# empty (STEPS=()) to scan MIN_STEP..MAX_STEP instead.
# Training steps only: fitting the statistics on the validation (150) or test (198) steps
# would leak them into the preprocessing the model learns in.
STEPS=(110 120 130 140)
MIN_STEP=60
MAX_STEP=200
SAVE_INTERVAL=20

USE_CACHE=true
# Leave empty to use compute_normalization_stats.py's default (.muram_cache).
CACHE_DIR=""

# Start from zero (wipes the previous normalization_stats outputs)
CLEAN_START=true
PURGE_CACHE=false

# Resume (optional)
USE_RESUME=false
RESUME_FROM=""

# Optical depth grid: leave USE_EXPLICIT_LOGTAU=false and LOGTAU_MIN/MAX
# empty to use the training grid (45 levels, -3.0 to 1.4).
USE_EXPLICIT_LOGTAU=false
LOGTAU_VALUES=()
LOGTAU_MIN=""
LOGTAU_MAX=""
LOGTAU_STEP=""

# ==============================================================================
# RUN
# ==============================================================================

CMD=(python3 "${MUISCA_ROOT}/scripts/compute_normalization_stats.py"
    --save_interval "${SAVE_INTERVAL}"
)

if [ "${#STEPS[@]}" -gt 0 ]; then
    CMD+=(--steps "${STEPS[@]}")
else
    CMD+=(--min_step "${MIN_STEP}" --max_step "${MAX_STEP}")
fi

if [ -n "${CACHE_DIR}" ]; then
    CMD+=(--cache-dir "${CACHE_DIR}")
fi

if [ "${USE_CACHE}" = false ]; then
    CMD+=(--no_cache)
fi

if [ "${USE_RESUME}" = true ] && [ -n "${RESUME_FROM}" ]; then
    CMD+=(--resume_from "${RESUME_FROM}")
fi

if [ "${USE_EXPLICIT_LOGTAU}" = true ]; then
    CMD+=(--logtau_values "${LOGTAU_VALUES[@]}")
elif [ -n "${LOGTAU_MIN}" ] && [ -n "${LOGTAU_MAX}" ] && [ -n "${LOGTAU_STEP}" ]; then
    CMD+=(--logtau_min "${LOGTAU_MIN}" --logtau_max "${LOGTAU_MAX}" --logtau_step "${LOGTAU_STEP}")
fi

if [ "${CLEAN_START}" = true ]; then
    CMD+=(--clean_start)
fi

if [ "${PURGE_CACHE}" = true ]; then
    CMD+=(--purge_cache)
fi

"${CMD[@]}"

