# User-specific paths
DATA_DIR=/path/to/datasets
OUTPUT_DIR=/path/to/output_dir

DATASET=$1
SEED=$2
SHOTS=$3
CUDA_VISIBLE_DEVICES=$4
BATCH=$5
EP=$6
OPTIM=$7
LR=$8

# custom config
TRAINER=LFA
CFG=${OPTIM}_lr${LR}_B${BATCH}_ep${EP}
DATA=${DATA_DIR}
DIR=${OUTPUT_DIR}/${DATASET}/${TRAINER}/${CFG}_${SHOTS}shots/seed${SEED}

if [ -d "$DIR" ]; then
    echo "Results are available in ${DIR}. Skip this job"
else
    echo "Run this job and save the output to ${DIR}"

    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    DATASET.NUM_SHOTS ${SHOTS}
fi

