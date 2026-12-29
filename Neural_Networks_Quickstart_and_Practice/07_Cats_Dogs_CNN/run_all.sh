#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_name=${SOURCE:-modelscope}
data_args=(--source "$source_name")
if [[ -n ${DATA:-} ]]; then data_args+=(--data "$DATA"); fi
if [[ ${OFFLINE:-0} == 1 ]]; then data_args+=(--offline); fi
python dataset.py "${data_args[@]}" --full
experiments=(minimal augmented enhanced resnet18-scratch resnet18 resnet18-finetune)
prefix=${RUN_PREFIX:-"$source_name-"}
if [[ "$source_name" == modelscope && -z ${RUN_PREFIX:-} ]]; then prefix=""; fi
if [[ "$prefix" == */* ]]; then echo 'RUN_PREFIX 不能包含 /'; exit 1; fi
mkdir -p logs
extra=()
if [[ -n ${EPOCHS:-} ]]; then extra+=(--epochs "$EPOCHS"); fi
for exp in "${experiments[@]}"; do
    name="$prefix$exp"
    { time python -u train.py "${data_args[@]}" --experiment "$exp" --run "$name" \
        --batch-size "${BATCH_SIZE:-32}" --workers "${WORKERS:-0}" "${extra[@]}"; } 2>&1 | tee "logs/$name.log"
done
for exp in "${experiments[@]}"; do
    name="$prefix$exp"
    python evaluate.py --offline --checkpoint "checkpoints/$name/best.pth" \
        --batch-size "${BATCH_SIZE:-32}" | tee "logs/$name-test.log"
done
