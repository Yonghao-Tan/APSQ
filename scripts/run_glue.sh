# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
TASK_NAME=RTE
GLUE_DIR=./glue_data/${TASK_NAME}
TEACHER_MODEL_DIR=./models/bert_base_uncased_pretrained_model/bert-base-uncased-${TASK_NAME}
STUDENT_MODEL_DIR=./models/bert_base_uncased_pretrained_model/bert-base-uncased-${TASK_NAME}
VOCAB_DIR=./models/bert_base_uncased_pretrained_model/bert-base-uncased-${TASK_NAME}

gs=4
Tt=16
Tn=8
Tm=8
use_psum=1
if [ $use_psum -eq 1 ]; then
  OUTPUT_DIR=./outputs_psum/bert_glue_quant_psum_gs_${gs}_${Tt}_${Tn}_${Tm}
else
  OUTPUT_DIR=./outputs_psum/bert_glue_quant_psum_baseline
fi
if [ $Tn -eq 32 ]; then
  eval_batch_size=1024
  batch_size=8
elif [ $Tn -eq 16 ]; then
  eval_batch_size=1024
  batch_size=8
elif [ $Tn -eq 8 ]; then
  eval_batch_size=1024
  batch_size=4
else
  echo "Unsupported Tn value: $Tn"
  exit 1
fi
if [ "$TASK_NAME" = "CoLA" ]; then
  batch_size=$((batch_size * 2))
fi

eval_step=200
if [ "$TASK_NAME" = "STS-B" ]; then
  eval_step=100
elif [ "$TASK_NAME" = "CoLA" ]; then
  eval_step=100
elif [ "$TASK_NAME" = "RTE" ]; then
  eval_step=50
elif [ "$TASK_NAME" = "QNLI" ]; then
  eval_step=200
elif [ "$TASK_NAME" = "MNLI" ]; then
  eval_step=200
elif [ "$TASK_NAME" = "MRPC" ]; then
  eval_step=50
fi

mode=psum
wbits=8
abits=8
JOB_ID=W${wbits}A${abits}
echo $TASK_NAME
echo $GLUE_DIR
echo $TEACHER_MODEL_DIR
echo $STUDENT_MODEL_DIR
echo $mode
echo $JOB_ID

if [ $gs -eq 1 ]; then
  gpu=1
elif [ $gs -eq 2 ]; then
  gpu=3
elif [ $gs -eq 3 ]; then
  gpu=4
elif [ $gs -eq 4 ]; then
  gpu=5
fi

export CUDA_VISIBLE_DEVICES=2
python quant_task_distill_glue.py \
    --data_dir ${GLUE_DIR} \
    --job_id ${JOB_ID} \
    --warmup_proportion 0.1 \
    --eval_step ${eval_step} \
    --distill_attn \
    --distill_rep \
    --distill_logit \
    --output_dir ${OUTPUT_DIR}/${TASK_NAME}/${JOB_ID} \
    --task_name $TASK_NAME \
    --teacher_model ${TEACHER_MODEL_DIR} \
    --student_model ${STUDENT_MODEL_DIR} \
    --vocab_dir ${VOCAB_DIR} \
    --mode ${mode} \
    --gs ${gs} \
    --Tt ${Tt} \
    --Tn ${Tn} \
    --Tm ${Tm} \
    --use_psum ${use_psum} \
    --weight_decay 0.01 \
    --eval_batch_size ${eval_batch_size} \
    --batch_size ${batch_size} \
    --learnable_scaling \
    --init_scale \
    --learning_rate 1e-5 \