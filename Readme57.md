/root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
这个位置需要安装Qwen2___5-7B-Instruct

## 运行预训练模型

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup accelerate launch train_pre.py \
  --dataset redial \
  --tokenizer /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --model /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --text_tokenizer roberta-base \
  --text_encoder roberta-base \
  --num_train_epochs 5 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --num_warmup_steps 1389 \
  --max_length 200 \
  --prompt_max_length 200 \
  --entity_max_length 32 \
  --learning_rate 5e-4 \
  --output_dir /root/autodl-tmp/FIUP/pre_trained_prompt_qwen \
  > train_pre_llm.log 2>&1 &
tail -f train_pre_llm.log

## 对话训练
nohup accelerate launch train_conv.py \
  --dataset redial \
  --tokenizer /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --model /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --text_tokenizer roberta-base \
  --text_encoder roberta-base \
  --n_prefix_conv 20 \
  --prompt_encoder /root/autodl-tmp/FIUP/src/pre_trained_prompt_qwen/best \
  --num_train_epochs 10 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 32 \
  --num_warmup_steps 6345 \
  --context_max_length 200 \
  --resp_max_length 183 \
  --prompt_max_length 200 \
  --entity_max_length 32 \
  --learning_rate 1e-4 \
  --output_dir /root/autodl-tmp/FIUP/output_conv_qwen \
  > train_conv_llm.log 2>&1 &
tail -f train_conv_llm.log

累积画像
nohup accelerate launch train_conv.py \
  --dataset redial \
  --tokenizer /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --model /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --text_tokenizer roberta-base \
  --text_encoder roberta-base \
  --n_prefix_conv 20 \
  --prompt_encoder /root/autodl-tmp/FIUP/src/pre_trained_prompt_qwen/best \
  --num_train_epochs 10 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 32 \
  --num_warmup_steps 6345 \
  --context_max_length 200 \
  --resp_max_length 183 \
  --prompt_max_length 200 \
  --entity_max_length 32 \
  --learning_rate 1e-4 \
  #--max_gen_len 100 \
  --use_fiup \
  --sentiment_backend textblob \
  --fiup_states_dir /root/autodl-tmp/FIUP/output_conv_qwen/fiup_states \
  --output_dir /root/autodl-tmp/FIUP/output_conv_qwen \
  > train_conv_llm.log 2>&1 &
tail -f train_conv_llm.log

## infer_conv.py（生成对话结果，供推荐任务用）
for split in train valid test; do
  accelerate launch infer_conv.py \
    --dataset redial \
    --split $split \
    --tokenizer /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
    --model /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
    --text_tokenizer roberta-base \
    --text_encoder roberta-base \
    --n_prefix_conv 20 \
    --prompt_encoder /root/autodl-tmp/FIUP/output_conv_qwen/best \
    --per_device_eval_batch_size 8 \
    --context_max_length 200 \
    --resp_max_length 183 \
    --prompt_max_length 200 \
    --entity_max_length 32
done
   #增加回复长度
for split in train valid test; do
  accelerate launch infer_conv.py \
    --dataset redial \
    --split $split \
    --tokenizer /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
    --model /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
    --text_tokenizer roberta-base \
    --text_encoder roberta-base \
    --n_prefix_conv 20 \
    --prompt_encoder /root/autodl-tmp/FIUP/output_conv_qwen/best \
    --per_device_eval_batch_size 4 \
    --context_max_length 128 \
    --resp_max_length 100 \
    --prompt_max_length 128 \
    --entity_max_length 32 \
    --max_gen_len 100
done



## train_rec.py（推荐任务训练，最终评测指标在这里）
nohup accelerate launch train_rec.py \
  --dataset redial_gen \
  --tokenizer /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --model /root/autodl-tmp/models/Qwen/Qwen2___5-7B-Instruct \
  --text_tokenizer roberta-base \
  --text_encoder roberta-base \
  --n_prefix_rec 10 \
  --prompt_encoder /root/autodl-tmp/FIUP/src/pre_trained_prompt_qwen/best \
  --num_train_epochs 5 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 8 \
  --num_warmup_steps 530 \
  --context_max_length 200 \
  --prompt_max_length 200 \
  --entity_max_length 32 \
  --learning_rate 1e-4 \
  --output_dir /root/autodl-tmp/FIUP/output_rec_qwen \
  > train_rec_llm.log 2>&1 &