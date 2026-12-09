from trl import SFTConfig, SFTTrainer
from unsloth import is_bfloat16_supported

def get_training_args(output_dir="outputs", max_steps=100, max_seq_length=2048, save_steps=0):
    return SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=max_steps,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir=output_dir,
        dataset_text_field="text",
        save_strategy="steps" if save_steps else "no",
        save_steps=save_steps or 500,
        max_length=max_seq_length,
        dataset_num_proc=2,
        packing=False,
    )

def train_model(model, tokenizer, dataset, max_seq_length, max_steps=100, save_steps=0, output_dir="outputs"):
    training_args = get_training_args(output_dir=output_dir, max_steps=max_steps,
                                      max_seq_length=max_seq_length, save_steps=save_steps)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )
    return trainer.train()
