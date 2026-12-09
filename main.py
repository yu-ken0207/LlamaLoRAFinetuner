import argparse
from llama_model import LlamaModel
from dataset_loader import DatasetLoader
from trainer_utils import train_model

def main():
    # 設定 argparse 並加入預設值
    parser = argparse.ArgumentParser(description="Train Llama Model with Dataset")
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", 
        help="Name of the model (default: unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit)"
    )
    parser.add_argument(
        "--dataset_name", 
        type=str, 
        default="AISPIN/shiji-70liezhuan", 
        help="Name of the dataset (default: AISPIN/shiji-70liezhuan)"
    )
    parser.add_argument(
        "--instruction", 
        type=str, 
        default="請把現代漢語翻譯成古文", 
        help="Instruction for the task (default: 請把現代漢語翻譯成古文)"
    )
    parser.add_argument(
        "--input_key", 
        type=str, 
        default="input", 
        help="Key name in the dataset for the input text (default: input)"
    )
    parser.add_argument(
        "--output_key", 
        type=str, 
        default="output", 
        help="Key name in the dataset for the output text (default: output)"
    )
    parser.add_argument(
        "--local_path", 
        type=str, 
        default="outputs", 
        help="Local path to save the trained model (default: outputs)"
    )
    parser.add_argument(
        "--hub_path", 
        type=str, 
        default=None, 
        help="Hugging Face Hub repository to push to; without it the model is only saved locally"
    )
    parser.add_argument(
        "--token", 
        type=str, 
        default=None, 
        help="Hugging Face token (default: the one saved by `hf auth login`)"
    )
    parser.add_argument(
        "--max_steps", 
        type=int, 
        default=100, 
        help="Training steps; batch size is 8 (default: 100, as the three published adapters)"
    )
    parser.add_argument(
        "--save_steps", 
        type=int, 
        default=0, 
        help="Also save a checkpoint every N steps under <local_path>/checkpoints (default: 0, off)"
    )
    parser.add_argument(
        "--completion_only_loss", 
        action="store_true", 
        help="Compute the loss on the response only, not on the instruction and input"
    )
    parser.add_argument(
        "--task_name", 
        type=str, 
        default="translation_task", 
        help="Task name for the saved model (default: translation_task)"
    )
    args = parser.parse_args()

    # 從參數讀取所有配置
    model_name = args.model_name
    dataset_name = args.dataset_name
    instruction = args.instruction
    input_key = args.input_key
    output_key = args.output_key
    local_path = args.local_path
    hub_path = args.hub_path
    token = args.token
    task_name = args.task_name

    # Load model
    llama = LlamaModel(model_name)
    lora_config = {
        "r": 16,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "lora_alpha": 16,
        "lora_dropout": 0,
        "use_gradient_checkpointing": "unsloth",
    }
    llama.apply_lora(lora_config)

    # Load dataset (a Hub dataset name or a local .jsonl file)
    dataset_loader = DatasetLoader(dataset_name)
    dataset = dataset_loader.load_dataset()

    alpaca_prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
        
        ### Instruction:
        {instruction}
        
        ### Input:
        {{}}
        
        ### Response:
        {{}}"""
    eos_token = llama.tokenizer.eos_token

    def formatting_func(examples):
        texts = [
            alpaca_prompt.format(inp, out) + eos_token
            for inp, out in zip(examples[input_key], examples[output_key])
        ]
        return {"text": texts}

    def prompt_completion_func(examples):
        # Same text as formatting_func, split so the loss covers only the response. The prompt
        # ends with 7 of the 8 spaces: "\n" + 8 spaces + answer tokenizes as "\n", 7 spaces,
        # " answer", so the prompt's tokens are a prefix of the full text's tokens.
        prompts = [alpaca_prompt.format(inp, "")[:-1] for inp in examples[input_key]]
        completions = [" " + out + eos_token for out in examples[output_key]]
        return {"prompt": prompts, "completion": completions}

    if args.completion_only_loss:
        dataset = dataset_loader.format_dataset(prompt_completion_func)
        dataset = dataset.remove_columns([c for c in dataset.column_names if c not in ("prompt", "completion")])
    else:
        dataset = dataset_loader.format_dataset(formatting_func)

    # 印出資料集中的一筆範例
    print("Example from dataset:")
    print(dataset[0])  # 假設 dataset 支援索引訪問，列印第一筆資料

    # Train model
    train_model(llama.model, llama.tokenizer, dataset, llama.max_seq_length,
                max_steps=args.max_steps, save_steps=args.save_steps,
                output_dir=f"{local_path}/checkpoints")

    # Save trained model
    llama.save_model(local_path, hub_path, token, task_name=task_name)

if __name__ == "__main__":
    main()
