import argparse
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = 'Qwen/Qwen3.5-4B'
ADAPTER = 'Hospodarskyy/ua-gec-e10_qwen35_4b_ew'
BATCH_SIZE = 2
MAX_NEW_TOKENS = 3072
CONTEXT_LIMIT = 8192

SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)


def load_model():
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map={'': 0}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(model, snapshot_download(ADAPTER)).merge_and_unload()
    model.eval()
    return model, tokenizer


def encode_prompt(tokenizer, source):
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=False, enable_thinking=False)


def correct(model, tokenizer, sources):
    prompts = [encode_prompt(tokenizer, source) for source in sources]
    budgets = [min(CONTEXT_LIMIT - len(prompt), MAX_NEW_TOKENS) for prompt in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))

    device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    corrections = list(sources)

    for start in range(0, len(order), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        width = max(len(prompts[i]) for i in indices)
        padding = [width - len(prompts[i]) for i in indices]
        input_ids = torch.tensor([[tokenizer.pad_token_id] * pad + prompts[i] for i, pad in zip(indices, padding)], device=device)
        attention = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=device)

        with torch.inference_mode():
            outputs = model.generate(input_ids=input_ids, attention_mask=attention, do_sample=False,
                                     max_new_tokens=max(budgets[i] for i in indices),
                                     pad_token_id=tokenizer.pad_token_id)[:, width:].tolist()

        for i, tokens in zip(indices, outputs):
            end = next((k for k, t in enumerate(tokens[:budgets[i]]) if t in stop_ids), None)
            if end is not None:
                text = tokenizer.decode(tokens[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
                corrections[i] = text or sources[i]

        print(f'{min(start + BATCH_SIZE, len(order))}/{len(order)} documents', flush=True)

    return corrections


def main():
    parser = argparse.ArgumentParser(description='Ukrainian GEC inference: Qwen3.5-4B + LoRA adapter.')
    parser.add_argument('--input', default='test.csv', help='CSV with id and source columns')
    parser.add_argument('--output', default='submission.csv')
    parser.add_argument('--limit', type=int, help='only the first N rows, for a quick check')
    args = parser.parse_args()

    frame = pd.read_csv(Path(args.input))
    if args.limit:
        frame = frame.head(args.limit)

    model, tokenizer = load_model()
    corrections = correct(model, tokenizer, list(frame.source))

    pd.DataFrame({'id': frame.id, 'correction': corrections}).to_csv(args.output, index=False)
    print(f'saved {len(frame)} corrections to {args.output}')


if __name__ == '__main__':
    main()
