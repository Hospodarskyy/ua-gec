# UA-GEC: Ukrainian grammatical error correction

The task is to fine-tune an LLM with LoRA to correct Ukrainian text. The input is a document and the output is the same document with the grammar, spelling and punctuation fixed

**Best model:** Qwen/Qwen3.5-4B + LoRA adapter [Hospodarskyy/ua-gec-e10_qwen35_4b_ew](https://huggingface.co/Hospodarskyy/ua-gec-e10_qwen35_4b_ew)
(QLoRA r=16, 1 epoch, edit-weighted loss: half of the copied target tokens are dropped from the loss, so edits count about twice as much)

| val F1 | Kaggle public | Kaggle private |
|---|---|---|
| 0.576 | 0.558 | 0.559 |

The report UA-GEC_report_Hospodarskyy.pdf

## Setup

You need an NVIDIA GPU with about 16 GB of VRAM and Python 3.10 or newer. From the project folder:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the best model on your own test set

The input is a CSV with the columns id and source:

```csv
id,source
doc_1,"Текст, який треба виправити"
```

```bash
python predict.py --input test.csv --output submission.csv
```

The script downloads the base model and the adapter from Hugging Face, merges them and corrects every document. It writes submission.csv. For a document where output is cut off at the token limit or is empty, the original source text is returned

quick check on a few rows first:

```bash
python predict.py --input test.csv --output check.csv --limit 5
```

## Structure

```
UA-GEC_report_Hospodarskyy.pdf   the report
predict.py           inference with the best model
upload_hf.py         uploads a trained adapter folder to the Hugging Face Hub
requirements.txt
splits/              validation split (train_split / val / sanity = 20 short val docs for smoke tests)
runs/                experiment logs, val predictions, test submissions
  results.csv        val scores (F1 / precision / recall)
  results_broken.csv early E1 rows that could not be read back because of a broken format
data/                competition data (train.csv, test.csv), not included
```

### Notebooks

- **setup.ipynb** (Kaggle): EDA, the competition metric, edit categories, the stratified validation split 
- **train_pc_v2.ipynb** (local PC, RTX 5060 Ti 16 GB): the main experiment notebook. It has Qwen3-4B / Qwen3-8B runs, edit-weighted training and the MamayLM attempt
- **qwen3-5-1-3-iterations.ipynb** (Kaggle): the same pipeline adapted for Kaggle. It was used to train the final model `e10_qwen35_4b_ew` on Qwen3.5-4B

To run the notebooks locally, put the competition files in `data/`. On Kaggle they find the input dataset on their own
