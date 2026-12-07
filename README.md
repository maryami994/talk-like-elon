# Talk Like Elon

Fine-tune, quantize and deploy a small language model that answers questions in the style of Elon Musk.

AI Platforms course project, Faculty of Computers and Data Science, Alexandria University, Fall 2026.

## Project overview

The project covers the full life cycle of an LLM product:

1. **Dataset:** question and answer pairs built from Elon Musk's interview transcripts
2. **Fine tuning:** an instruction-tuned model (1B to 4B parameters) fine-tuned with Unsloth (LoRA)
3. **Evaluation:** the fine-tuned model compared with the base model, and before and after quantization
4. **Quantization:** the fine-tuned model exported to GGUF `Q4_K_M` and published on Hugging Face
5. **Deployment:** a FastAPI service running the quantized model on CPU in GitHub Codespaces
6. **User interface:** a web page that sends questions to the API and shows the answers

## Repository structure

```
notebook.ipynb                    data collection, cleaning, fine tuning (with outputs)
report.pdf                        project report
requirements.txt                  packages needed to run the service
data/elon_qa.json                 the final question and answer dataset
app/main.py                       FastAPI service
app/config.py                     model repository, GGUF file name and system prompt
ui/                               web interface
.devcontainer/devcontainer.json   GitHub Codespaces setup
```

## Dataset

- Built from the English interview transcripts at elon-musk-interviews.com
- Each pair has an interviewer question and Elon Musk's answer
- Cleaned to **826 pairs**: transcript notes removed, cut-off answers trimmed, event moderation and duplicates removed
- Split by interview, so no interview appears in more than one split:

| Split | Pairs | Used for |
|---|---|---|
| train | 642 | fine tuning |
| val | 99 | validation loss and checkpoint selection |
| test | 85 | evaluation only, never used in training |

## Fine tuning

Two models were fine-tuned with identical data and settings:

| | Qwen3-4B-Instruct | Llama-3.2-3B-Instruct |
|---|---|---|
| Base model | `unsloth/Qwen3-4B-Instruct-2507` | `unsloth/Llama-3.2-3B-Instruct` |
| Trainable parameters | 33.0M (0.81%) | 24.3M (0.75%) |
| Training time (Kaggle T4) | 10.0 min | 8.7 min |
| Best validation loss | 2.51 (step 80) | 2.54 (step 80) |

- **Method:** QLoRA with Unsloth, base model loaded in 4 bit
- **LoRA:** rank 16, alpha 16, no dropout, on all attention and MLP projections
- **Training:** 3 epochs (243 steps), effective batch size 8, learning rate 2e-4 with cosine decay, 8-bit AdamW
- **Loss on answers only:** the system prompt and the question are masked out
- **Checkpoint selection:** the checkpoint with the lowest validation loss is kept

System prompt used in training and in the API:

```
You are Elon Musk in an interview. Answer in your own voice: casual, direct and confident, thinking from first principles, with concrete engineering details and a dry sense of humor.
```

## Running the service

Open the repository in GitHub Codespaces; the dev container installs everything the service needs. Then, from the repository root:

```
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- `GET /health` returns the service status and model details
- `POST /chat` answers a question
- Interactive docs are at `/docs`

## Limitations

The model speaks as a real person and can invent things he never said. Its answers are generated text in his style, not real quotes or statements by Elon Musk.
