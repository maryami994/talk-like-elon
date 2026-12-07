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

The dataset has **826 question and answer pairs**: an interviewer's question and Elon Musk's answer to it. It is stored in `data/elon_qa.json` and built entirely by the data section of `notebook.ipynb`.
 
### Source and collection
 
- **Source:** the English transcripts of the Elon Musk Interviews blog (`elonmuskinterviews.wordpress.com`, category *English*). The blog transcribes public interviews, talks and podcasts; its German translations live at `elon-musk-interviews.com`.
- **Scraper:** Python with `requests` and `BeautifulSoup`. It walks the category pages (`/category/english/page/N/`) until no new post appears and found **57 English posts**. German and Spanish versions are skipped.
- **Politeness:** one request per second and a browser-style User-Agent.
- **Extraction:** only the article body is parsed. Parsing stops at the footer (sharing buttons, related posts), so nothing but transcript text is used.
 
### Building pairs
 
- Every turn in a transcript starts with a bold speaker label, for example **Elon Musk:**. Paragraphs without a label continue the previous speaker, because long answers span several paragraphs. Consecutive turns by the same speaker are merged.
- A speaker whose label contains "elon" (or is "Musk") counts as Elon. Everyone else is the question side: interviewers, panelists, moderators and audience members.
- A **pair** is an Elon turn that directly follows a non-Elon turn. The question is only that one preceding turn, with no earlier history, which matches the service: every question is answered on its own.
- Posts that are presentations or monologues without an interviewer produce no pairs. Of the 57 posts, 51 produced at least one pair.
 
### Cleaning and filtering
 
Text cleaning:
 
- stage directions in parentheses, such as (laughs) or (applause), removed
- timestamps such as 18:31 removed
- square brackets added by the transcriber dropped, their text kept
- curly and low quotation marks normalised to plain quotes
- extra whitespace collapsed, missing spaces after sentence ends restored, leading ellipses removed
 
Filters on each pair:
 
| Filter | Value | Why |
|---|---|---|
| Minimum question length | 5 words | one-word or very short questions cannot be understood without the earlier conversation |
| Maximum question length | 100 words | removes presenter and host speeches that are not questions |
| Filler openers | questions under 12 words starting with yeah, yes, no, right, okay, so, and, but, wow, well, exactly, sure, really, oh, wait, hm, hmm or true | short reactions that depend on the previous sentence |
| Minimum answer length | 15 words | keeps answers with enough of his style |
| Maximum answer length | 250 words | keeps training sequences short |
 
Further clean-up of the filtered pairs: cut-off answers trimmed, event moderation removed, and duplicate pairs removed. Duplicates exist because the blog publishes some events twice, once in parts and once as an all-in-one post (for example Joe Rogan Experience #1169 and #1470). Two pairs count as duplicates when the first 200 letters and digits of their answers match; the first one is kept.
 
The thresholds were chosen by comparing runs with different minimums and reading 20 random pairs from each. Lower minimums kept many fragments such as the question "Right." with the answer "At least, or on that side.", so the final dataset is smaller but cleaner. The comparison is in `report.pdf`.
 
### Split
 
The data is split **by interview (post), not by pair**, with a fixed random seed (42). A random split by pair would put neighbouring questions of the same conversation in both training and test data, and the test results would look better than they are. No interview appears in more than one split.

| Split | Pairs | Used for |
|---|---|---|
| train | 642 | fine tuning |
| val | 99 | validation loss and checkpoint selection |
| test | 85 | evaluation only, never used in training |

The shares are not exactly 80/10/10 because interviews have different numbers of pairs.
 
### Record format
 
Each record in `data/elon_qa.json` has these fields:
 
- `id`: running number
- `source`: the transcript post the pair comes from
- `split`: `train`, `val` or `test`
- `question`: the interviewer's turn
- `answer`: Elon Musk's turn
 
Example pair (answer in full):
 
> **Question:** How fast does it actually go?
> **Answer:** Well, when it's running at full speed, you can't actually see the cells without a strobe light. They're just blur.
 
### Known limitations of the data
 
- Some questions still refer to the conversation before them (for example "How do you feel about that?").
- Audience members, co-hosts and family members count as questioners, not only interviewers.
- The transcripts were written by the blog's authors, so transcription typos can remain.
- Long podcasts (Joe Rogan) make up a large share of the pairs, so the style leans towards casual podcast speech.
- Answers over 250 words were dropped, so very long explanations are under-represented.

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
