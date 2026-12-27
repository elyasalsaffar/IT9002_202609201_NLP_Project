# Football events and names from TV commentary

**Elyas Raed Ahmed Alsaffar (202609201)** · IT9002 Natural Language Processing · Bahrain Polytechnic

| Order | Notebook | What it does | Open |
|---|---|---|---|
| 1 | `notebooks/202609201_Task1.ipynb` | Classifies commentary into 8 match events: baseline, 3 classical models, fine-tuned RoBERTa, analysis, extra work | [Open in Colab](https://colab.research.google.com/github/elyasalsaffar/IT9002_202609201_NLP_Project/blob/main/notebooks/202609201_Task1.ipynb) |
| 2 | `notebooks/202609201_Task2.ipynb` | Finds player, team and other names: ready-made taggers against a fine-tuned BERT | [Open in Colab](https://colab.research.google.com/github/elyasalsaffar/IT9002_202609201_NLP_Project/blob/main/notebooks/202609201_Task2.ipynb) |
| 3 | `notebooks/202609201_LLM.ipynb` | Solves Task 1 by prompting Gemma 2 2B, and compares all models | [Open in Colab](https://colab.research.google.com/github/elyasalsaffar/IT9002_202609201_NLP_Project/blob/main/notebooks/202609201_LLM.ipynb) |
| – | `notebooks/202609201_Demo.ipynb` | Live demo for the video: type a sentence and see the answers | [Open in Colab](https://colab.research.google.com/github/elyasalsaffar/IT9002_202609201_NLP_Project/blob/main/notebooks/202609201_Demo.ipynb) |

## Main results
Scores are for 25 matches that the models never saw in training.

| Task 1 model | Macro-F1 |
|---|---|
| Majority baseline | 0.057 |
| Complement Naive Bayes | 0.408 |
| Gemma 2 2B, only prompted | 0.442 |
| Logistic Regression | 0.499 |
| Linear SVM | 0.513 |
| Fine-tuned RoBERTa-base | 0.568 |
| **RoBERTa + Logistic Regression** | **0.582** |

| Task 2 model | Entity F1 |
|---|---|
| spaCy, as it comes | 0.541 |
| BERT-NER, as it comes | 0.846 |
| **BERT-NER, fine-tuned** | **0.868** |

## How to run
1. Open a notebook with the links above.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all**.

The first cell downloads everything it needs. No API key or token is used.

## Data
* **Processed dataset:** [Google Drive](https://drive.google.com/file/d/1PgPAyByy1kea1F93Pn9nvwEw2nGEyPh7/view?usp=sharing)
* **Commentary source:** SoccerNet-Echoes, CC BY 4.0: [GitHub](https://github.com/SoccerNet/sn-echoes), [Hugging Face](https://huggingface.co/datasets/SoccerNet/SN-echoes)
* **Event label source:** [SoccerNet-v2](https://www.soccer-net.org/data) (`Labels-v2.json`, a copy is in `data/labels/`)
* **Name labels:** 400 texts in `data/ner/`, made for this project by an AI assistant (Claude) and not checked by a person

## Folders
```
notebooks/   the three task notebooks, saved with their outputs, and the demo
src/         loading and cleaning, text preparation, scores, settings, Colab setup
data/ner/    the labelled texts for Task 2
results/     every score and prediction (csv, json)
figures/     the figures used in the report
```
Model weights are not stored here because of their size. The notebooks train them again.
