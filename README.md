\# Prompt Engineering Benchmark

\### Zero-Shot vs One-Shot vs Few-Shot



An experimental framework for comparing prompting strategies for Large Language Models (LLMs) on movie-review sentiment classification.



\## Overview



This project evaluates how different prompting strategies affect the performance, efficiency, and consistency of an LLM.



It uses the Rotten Tomatoes movie-review dataset and a locally hosted Qwen3 1.7B model through Ollama.



The three prompting strategies compared are:



\- \*\*Zero-shot prompting:\*\* The model receives classification instructions without examples.

\- \*\*One-shot prompting:\*\* The model receives one negative and one positive example.

\- \*\*Few-shot prompting:\*\* The model receives two negative and two positive examples.



The project evaluates classification quality, token consumption, inference latency, and repeated-prediction consistency.



\## Objectives



\- Implement multiple prompting strategies.

\- Integrate a locally running LLM using Ollama.

\- Evaluate sentiment classification using standard machine-learning metrics.

\- Measure input tokens, output tokens, total tokens, and inference latency.

\- Compare repeated predictions to assess consistency.

\- Present experimental results through an interactive Streamlit dashboard.



\## Technology Stack



| Component | Technology |

|---|---|

| Programming language | Python |

| LLM | Qwen3 1.7B |

| Local LLM runtime | Ollama |

| Dataset | Rotten Tomatoes |

| Data processing | Pandas, NumPy |

| Evaluation | Scikit-learn |

| Dashboard | Streamlit |

| Visualization | Plotly |

| Testing | Pytest |



\## System Architecture



```text

&#x20;                Rotten Tomatoes Dataset

&#x20;                          |

&#x20;                          v

&#x20;                   Dataset Loader

&#x20;                          |

&#x20;                          v

&#x20;                 Balanced Test Dataset

&#x20;                          |

&#x20;                          v

&#x20;                Prompting Strategy

&#x20;             /          |          \\

&#x20;            v           v           v

&#x20;        Zero-shot    One-shot    Few-shot

&#x20;             \\          |          /

&#x20;              \\         |         /

&#x20;                       v

&#x20;                Prompt Classifier

&#x20;                       |

&#x20;                       v

&#x20;                Ollama LLM Client

&#x20;                       |

&#x20;                       v

&#x20;                  Qwen3 1.7B

&#x20;                       |

&#x20;                       v

&#x20;               Sentiment Prediction

&#x20;                       |

&#x20;                       v

&#x20;               Evaluation Engine

&#x20;                       |

&#x20;         +-------------+-------------+

&#x20;         |             |             |

&#x20;         v             v             v

&#x20;      Accuracy       Tokens        Latency

&#x20;         |             |             |

&#x20;         +-------------+-------------+

&#x20;                       |

&#x20;                       v

&#x20;                Consistency Test

&#x20;                       |

&#x20;                       v

&#x20;               Experiment Outputs

&#x20;                       |

&#x20;                       v

&#x20;               Streamlit Dashboard

```



\## Dataset



Dataset: `cornell-movie-review-data/rotten\_tomatoes` from Hugging Face.



Original dataset:



\- Training samples: 8,530

\- Test samples: 1,066



Experimental dataset:



\- 200 balanced test reviews selected from the official test split.

\- 100 negative reviews.

\- 100 positive reviews.

\- Random seed: 42.



The benchmark runner currently uses a balanced subset of 30 reviews: 15 negative and 15 positive.



Prompt examples are selected from the training split to avoid using test reviews as demonstrations.



\## Prompting Methodology



| Strategy | Demonstration examples |

|---|---:|

| Zero-shot | 0 |

| One-shot | 2 (one per class) |

| Few-shot | 4 (two per class) |



All strategies use the same sentiment classification instructions and return either `Positive` or `Negative`.



\## Experimental Results



Results from the initial 30-review benchmark:



| Metric | Zero-shot | One-shot | Few-shot |

|---|---:|---:|---:|

| Accuracy | 83.33% | 83.33% | \*\*86.67%\*\* |

| Precision | 85.71% | 85.71% | \*\*100.00%\*\* |

| Recall | \*\*80.00%\*\* | \*\*80.00%\*\* | 73.33% |

| F1-score | 82.76% | 82.76% | \*\*84.62%\*\* |

| Average total tokens | 503.17 | 607.27 | 746.77 |

| Average latency | 23.16 s | 110.07 s | 62.14 s |



\### Initial observations



\- Few-shot achieved the highest accuracy and F1-score in this experiment.

\- Few-shot also had the highest token consumption.

\- Zero-shot had the lowest average inference latency.

\- One-shot did not improve classification metrics over zero-shot in this experiment.



These findings apply to this specific model, configuration, and 30-review subset. They should not be treated as universal conclusions about prompting strategies.



\## Consistency Evaluation



Three reviews were selected for each strategy. Each review was evaluated using its original benchmark prediction and two additional repeated predictions.



| Strategy | Reviews | Consistency |

|---|---:|---:|

| Zero-shot | 3 | 100% |

| One-shot | 3 | 100% |

| Few-shot | 3 | 100% |



All selected reviews received identical predictions across the three attempts.



This is a preliminary consistency test with a small sample size, not a broad reliability guarantee.



\## Dashboard Features



The Streamlit dashboard provides:



1\. \*\*Performance:\*\* Accuracy, precision, recall, F1-score and confusion matrices.

2\. \*\*Efficiency:\*\* Token consumption and inference latency comparisons.

3\. \*\*Predictions:\*\* Individual predictions, actual labels, filters and CSV export.

4\. \*\*Consistency:\*\* Repeated-prediction consistency results.



\## Project Structure



```text

prompt-engineering-benchmark/

├── app.py

├── requirements.txt

├── pytest.ini

├── data/

├── prompts/

├── src/

├── tests/

├── outputs/

└── screenshots/

```



\## Installation and Execution



\### 1. Clone the repository



```powershell

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd prompt-engineering-benchmark

```



\### 2. Create and activate a virtual environment



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



```powershell

pip install -r requirements.txt

```



\### 4. Install Ollama



Install Ollama from:



https://ollama.com/



Pull the model:



```powershell

ollama pull qwen3:1.7b

```



Make sure Ollama is running before starting the experiments.



\### 5. Run the benchmark



```powershell

python -m src.experiment\_runner

```



\### 6. Run the consistency evaluation



```powershell

python -m src.consistency\_evaluator

```



\### 7. Launch the dashboard



```powershell

streamlit run app.py

```



Open the local URL displayed in your terminal, usually:



```text

http://localhost:8501

```



\### 8. Run the tests



```powershell

python -m pytest -v

```



\## Output Files



| File | Description |

|---|---|

| `outputs/results.csv` | Individual benchmark predictions |

| `outputs/comparison.csv` | Strategy comparison metrics |

| `outputs/comparison.json` | Structured evaluation metrics |

| `outputs/consistency\_results.csv` | Repeated prediction records |

| `outputs/consistency\_summary.json` | Consistency summary |



\## Limitations



\- The initial benchmark uses 30 reviews rather than the full 200-review prepared dataset.

\- The consistency experiment uses only three reviews per strategy.

\- Inference latency depends on local hardware, model loading, and runtime conditions.

\- Results from a single model cannot establish that one prompting strategy is always superior.

\- The current experiment uses a single fixed model configuration.



\## Future Improvements



\- Evaluate all 200 prepared test reviews.

\- Compare additional open-source and hosted LLMs.

\- Evaluate multiple random seeds and model configurations.

\- Expand consistency testing to a larger sample.

\- Add confidence intervals and statistical significance analysis.

\- Compare prompt strategies across additional classification datasets.

\- Add experiment configuration and reproducibility tracking.



\## Learning Outcomes



This project demonstrates practical experience with:



\- Prompt engineering and in-context learning.

\- Local LLM integration.

\- Dataset preparation and experimental design.

\- LLM evaluation and benchmarking.

\- Token and latency analysis.

\- Reproducible testing.

\- Interactive GenAI application development.



\## Author



Developed as a Generative AI and prompt engineering portfolio project.

