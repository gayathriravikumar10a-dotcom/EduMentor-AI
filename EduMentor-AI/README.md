\# EduMentor AI – Intelligent Learning Assistant



An AI-powered educational assistant built using Generative AI and prompt engineering to support personalized learning, quiz generation, answer evaluation, and study planning.



\## Overview



EduMentor AI is an interactive learning platform that uses Large Language Models (LLMs) through OpenRouter to provide educational assistance. It combines multiple prompt engineering strategies with automated evaluation metrics to analyze and improve AI-generated responses.



\## Key Features



\- \*\*AI Tutor:\*\* Explains educational concepts in a student-friendly manner.

\- \*\*Quiz Generator:\*\* Generates topic-based quizzes.

\- \*\*Answer Evaluator:\*\* Evaluates student answers and provides feedback.

\- \*\*Study Planner:\*\* Creates structured study plans.

\- \*\*Prompt Engineering:\*\* Supports zero-shot, few-shot, role-based, structured, and context-aware prompting.

\- \*\*Evaluation Dashboard:\*\* Tracks model performance using evaluation metrics.

\- \*\*Prompt Comparison Dashboard:\*\* Compares different prompting strategies.



\## System Architecture



1\. User submits a learning request through the Streamlit interface.

2\. The assistant selects the appropriate educational task.

3\. Prompt templates construct the LLM request.

4\. OpenRouter connects the application to the selected LLM.

5\. The response is returned to the user.

6\. Evaluation modules measure response quality and prompt performance.

7\. Dashboards display evaluation results and comparisons.



\## Evaluation Metrics



\- Exact Match

\- Token F1

\- Semantic Similarity

\- LLM-as-a-Judge



\### Evaluation Results



| Metric | Result |

|---|---:|

| Evaluation queries | 20 |

| Successful evaluations | 20 |

| Failed evaluations | 0 |

| Average LLM Judge Score | 9.20/10 |

| Prompt comparison experiments | 100 |

| Successful prompt experiments | 100 |



\## Prompt Engineering Strategies



\- Zero-shot prompting

\- Few-shot prompting

\- Role-based prompting

\- Structured prompting

\- Context-aware prompting



\## Technology Stack



\- Python

\- Streamlit

\- OpenRouter API

\- Large Language Models

\- OpenAI-compatible API

\- Sentence Transformers

\- Scikit-learn

\- Pandas

\- Pytest



\## Project Structure



```text

EduMentor-AI/

├── app/

│   ├── main.py

│   ├── ui.py

│   ├── evaluation\_dashboard.py

│   ├── prompt\_comparison\_dashboard.py

│   └── pages/

├── assistant/

│   ├── llm\_client.py

│   ├── tutor.py

│   ├── quiz\_generator.py

│   ├── answer\_evaluator.py

│   └── study\_planner.py

├── config/

├── prompts/

├── evaluation/

├── datasets/

├── docs/

├── results/

├── tests/

├── .env.example

├── .gitignore

├── pytest.ini

├── requirements.txt

└── README.md

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/gayathriravikumar10a-dotcom/EduMentor-AI.git

cd EduMentor-AI

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure environment variables



Create a `.env` file using `.env.example`.



```env

OPENROUTER\_API\_KEY=your\_api\_key\_here

OPENROUTER\_MODEL=openai/gpt-oss-20b

OPENROUTER\_BASE\_URL=https://openrouter.ai/api/v1

```



Never commit your actual API key.



\### 5. Run the application



```bash

python -m streamlit run app/ui.py

```



\## Run Evaluation



```bash

python -m pytest -q

```



\## Future Enhancements



\- Retrieval-Augmented Generation (RAG) for textbook-based learning.

\- Student performance tracking.

\- Personalized adaptive learning recommendations.

\- Support for additional educational datasets.

\- Expanded evaluation and benchmarking.



\## Author



\*\*Gayathri Ravikumar\*\*



GitHub: https://github.com/gayathriravikumar10a-dotcom



\---



\*EduMentor AI – Making learning smarter through Generative AI.\*

