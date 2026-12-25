"""Score the running app with RAGAS.

Start the app, ingest the data, then run:
    docker compose exec app python -m app.eval_ragas
"""
import json
import os
from pathlib import Path

import requests
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

API_URL = os.getenv("API_URL", "http://localhost:8000")
TEST_PATH = Path(__file__).parent.parent / "seed" / "qna_test.json"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    samples = []
    for item in load_jsonl(TEST_PATH):
        response = requests.post(f"{API_URL}/ask", json={"question": item["question"]}, timeout=120)
        response.raise_for_status()
        result = response.json()
        samples.append(SingleTurnSample(
            user_input=item["question"],
            response=result["answer"],
            retrieved_contexts=result["contexts"],
            reference=item["answer"],
        ))

    scores = evaluate(
        dataset=EvaluationDataset(samples),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
        run_config=RunConfig(max_workers=8, timeout=120),
    ).to_pandas()

    print(scores.drop(columns=["retrieved_contexts", "response", "reference"]).to_string())
    print("\nAverages:")
    for name, value in scores.mean(numeric_only=True).items():
        print(f"- {name}: {value:.3f}")


if __name__ == "__main__":
    main()
