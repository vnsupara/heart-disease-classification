"""Run the full project: curation report -> EDA -> training -> evaluation.

    python main.py
"""
import eda
import evaluate
import preprocessing
import train

if __name__ == "__main__":
    for title, step in [("CURATION", preprocessing.report), ("EDA", eda.main),
                        ("TRAINING", train.main), ("EVALUATION", evaluate.main)]:
        print(f"\n{'=' * 20} {title} {'=' * 20}")
        step()
