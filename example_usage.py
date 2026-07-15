import logging
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO)

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from data_analyst_agent import DataAnalystAgent
from data_analyst_agent.cleaning_audit import build_cleaning_change_report


if __name__ == "__main__":
    load_dotenv()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = DataAnalystAgent(model=llm)

    saved_graphs = agent.save_graph_diagrams()
    for name, path in saved_graphs.items():
        print(f"Graph diagram saved to {path} ({name})")

    # Update the CSV path for your local dataset.
    csv_path = "./data/cafe_sales.csv"
    raw_df = pd.read_csv(csv_path)

    print("\n=== Running Pipeline ===")
    agent.invoke_workflow(
        filepath=csv_path,
        user_instructions="Apply standard cleaning, then keep types consistent.",
    )

    print("\n=== Pipeline Complete ===\n")

    cleaned_df = agent.get_data_cleaned()
    summary = agent.get_eda_summary()
    recommendations = agent.get_eda_recommendations()

    print("=== Cleaned Data Preview ===")
    if cleaned_df is not None:
        input_path = Path(csv_path)
        cleaned_path = input_path.with_name(f"{input_path.stem}_cleaned.csv")
        cleaned_df.to_csv(cleaned_path, index=False)
        print(f"Cleaned data saved to {cleaned_path}")

        audit_path = input_path.with_name(f"{input_path.stem}_cleaning_audit.csv")
        audit_df = build_cleaning_change_report(raw_df, cleaned_df)
        audit_df.to_csv(audit_path, index=False)
        print(f"Cleaning audit saved to {audit_path}")
        print(cleaned_df.head())
    else:
        print("No cleaned data produced.")

    print("\n=== EDA Summary ===")
    print(summary or "No summary produced.")

    print("\n=== EDA Recommendations ===")
    if recommendations:
        for i, item in enumerate(recommendations, start=1):
            print(f"{i}. {item}")
    else:
        print("No recommendations produced.")
