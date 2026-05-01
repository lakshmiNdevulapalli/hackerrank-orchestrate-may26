import os
import sys
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from utils import load_all_docs, Indexer, TriageAgent


OUTPUT_COLUMNS = [
    "Issue",
    "Subject",
    "Company",
    "status",
    "product_area",
    "response",
    "justification",
    "request_type",
]


def main():
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    print("Loading documents...")
    docs = load_all_docs("data")
    print(f"Loaded {len(docs)} documents.")

    print("Building index...")
    indexer = Indexer(docs, client)
    indexer.build_index()
    print(f"Index built ({len(indexer.chunk_texts)} chunks).")

    agent = TriageAgent(client, indexer)

    input_file = "support_issues/support_issues.csv"
    output_file = "support_issues/output.csv"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(input_file)
    print(f"Processing {len(df)} tickets...")

    rows = []
    for idx, row in df.iterrows():
        issue = "" if pd.isna(row.get("Issue")) else str(row["Issue"])
        subject = "" if pd.isna(row.get("Subject")) else str(row["Subject"])
        company = "None" if pd.isna(row.get("Company")) else str(row["Company"])

        print(f"  [{idx+1}/{len(df)}] {subject[:60] or issue[:60]!r}")

        try:
            res = agent.triage(issue, subject, company)
        except Exception as e:
            print(f"    error: {e}", file=sys.stderr)
            res = {
                "status": "escalated",
                "product_area": "General",
                "response": "We hit an internal error processing this ticket and are routing it to a human teammate.",
                "justification": f"Pipeline error: {type(e).__name__}",
                "request_type": "product_issue",
            }

        rows.append(
            {
                "Issue": issue,
                "Subject": subject,
                "Company": company,
                "status": res["status"],
                "product_area": res["product_area"],
                "response": res["response"],
                "justification": res["justification"],
                "request_type": res["request_type"],
            }
        )

    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    out.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
