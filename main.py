import argparse

from dotenv import load_dotenv

load_dotenv()

from utils import diagnose_rag, index, load_file, rag


def main():
    parser = argparse.ArgumentParser(
        prog="minirag",
        description="Minimal RAG — index documents and query them locally with Ollama + pgvector",
    )

    parser.add_argument("-f", "--file", help="Path to a .txt or .pdf file to index")
    parser.add_argument("-q", "--query", help="Question to ask the RAG")
    parser.add_argument("-d", "--diagnose", help="Run diagnostics on a question")
    parser.add_argument("--no-verbose", action="store_true", help="Suppress RAG pipeline output")

    args = parser.parse_args()

    if not any([args.file, args.query, args.diagnose]):
        parser.print_help()
        return

    if args.file:
        chunks = load_file(args.file)
        index(chunks)

    if args.query:
        rag(args.query, verbose=not args.no_verbose)

    if args.diagnose:
        result = diagnose_rag(args.diagnose)
        print(f"\n[DIAGNOSE]")
        print(f"  status:       {result['status']}")
        print(f"  fragments:    {result['n_fragments']}")
        print(f"  max_similarity: {result['max_similarity']:.3f}")
        if result["alerts"]:
            for alert in result["alerts"]:
                print(f"  {alert}")
        print(f"\n[ANSWER]\n{result['answer']}")


if __name__ == "__main__":
    main()
