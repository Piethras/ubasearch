import argparse
import os
import time

from src.ubasearch.engine import MODELS, SearchEngine, SearchError

MODEL_NAMES = {
    "rocchio": "BM25 + Rocchio feedback",
    "bm25": "BM25",
    "tfidf": "tf-idf with cosine",
}

HELP = """\
Type a query and press Enter.

  ranked mode   : natural-language words, e.g.  flow past a flat plate
  Boolean mode  : AND, OR, NOT in capitals, "quoted phrases", brackets, e.g.
                  "boundary layer" AND NOT laminar

Commands:
  :ranked              ranked search (default)
  :boolean             Boolean search (matches are listed by document number)
  :model <name>        ranking model: rocchio (default), bm25 or tfidf
  :help                show this help
  :quit                leave
"""


def show(response, header: str, seconds: float) -> None:
    if not response.results:
        print(f"  No document matches your query. ({seconds * 1000:.0f} ms)")
        return
    shown = len(response.results)
    print(f"  {header}: {response.total} documents match, showing the top {shown} "
          f"({seconds * 1000:.0f} ms)\n")
    for rank, result in enumerate(response.results, start=1):
        score = f"   (score {result.score:.3f})" if result.score is not None else ""
        print(f"{rank:>3}. [doc {result.doc_id}] {result.title}{score}")
        print(f"     {result.snippet}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="UBaSearch: a mini search engine on Cranfield")
    parser.add_argument("--data", default="data", help="folder with the Cranfield files")
    parser.add_argument("--index", default="index/stemmed.pkl", help="saved index file")
    parser.add_argument("--plain", action="store_true",
                        help="mark matching words with *stars* instead of colour")
    args = parser.parse_args()

    if os.name == "nt":
        os.system("")                      # switches on ANSI colours in the Windows terminal
    mark = ("*", "*") if args.plain else ("\033[1;33m", "\033[0m")

    print("Loading the index ...")
    engine = SearchEngine.from_files(args.data, args.index, mark=mark)
    print(f"Ready: {engine.index.num_docs} documents. Type :help for help.\n")

    mode, model = "ranked", "rocchio"
    while True:
        try:
            line = input(f"[{mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if line.startswith(":"):
            command, *rest = line.split()
            if command in (":quit", ":q", ":exit"):
                break
            elif command == ":help":
                print(HELP)
            elif command == ":ranked":
                mode = "ranked"
            elif command == ":boolean":
                mode = "boolean"
            elif command == ":model":
                if rest and rest[0] in MODELS:
                    model, mode = rest[0], "ranked"
                    print(f"  Ranking model: {MODEL_NAMES[model]}")
                else:
                    print(f"  Usage: :model {' | '.join(MODELS)}")
            else:
                print(f"  Unknown command '{command}'. Type :help.")
            continue

        start = time.perf_counter()
        try:
            if mode == "boolean":
                response, header = engine.boolean(line), "Boolean"
            else:
                response, header = engine.ranked(line, model), MODEL_NAMES[model]
        except SearchError as error:
            print(f"  {error}")
            continue
        show(response, header, time.perf_counter() - start)


if __name__ == "__main__":
    main()