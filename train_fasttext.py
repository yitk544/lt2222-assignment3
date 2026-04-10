import argparse
from gensim.models import FastText
from utils import load_tsv, char_tokenize

if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("input_files", nargs="+")
    argparser.add_argument("--output_model", required=True)
    argparser.add_argument("--vector_size", type=int, default=100)
    argparser.add_argument("--epochs", type=int, default=100)
    args = argparser.parse_args()

    all_sentences = []
    for file_path in args.input_files:
        texts, labels, df = load_tsv(file_path)
        for text in texts:
            chars = char_tokenize(text)
            if len(chars) > 0:
                all_sentences.append(chars)

    print("number of sentences:", len(all_sentences))

    model = FastText(vector_size=args.vector_size, window=8, min_count=1)
    model.build_vocab(all_sentences)
    model.train(all_sentences, total_examples=len(all_sentences), epochs=args.epochs)
    model.save(args.output_model)
    print("saved model to", args.output_model)