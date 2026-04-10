import argparse
import numpy as np
from gensim.models import FastText
from utils import load_tsv, char_tokenize

if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("input_file")
    argparser.add_argument("--model", required=True)
    argparser.add_argument("--output", required=True)
    args = argparser.parse_args()

    ft_model = FastText.load(args.model)
    texts, labels, df = load_tsv(args.input_file)

    embeddings = []
    for text in texts:
        chars = char_tokenize(text)
        vecs = []
        for char in chars:
            vecs.append(ft_model.wv[char])
        if len(vecs) == 0:
            vecs = [np.zeros(ft_model.vector_size)]
        avg_vec = np.mean(vecs, axis=0)
        embeddings.append(avg_vec)

    embeddings = np.array(embeddings)
    labels = np.array(labels)

    np.save(args.output, embeddings)
    np.save(args.output.replace(".npy", "_labels.npy"), labels)
    print("saved", len(embeddings), "embeddings to", args.output)