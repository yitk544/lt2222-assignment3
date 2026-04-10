import pandas as pd

def load_tsv(path):
    df = pd.read_csv(path, sep="\t")
    texts = df["text"].astype(str).tolist()
    labels = df["category"].astype(str).tolist()
    return texts, labels, df

def char_tokenize(text):
    text = str(text).replace(" ", "")
    return list(text)