from datasets import load_dataset, Dataset
from vocab import Vocabulary
import spacy 
import torch

nlp_en = spacy.load("en_core_web_sm")
nlp_de = spacy.load("de_core_news_sm")

def tokenize_en(text):
    '''
    Tokenize English texts
    '''
    return [tok.text.lower() for tok in nlp_en.tokenizer(text)]

def tokenize_de(text):
    '''
    Tokenize German texts
    '''
    return [tok.text.lower() for tok in nlp_de.tokenizer(text)]


# load dataset
ds = load_dataset("bentrevett/multi30k")

train_data, val_data, test_data = ds["train"], ds["validation"], ds['test']

train_en, train_de = train_data['en'], train_data['de']

train_en_tokens = [tokenize_en(s) for s in train_en]
train_de_tokens = [tokenize_de(s) for s in train_de]

en_vocab = Vocabulary(min_freq=2)
de_vocab = Vocabulary(min_freq=2)

en_vocab.build(train_en_tokens)
de_vocab.build(train_de_tokens) 

class Translation_Dataset(Dataset):
    def __init__(self, src_sentences, tgt_sentences, src_vocab, tgt_vocab):
        self.src_sentences = src_sentences    
        self.tgt_sentences = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src = self.src_vocab.encode(self.src_sentences[idx])  # [1, 54, 203, 87, 2]
        tgt = self.tgt_vocab.encode(self.tgt_sentences[idx])  # [1, 12, 98, 45, 2]

        return torch.tensor(src), torch.tensor(tgt)
