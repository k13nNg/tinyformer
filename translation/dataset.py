from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from .vocab import Vocabulary
import spacy
import torch

nlp_en = spacy.load("en_core_web_sm")
nlp_de = spacy.load("de_core_news_sm")

PAD_IDX = 0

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

class Translation_Dataset(Dataset):
    '''
    Implements the sentence-pairs dataset
    '''
    def __init__(self, src_sentences, tgt_sentences, src_vocab, tgt_vocab):
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src = self.src_vocab.encode(self.src_sentences[idx])
        tgt = self.tgt_vocab.encode(self.tgt_sentences[idx])
        return torch.tensor(src), torch.tensor(tgt)

def collate_fn(batch):
    '''
    Add padding to sentences in the batch
    '''
    src_batch, tgt_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)
    return src_padded, tgt_padded

def get_data(batch_size=64):
    ds = load_dataset("bentrevett/multi30k")

    train_data, val_data = ds["train"], ds["validation"]

    # Tokenize
    train_en_tokens = [tokenize_en(s) for s in train_data["en"]]
    train_de_tokens = [tokenize_de(s) for s in train_data["de"]]
    val_en_tokens = [tokenize_en(s) for s in val_data["en"]]
    val_de_tokens = [tokenize_de(s) for s in val_data["de"]]

    # Build vocabs (from training data only)
    en_vocab = Vocabulary(min_freq=2)
    de_vocab = Vocabulary(min_freq=2)
    en_vocab.build(train_en_tokens)
    de_vocab.build(train_de_tokens)

    # Create datasets
    train_dataset = Translation_Dataset(train_en_tokens, train_de_tokens, en_vocab, de_vocab)
    val_dataset = Translation_Dataset(val_en_tokens, val_de_tokens, en_vocab, de_vocab)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, en_vocab, de_vocab

