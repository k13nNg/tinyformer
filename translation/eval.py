<<<<<<< Updated upstream:translation/test.py
import spacy
nlp = spacy.load("en_core_web_sm")
import en_core_web_sm
nlp = en_core_web_sm.load()
doc = nlp("This is a sentence.")
print([(w.text, w.pos_) for w in doc])
=======
from .dataset import get_data, tokenize_en, tokenize_de
from datasets import load_dataset
from transformer.model import Transformer
from nltk.translate.bleu_score import corpus_bleu
import torch

_, _, en_vocab, de_vocab = get_data(batch_size=64)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

model = Transformer(
    src_vocab_size=len(en_vocab),
    tgt_vocab_size=len(de_vocab),
    d_model=256,
    d_ff=512,
    d_k=32,
    d_v=32,
    n_heads=8,
    N=3
).to(device)

model.load_state_dict(torch.load('best_model.pt', map_location=device))

def translate(model, src_sentence, src_vocab, tgt_vocab, device, max_len=50):
    '''
    Run src_sentence through the transformer architecture
    '''
    model.eval()

    with torch.no_grad():
        src = torch.tensor(src_vocab.encode(src_sentence)).unsqueeze(0).to(device)

        src_emb = model.positional_encoding(model.src_embedding(src))
        for encoder in model.encoder_layers:
            src_emb = encoder(src_emb)
        encoder_output = src_emb

        tgt_indices = [tgt_vocab.t2i["<sos>"]]

        for _ in range(max_len):
            tgt_tensor = torch.tensor(tgt_indices).unsqueeze(0).to(device)

            tgt_emb = model.positional_encoding(model.tgt_embedding(tgt_tensor))
            for decoder in model.decoder_layers:
                tgt_emb = decoder(tgt_emb, encoder_output)

            logits = model.linear(tgt_emb[:, -1, :])
            next_token = logits.argmax(dim=-1).item()

            tgt_indices.append(next_token)

            if next_token == tgt_vocab.t2i["<eos>"]:
                break

    return tgt_vocab.decode(tgt_indices)

# Load and tokenize test set
ds = load_dataset("bentrevett/multi30k")
test_data = ds["test"]

test_en_tokens = [tokenize_en(s) for s in test_data["en"]]
test_de_tokens = [tokenize_de(s) for s in test_data["de"]]

# Evaluate
predictions = []
references = []

for src_sentence, tgt_sentence in zip(test_en_tokens, test_de_tokens):
    predicted = translate(model, src_sentence, en_vocab, de_vocab, device)
    predictions.append(predicted)
    references.append([tgt_sentence])

score = corpus_bleu(references, predictions)
print(f"BLEU: {score:.4f}") # BLEU: 0.2127
>>>>>>> Stashed changes:translation/eval.py
