# app.py
import streamlit as st
import torch
from translation.dataset import get_data, tokenize_en
from transformer.model import Transformer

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

@st.cache_resource
def load_model():
    _, _, en_vocab, de_vocab = get_data(batch_size=64)

    device = torch.device("cpu")  # keep it simple for deployment

    model = Transformer(
        src_vocab_size=len(en_vocab),
        tgt_vocab_size=len(de_vocab),
        d_model=256,
        d_ff=1024,
        d_k=32,
        d_v=32,
        n_heads=8,
        N=6
    ).to(device)

    model.load_state_dict(torch.load('best_transformer.pt', map_location=device))
    return model, en_vocab, de_vocab, device

model, en_vocab, de_vocab, device = load_model()

st.title("English → German Translator")
st.caption("Transformer built from scratch — trained on [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k)")

with st.expander("⚠️ Model limitations"):
    st.markdown(
        "This model was trained on [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k), a dataset of short image captions. "
        "It works best with simple, descriptive sentences (e.g. *\"a man is walking a dog .\"*). "
        "Single words, long sentences, or vocabulary outside everyday visual descriptions "
        "may produce poor or repetitive output."
    )

with st.form("translate_form"):
    input_text = st.text_input("Enter an English sentence:", placeholder="a man is walking a dog .")
    submitted = st.form_submit_button("Translate")

if submitted:
    if input_text:
        src_tokens = tokenize_en(input_text)
        translation = translate(model, src_tokens, en_vocab, de_vocab, device)
        translation_text = " ".join(translation)
        st.success(translation_text)

        import urllib.parse
        google_translate_url = (
            "https://translate.google.com/?sl=de&tl=en&text="
            + urllib.parse.quote(translation_text)
        )
        st.link_button("See Google Translate result", google_translate_url)
    else:
        st.warning("Enter a sentence first")
