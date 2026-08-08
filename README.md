# Tinyformer

A transformer built from scratch in PyTorch for English → German translation, trained on the [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) dataset.

## Architecture

Every component is implemented manually — no `nn.TransformerEncoder` or library shortcuts:

```
transformer/
├── attention.py            # Scaled dot-product, multi-head, masked, and cross-attention
├── encoder.py              # Encoder block (MHA + FFN + LayerNorm)
├── decoder.py              # Decoder block (Masked MHA + Cross MHA + FFN + LayerNorm)
├── feed_forward.py         # Position-wise feed-forward network
├── normalization.py        # Layer normalization
├── positional_encoding.py  # Sinusoidal positional encoding
└── model.py                # Full encoder-decoder transformer
```

**Model config:** `d_model=256`, `d_ff=1024`, `d_k=32`, `d_v=32`, `n_heads=8`, `N=6` layers.

## Translation App

The translation app serves as a demo that the transformer implementation works and can produce comprehensible results. The model was trained on a MacBook Pro M2 — no cloud GPUs required.

A Streamlit app for interactive English → German translation.

```
translation/
├── dataset.py    # Multi30k loading, tokenization, vocabulary building
├── vocab.py      # Custom vocabulary with encode/decode
├── train.py      # Training loop with teacher forcing
├── eval.py       # Evaluation utilities
└── inference.py  # Standalone inference script
```

### Run locally

```bash
streamlit run translation_app.py
```

### Limitations

The model is trained on Multi30k — short image captions describing everyday scenes. It works best with simple descriptive sentences like:

- "a man is walking a dog ."
- "two children are playing in the park ."
- "a woman in a red jacket is standing near a fountain ."

Single words, long sentences, or vocabulary outside visual descriptions may produce poor output.

## Training

```bash
python -m translation.train
```

Trains for 20 epochs with Adam (`lr=1e-4`), saving the best model by validation loss to `best_model.pt`.

## Dependencies

- Python 3.10+
- PyTorch
- Streamlit
- spaCy (with `en_core_web_sm` and `de_core_news_sm`)
- HuggingFace `datasets`

```bash
pip install torch streamlit spacy datasets
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
```
