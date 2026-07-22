from dataset import get_data, PAD_IDX
from transformer.model import Transformer
import torch
import torch.nn as nn

train_loader, val_loader, en_vocab, de_vocab = get_data(batch_size = 64)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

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

criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)

EPOCHS = 20



for epoch in range(EPOCHS):
    # --- Training ---
    model.train()
    train_loss = 0

    for src, tgt in train_loader:
        src = src.to(device)
        tgt = tgt.to(device)
        # teacher force => accelerates training
        tgt_input = tgt[:, :-1]
        tgt_expected = tgt[:, 1:]

        output = model(src, tgt_input)

        loss = criterion(output.reshape(-1, output.size(-1)), tgt_expected.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # --- Validation ---
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for src, tgt in val_loader:
            src = src.to(device)
            tgt = tgt.to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_expected = tgt[:, 1:]

            output = model(src, tgt_input)

            loss = criterion(output.reshape(-1, output.size(-1)), tgt_expected.reshape(-1))

            val_loss += loss.item()

    # --- Print ---
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)

    print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
