"""
BERT-CRF Baseline for IMCS-V2 NER
Classic sequence labeling model: BERT encoder + CRF decoding layer.
"""
import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel
from torchcrf import CRF


class BertCRF(nn.Module):
    """BERT + CRF model for Named Entity Recognition.

    Architecture:
        BERT encoder -> Linear projection -> CRF decoding
    """

    def __init__(
        self,
        bert_model_name: str = "bert-base-chinese",
        num_tags: int = 11,
        dropout: float = 0.1,
        bert_hidden_size: int = 768,
        encoder=None,  # Optional pre-built encoder (for offline mode)
    ):
        super().__init__()
        if encoder is not None:
            self.bert = encoder
            bert_hidden_size = encoder.config.hidden_size
        else:
            self.bert = BertModel.from_pretrained(bert_model_name)
        self.dropout = nn.Dropout(dropout)
        self.hidden2tag = nn.Linear(bert_hidden_size, num_tags)
        self.crf = CRF(num_tags, batch_first=True)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        """Forward pass.

        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            token_type_ids: (batch, seq_len)
            labels: (batch, seq_len) with -100 for ignored positions

        Returns:
            If labels provided: loss (scalar)
            Otherwise: decoded tag sequences (batch, seq_len)
        """
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = bert_outputs.last_hidden_state  # (batch, seq, hidden)
        sequence_output = self.dropout(sequence_output)
        emissions = self.hidden2tag(sequence_output)  # (batch, seq, num_tags)

        if labels is not None:
            # Training: compute CRF loss
            # Replace -100 with 0 for CRF (we'll mask these out)
            crf_labels = labels.clone()
            crf_mask = (labels != -100) & attention_mask.bool()
            crf_labels[~crf_mask] = 0

            # CRF requires first timestep to be on - ensure [CLS] position is included
            # Set [CLS] (position 0) to valid with label O
            crf_mask[:, 0] = True
            crf_labels[:, 0] = 0  # O tag

            loss = -self.crf(
                emissions,
                crf_labels,
                mask=crf_mask,
                reduction="mean",
            )
            return loss
        else:
            # Inference: CRF decoding
            decoded = self.crf.decode(emissions, mask=attention_mask.bool())
            return decoded

    def get_emissions(self, input_ids, attention_mask, token_type_ids=None):
        """Get emission scores (for integration with other modules)."""
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = self.dropout(bert_outputs.last_hidden_state)
        emissions = self.hidden2tag(sequence_output)
        return emissions


class BertCRFTrainer:
    """Trainer for BERT-CRF model."""

    def __init__(
        self,
        model: BertCRF,
        train_loader,
        val_loader,
        optimizer=None,
        device="cuda",
        lr=2e-5,
        weight_decay=0.01,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            self.optimizer = optimizer

    def train_epoch(self):
        """Train one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0

        for batch in self.train_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            token_type_ids = batch["token_type_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            loss = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def _evaluate_on_loader(self, loader):
        """Evaluate on a given data loader, return predictions."""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_texts = []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                decoded = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

                # Convert to lists
                for i in range(len(decoded)):
                    pred_tags = decoded[i]
                    true_tags = labels[i].tolist()
                    mask = attention_mask[i].bool()

                    # Only keep tokens within attention mask, skip [CLS] and [SEP]
                    pred_filtered = []
                    true_filtered = []
                    for j in range(1, len(pred_tags)):
                        if j < len(true_tags) and mask[j] and true_tags[j] != -100:
                            pred_filtered.append(pred_tags[j])
                            true_filtered.append(true_tags[j])

                    all_preds.append(pred_filtered)
                    all_labels.append(true_filtered)
                    all_texts.append(batch["texts"][i])

        return all_preds, all_labels, all_texts

    def evaluate(self):
        """Evaluate on validation set, return predictions."""
        return self._evaluate_on_loader(self.val_loader)

    def evaluate_with_loader(self, loader):
        """Evaluate on a custom data loader (e.g., test set)."""
        return self._evaluate_on_loader(loader)

    def train(self, num_epochs=10, eval_every=1, save_dir=None):
        """Full training loop."""
        best_f1 = 0
        history = []

        for epoch in range(num_epochs):
            train_loss = self.train_epoch()

            if (epoch + 1) % eval_every == 0:
                preds, labels, texts = self.evaluate()
                from utils.evaluator import compute_ner_metrics
                metrics = compute_ner_metrics(preds, labels)
                history.append({
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    **metrics,
                })
                print(f"Epoch {epoch+1}: loss={train_loss:.4f}, "
                      f"P={metrics['precision']:.4f}, "
                      f"R={metrics['recall']:.4f}, "
                      f"F1={metrics['f1']:.4f}")

                if metrics["f1"] > best_f1 and save_dir:
                    best_f1 = metrics["f1"]
                    import os
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save(
                        self.model.state_dict(),
                        os.path.join(save_dir, "bert_crf_best.pt"),
                    )

        return history
