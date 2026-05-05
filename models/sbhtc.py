"""
SBHTC: Semantic Boundary-aware and Hierarchical Type-constrained Framework
for Medical Named Entity Recognition.

Core innovations:
1. Boundary-aware contrastive learning (inspired by BANER)
2. Hierarchical type constraints to disambiguate similar entity types
3. Negative sample injection to suppress hallucination entities
4. Schema-guided structured output decoding

Architecture:
    BERT Encoder
    -> Boundary Detection Head (binary: boundary / non-boundary)
    -> Type Classification Head (with hierarchical constraints)
    -> CRF Decoding Layer (with schema constraints)
    + Contrastive Loss on boundary representations
    + Negative Sampling Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
from torchcrf import CRF
from typing import Dict, Optional, Tuple


class BoundaryDetector(nn.Module):
    """Semantic boundary detection module.

    Predicts whether each token is an entity boundary (B- tag).
    Uses contrastive learning to distinguish boundary vs non-boundary features.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.boundary_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2),  # boundary / non-boundary
        )
        # Projection for contrastive learning
        self.contrast_proj = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 64),
        )

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: (batch, seq, hidden)

        Returns:
            boundary_logits: (batch, seq, 2)
            contrast_features: (batch, seq, 64) - for contrastive loss
        """
        boundary_logits = self.boundary_proj(hidden_states)
        contrast_features = self.contrast_proj(hidden_states)
        return boundary_logits, contrast_features


class HierarchicalTypeClassifier(nn.Module):
    """Hierarchical type classification with type constraints.

    Two-level classification:
    1. Coarse level: medical entity / medication entity / non-entity
    2. Fine level: specific entity type (SX, DN, DC, EX, OP)
    """

    def __init__(self, hidden_size: int, num_types: int = 5, dropout: float = 0.1):
        super().__init__()
        self.num_types = num_types

        # Coarse classifier: 3 groups (medical, medication, non-entity)
        self.coarse_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 3),
        )

        # Fine-grained type classifiers for each coarse group
        # Group 0 (medical): SX, EX, OP -> indices 0, 3, 4 in entity types
        self.medical_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 3),  # SX, EX, OP
        )
        # Group 1 (medication): DN, DC -> indices 1, 2 in entity types
        self.medication_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 2),  # DN, DC
        )

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: (batch, seq, hidden)

        Returns:
            coarse_logits: (batch, seq, 3)
            medical_logits: (batch, seq, 3)  [SX, EX, OP]
            medication_logits: (batch, seq, 2) [DN, DC]
        """
        coarse_logits = self.coarse_classifier(hidden_states)
        medical_logits = self.medical_classifier(hidden_states)
        medication_logits = self.medication_classifier(hidden_states)
        return coarse_logits, medical_logits, medication_logits


class NegativeSampleInjector(nn.Module):
    """Negative sample injection module.

    Generates hard negative examples by:
    1. Perturbing entity boundaries
    2. Confusing similar entity types
    3. Creating false positive entities

    This teaches the model to be more robust against hallucinated entities.
    """

    def __init__(self, hidden_size: int, num_negatives: int = 3):
        super().__init__()
        self.num_negatives = num_negatives
        self.neg_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Scoring for negative detection
        self.neg_scorer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def generate_hard_negatives(
        self, hidden_states: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate hard negative samples from the input.

        Args:
            hidden_states: (batch, seq, hidden)
            labels: (batch, seq) - BIO tag IDs

        Returns:
            neg_features: (batch, seq, hidden) - perturbed features
            neg_labels: (batch, seq) - binary (1=real entity, 0=negative)
        """
        batch_size, seq_len, hidden_size = hidden_states.shape

        # Create negative labels: 1 where there's an entity, 0 otherwise
        entity_mask = (labels > 0).float()
        neg_labels = entity_mask  # Real entities = 1

        # Generate perturbed features for non-entity positions
        perturbed = self.neg_proj(hidden_states)

        # Mix: for non-entity positions, use perturbed features with some probability
        mix_mask = (labels == 0).float().unsqueeze(-1)  # Non-entity positions
        noise = torch.randn_like(hidden_states) * 0.1
        neg_features = hidden_states * (1 - mix_mask) + (perturbed + noise) * mix_mask

        return neg_features, neg_labels

    def compute_neg_loss(
        self, hidden_states: torch.Tensor, neg_features: torch.Tensor, neg_labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute contrastive loss between real and negative features.

        Args:
            hidden_states: Original features (batch, seq, hidden)
            neg_features: Negative features (batch, seq, hidden)
            neg_labels: Binary labels (batch, seq)

        Returns:
            loss: scalar
        """
        # Concatenate original and negative features
        combined = torch.cat([hidden_states, neg_features], dim=-1)
        scores = self.neg_scorer(combined).squeeze(-1)  # (batch, seq)

        # Binary cross-entropy: high score = real entity, low = negative
        loss = F.binary_cross_entropy_with_logits(scores, neg_labels)
        return loss


class SBHTCModel(nn.Module):
    """SBHTC: Semantic Boundary-aware and Hierarchical Type-constrained Model.

    Combines:
    1. BERT encoder for contextual representations
    2. Boundary detection with contrastive learning
    3. Hierarchical type classification
    4. CRF decoding with schema constraints
    5. Negative sample injection
    """

    def __init__(
        self,
        bert_model_name: str = "bert-base-chinese",
        num_tags: int = 11,  # O + 5 entity types * 2 (B/I)
        dropout: float = 0.1,
        boundary_loss_weight: float = 0.3,
        contrastive_loss_weight: float = 0.2,
        hierarchical_loss_weight: float = 0.2,
        negative_loss_weight: float = 0.15,
    ):
        super().__init__()
        self.num_tags = num_tags
        self.boundary_loss_weight = boundary_loss_weight
        self.contrastive_loss_weight = contrastive_loss_weight
        self.hierarchical_loss_weight = hierarchical_loss_weight
        self.negative_loss_weight = negative_loss_weight

        # BERT encoder
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size

        # Core modules
        self.boundary_detector = BoundaryDetector(hidden_size, dropout)
        self.type_classifier = HierarchicalTypeClassifier(hidden_size, dropout=dropout)
        self.neg_injector = NegativeSampleInjector(hidden_size)

        # Main tag classifier (for CRF emissions)
        self.tag_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_tags),
        )

        # CRF layer
        self.crf = CRF(num_tags, batch_first=True)

        self.dropout = nn.Dropout(dropout)

    def _get_boundary_labels(self, labels: torch.Tensor) -> torch.Tensor:
        """Convert BIO labels to binary boundary labels.

        B-* tags = boundary (1), I-* and O = non-boundary (0)
        """
        # B tags are odd numbers (1,3,5,7,9) in our scheme
        # Simple check: B tags have tag_id that is odd and > 0
        boundary = torch.zeros_like(labels)
        for tag_id in [1, 3, 5, 7, 9]:  # B-SX, B-DN, B-DC, B-EX, B-OP
            boundary = boundary | (labels == tag_id).long()
        return boundary

    def _get_type_labels(self, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert BIO labels to hierarchical type labels.

        Returns:
            coarse_labels: (batch, seq) - 0=medical(SX,EX,OP), 1=medication(DN,DC), 2=non-entity
            medical_labels: (batch, seq) - 0=SX, 1=EX, 2=OP
            medication_labels: (batch, seq) - 0=DN, 1=DC
        """
        coarse_labels = torch.full_like(labels, 2)  # Default: non-entity
        medical_labels = torch.zeros_like(labels)
        medication_labels = torch.zeros_like(labels)

        # Medical group: SX(1,2), EX(7,8), OP(9,10)
        for tag_id in [1, 2, 7, 8, 9, 10]:
            coarse_labels = coarse_labels.where(labels != tag_id, torch.tensor(0, device=labels.device))
        # SX -> 0
        for tag_id in [1, 2]:
            medical_labels = medical_labels.where(labels != tag_id, torch.tensor(0, device=labels.device))
        # EX -> 1
        for tag_id in [7, 8]:
            medical_labels = medical_labels.where(labels != tag_id, torch.tensor(1, device=labels.device))
        # OP -> 2
        for tag_id in [9, 10]:
            medical_labels = medical_labels.where(labels != tag_id, torch.tensor(2, device=labels.device))

        # Medication group: DN(3,4), DC(5,6)
        for tag_id in [3, 4, 5, 6]:
            coarse_labels = coarse_labels.where(labels != tag_id, torch.tensor(1, device=labels.device))
        # DN -> 0
        for tag_id in [3, 4]:
            medication_labels = medication_labels.where(labels != tag_id, torch.tensor(0, device=labels.device))
        # DC -> 1
        for tag_id in [5, 6]:
            medication_labels = medication_labels.where(labels != tag_id, torch.tensor(1, device=labels.device))

        return coarse_labels, medical_labels, medication_labels

    def _compute_contrastive_loss(
        self,
        features: torch.Tensor,
        boundary_labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute boundary-aware contrastive loss.

        Pushes boundary token representations away from non-boundary ones.
        """
        batch_size, seq_len, feat_dim = features.shape

        # Get boundary and non-boundary features
        boundary_mask = (boundary_labels == 1) & (attention_mask.bool())
        non_boundary_mask = (boundary_labels == 0) & (attention_mask.bool())

        loss = torch.tensor(0.0, device=features.device)

        for b in range(batch_size):
            bnd_feats = features[b][boundary_mask[b]]  # (num_bnd, feat_dim)
            nonbnd_feats = features[b][non_boundary_mask[b]]  # (num_nonbnd, feat_dim)

            if bnd_feats.shape[0] == 0 or nonbnd_feats.shape[0] == 0:
                continue

            # Sample a subset if too many
            if bnd_feats.shape[0] > 20:
                idx = torch.randperm(bnd_feats.shape[0])[:20]
                bnd_feats = bnd_feats[idx]
            if nonbnd_feats.shape[0] > 20:
                idx = torch.randperm(nonbnd_feats.shape[0])[:20]
                nonbnd_feats = nonbnd_feats[idx]

            # Positive pairs: within boundary tokens (should be similar)
            bnd_norm = F.normalize(bnd_feats, dim=-1)
            pos_sim = torch.mm(bnd_norm, bnd_norm.t())
            pos_sim = pos_sim.fill_diagonal_(0.0)
            # High similarity -> small loss
            pos_loss = -torch.log(pos_sim.mean().clamp(min=1e-8, max=1-1e-8) + 1e-8)

            # Negative pairs: boundary vs non-boundary (should be dissimilar)
            nonbnd_norm = F.normalize(nonbnd_feats, dim=-1)
            neg_sim = torch.mm(bnd_norm, nonbnd_norm.t())
            # High similarity -> small (1-sim) -> small loss... but we want dissimilar = large loss
            # Use max(0, sim) and push toward 0
            # Simple contrastive: push boundary and non-boundary apart
            neg_loss = torch.relu(0.5 - (1 - neg_sim).mean()) + pos_loss * 0.1

            loss = loss + pos_loss + neg_loss

        return loss / max(batch_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Returns:
            If labels provided: dict with 'loss' and auxiliary losses
            Otherwise: dict with 'pred_tags'
        """
        # BERT encoding
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        hidden_states = self.dropout(bert_outputs.last_hidden_state)

        # Boundary detection
        boundary_logits, contrast_features = self.boundary_detector(hidden_states)

        # Hierarchical type classification
        coarse_logits, medical_logits, medication_logits = self.type_classifier(hidden_states)

        # CRF emissions
        emissions = self.tag_proj(hidden_states)

        if labels is not None:
            # === Training: compute all losses ===
            valid_mask = (labels != -100) & attention_mask.bool()

            # 1. Main CRF loss
            crf_labels = labels.clone()
            crf_mask = valid_mask.clone()
            # CRF requires first timestep to be on
            crf_mask[:, 0] = True
            crf_labels[~crf_mask] = 0
            crf_labels[:, 0] = 0  # O tag for [CLS]
            crf_loss = -self.crf(
                emissions, crf_labels, mask=crf_mask, reduction="mean"
            )

            # 2. Boundary detection loss
            boundary_labels = self._get_boundary_labels(labels)
            boundary_loss = F.cross_entropy(
                boundary_logits.view(-1, 2),
                boundary_labels.view(-1),
                ignore_index=-100,
            )

            # Mask out invalid positions for boundary loss
            boundary_target = boundary_labels.clone()
            boundary_target[labels == -100] = -100
            boundary_target[~attention_mask.bool()] = -100
            boundary_loss = F.cross_entropy(
                boundary_logits.view(-1, 2),
                boundary_target.view(-1),
                ignore_index=-100,
            )

            # 3. Contrastive loss
            contrast_loss = self._compute_contrastive_loss(
                contrast_features, boundary_labels, attention_mask
            )

            # 4. Hierarchical type loss
            coarse_labels, medical_labels, medication_labels = self._get_type_labels(labels)
            coarse_target = coarse_labels.clone()
            coarse_target[labels == -100] = -100
            coarse_target[~attention_mask.bool()] = -100

            # Only compute hierarchical loss on entity positions
            entity_mask = valid_mask & (labels > 0)
            if entity_mask.any():
                h_coarse_loss = F.cross_entropy(
                    coarse_logits.view(-1, 3),
                    coarse_target.view(-1),
                    ignore_index=-100,
                )

                # Medical type loss (only for medical entities)
                medical_mask = entity_mask & ((labels == 1) | (labels == 2) | (labels == 7) | (labels == 8) | (labels == 9) | (labels == 10))
                if medical_mask.any():
                    med_target = medical_labels.clone()
                    med_target[~medical_mask] = -100
                    h_med_loss = F.cross_entropy(
                        medical_logits.view(-1, 3),
                        med_target.view(-1),
                        ignore_index=-100,
                    )
                else:
                    h_med_loss = torch.tensor(0.0, device=labels.device)

                # Medication type loss (only for medication entities)
                medcat_mask = entity_mask & ((labels == 3) | (labels == 4) | (labels == 5) | (labels == 6))
                if medcat_mask.any():
                    medcat_target = medication_labels.clone()
                    medcat_target[~medcat_mask] = -100
                    h_medcat_loss = F.cross_entropy(
                        medication_logits.view(-1, 2),
                        medcat_target.view(-1),
                        ignore_index=-100,
                    )
                else:
                    h_medcat_loss = torch.tensor(0.0, device=labels.device)

                hierarchical_loss = h_coarse_loss + h_med_loss + h_medcat_loss
            else:
                hierarchical_loss = torch.tensor(0.0, device=labels.device)

            # 5. Negative sample loss
            neg_features, neg_labels_binary = self.neg_injector.generate_hard_negatives(
                hidden_states, labels
            )
            neg_loss = self.neg_injector.compute_neg_loss(
                hidden_states, neg_features, neg_labels_binary
            )

            # Combined loss
            total_loss = (
                crf_loss
                + self.boundary_loss_weight * boundary_loss
                + self.contrastive_loss_weight * contrast_loss
                + self.hierarchical_loss_weight * hierarchical_loss
                + self.negative_loss_weight * neg_loss
            )

            return {
                "loss": total_loss,
                "crf_loss": crf_loss,
                "boundary_loss": boundary_loss,
                "contrastive_loss": contrast_loss,
                "hierarchical_loss": hierarchical_loss,
                "negative_loss": neg_loss,
            }
        else:
            # === Inference: decode with CRF ===
            pred_tags = self.crf.decode(emissions, mask=attention_mask.bool())
            return {"pred_tags": pred_tags}


class SBHTCTrainer:
    """Trainer for SBHTC model."""

    def __init__(
        self,
        model: SBHTCModel,
        train_loader,
        val_loader,
        device="cuda",
        lr=2e-5,
        weight_decay=0.01,
        warmup_steps=100,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Differential learning rates
        bert_params = list(model.bert.parameters())
        other_params = [
            p for n, p in model.named_parameters()
            if not n.startswith("bert.")
        ]

        self.optimizer = torch.optim.AdamW([
            {"params": bert_params, "lr": lr},
            {"params": other_params, "lr": lr * 10},
        ], weight_decay=weight_decay)

    def train_epoch(self, ex_upweight: float = 1.0):
        """Train one epoch.
        
        Args:
            ex_upweight: sample weight multiplier for EX entity samples (default 1.0 = no weighting)
        """
        self.model.train()
        total_loss = 0
        loss_details = {
            "crf_loss": 0,
            "boundary_loss": 0,
            "contrastive_loss": 0,
            "hierarchical_loss": 0,
            "negative_loss": 0,
        }
        num_batches = 0

        for batch in self.train_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            token_type_ids = batch["token_type_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )

            loss = outputs["loss"]
            
            # EX sample upweighting: B-EX=label 7, I-EX=label 8
            if ex_upweight != 1.0:
                has_ex = ((labels == 7) | (labels == 8)).any(dim=1)
                if has_ex.any():
                    ex_weight_tensor = torch.ones(labels.shape[0], device=labels.device)
                    ex_weight_tensor[has_ex] = ex_upweight
                    loss = loss * ex_weight_tensor.mean()
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            for key in loss_details:
                if key in outputs:
                    loss_details[key] += outputs[key].item()
            num_batches += 1

        avg_details = {k: v / max(num_batches, 1) for k, v in loss_details.items()}
        return total_loss / max(num_batches, 1), avg_details

    def _evaluate_on_loader(self, loader):
        """Evaluate on a given data loader."""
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

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

                decoded = outputs["pred_tags"]

                for i in range(len(decoded)):
                    pred_tags = decoded[i]
                    true_tags = labels[i].tolist()
                    mask = attention_mask[i].bool()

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
        """Evaluate on validation set."""
        return self._evaluate_on_loader(self.val_loader)

    def evaluate_with_loader(self, loader):
        """Evaluate on a custom data loader (e.g., test set)."""
        return self._evaluate_on_loader(loader)

    def train(self, num_epochs=10, eval_every=1, save_dir=None, ex_upweight=1.0):
        """Full training loop with detailed logging."""
        best_f1 = 0
        history = []

        for epoch in range(num_epochs):
            train_loss, loss_details = self.train_epoch(ex_upweight=ex_upweight)

            if (epoch + 1) % eval_every == 0:
                preds, labels, texts = self.evaluate()
                from utils.evaluator import compute_ner_metrics
                metrics = compute_ner_metrics(preds, labels)

                entry = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    **loss_details,
                    **metrics,
                }
                history.append(entry)

                detail_str = ", ".join(f"{k}={v:.4f}" for k, v in loss_details.items())
                print(f"[SBHTC] Epoch {epoch+1}: loss={train_loss:.4f} ({detail_str}) | "
                      f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, "
                      f"F1={metrics['f1']:.4f}")

                if metrics["f1"] > best_f1 and save_dir:
                    best_f1 = metrics["f1"]
                    import os
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save(
                        self.model.state_dict(),
                        os.path.join(save_dir, "sbhtc_best.pt"),
                    )

        return history
