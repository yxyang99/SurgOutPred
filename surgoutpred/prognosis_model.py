import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .features import normalize_features


PROJECTION_DIM = 64
INSTANCE_PROJECTION_DIM = 23
STEM_DIM = 192
NUM_EXPERTS = 8
LSE_TAU = 3.66


def _apply_additional_mask(mask, probability=0.5):
    additional = (torch.rand(mask.shape, device=mask.device) < probability) & ~mask
    return mask | additional


def _masked_lse_pool(logits, mask):
    values = logits.masked_fill(mask, -torch.inf)
    maximum = values.max(dim=1, keepdim=True).values
    maximum = torch.where(
        torch.isfinite(maximum),
        maximum,
        torch.zeros_like(maximum),
    )
    valid_length = (~mask).sum(dim=1).clamp(min=1)
    shifted = torch.where(mask, torch.zeros_like(values), values - maximum)
    exponentials = torch.exp(LSE_TAU * shifted) * (~mask).to(logits.dtype)
    mean = exponentials.sum(dim=1) / valid_length
    return torch.log(mean.clamp(min=1e-12)) / LSE_TAU + maximum.squeeze(1)


class BiasedAttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn_mode = "linear"
        self.activation = F.gelu
        self.ffn_linear = nn.Linear(PROJECTION_DIM, PROJECTION_DIM)
        self.dropout = nn.Dropout(0.1)
        self.norm1 = nn.Identity()
        self.norm2 = nn.Identity()
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.nhead = 2
        self.self_attn = nn.MultiheadAttention(
            PROJECTION_DIM,
            self.nhead,
            dropout=0.1,
            batch_first=True,
        )

    def forward(self, values, confidence_bias):
        length = confidence_bias.shape[-1]
        attention_mask = confidence_bias.unsqueeze(1).repeat(
            self.nhead,
            length,
            1,
        )
        with sdpa_kernel([SDPBackend.MATH]):
            attended, _ = self.self_attn(
                values,
                values,
                values,
                attn_mask=attention_mask,
                need_weights=True,
            )
        values = self.norm1(values + self.dropout1(attended))
        feedforward = self.dropout(self.activation(self.ffn_linear(values)))
        return self.norm2(values + self.dropout2(feedforward))


class AttentionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_layers = nn.ModuleList([BiasedAttentionLayer()])
        self.modality_embedding = nn.Parameter(
            torch.randn(1, 4, PROJECTION_DIM)
        )
        nn.init.normal_(self.modality_embedding, std=0.02)
        self.confidence_scalar = nn.Parameter(
            torch.log(torch.tensor(torch.e - 1))
        )

    def forward(self, features, confidences, mask):
        values = torch.stack(features, dim=2)
        batch, time, views, dimension = values.shape
        values = values.view(batch * time, views, dimension)
        values = values + self.modality_embedding
        confidence_bias = F.softplus(self.confidence_scalar) * confidences.view(
            batch * time,
            views,
        )

        for layer in self.transformer_layers:
            values = layer(values, confidence_bias)

        values = values.mean(dim=1).view(batch, time, dimension)
        return values.masked_fill(mask.unsqueeze(-1), 0.0)


class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(
            input_size=PROJECTION_DIM,
            hidden_size=PROJECTION_DIM,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, values):
        values, _ = self.gru(values)
        return values


class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.Identity()
        self.model = GRUModel()
        self.residual = True
        self.res_proj = nn.Identity()

    def forward(self, values):
        residual = values
        values = self.model(self.norm(values))
        return self.res_proj(values) + residual


class MILBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.inst_stem = nn.Sequential(
            nn.Linear(46, INSTANCE_PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.all_proj_vis = nn.Sequential(
            nn.Linear(768, PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.all_proj_inst = nn.Sequential(
            nn.Linear(INSTANCE_PROJECTION_DIM, PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.all_proj_phase = nn.Sequential(
            nn.Linear(11, PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.all_proj_step = nn.Sequential(
            nn.Linear(21, PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.fusion = AttentionFusion()
        self.sequence = SequenceModel()
        self.stems = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Identity(),
                    nn.Linear(PROJECTION_DIM, STEM_DIM),
                )
                for _ in range(NUM_EXPERTS)
            ]
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.Linear(STEM_DIM, 1),
                )
                for _ in range(NUM_EXPERTS)
            ]
        )
        self.pred_head = nn.Sequential(
            nn.Identity(),
            nn.Linear(PROJECTION_DIM, STEM_DIM),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(STEM_DIM, 1),
        )

    def _forward(
        self,
        visual,
        phase,
        step,
        instances,
        instance_scores,
        instance_mask,
        phase_confidence,
        step_confidence,
        instrument_confidence,
        padding_mask,
        random_mask,
    ):
        batch, time = visual.shape[:2]
        if padding_mask is None:
            padding_mask = torch.zeros(
                batch,
                time,
                dtype=torch.bool,
                device=visual.device,
            )
        no_instrument = instance_mask.all(dim=-1)

        instance_values = self.inst_stem(instances)
        instance_values = instance_values * instance_scores.unsqueeze(-1)
        instance_values = instance_values.masked_fill(
            instance_mask.unsqueeze(-1),
            -torch.inf,
        )
        instance_values = instance_values.max(dim=2).values
        instance_values = instance_values.masked_fill(
            no_instrument.unsqueeze(-1),
            0.0,
        )

        projected = [
            self.all_proj_vis(visual),
            self.all_proj_inst(instance_values),
            self.all_proj_phase(phase),
            self.all_proj_step(step),
        ]
        confidences = torch.stack(
            [
                torch.ones_like(phase_confidence),
                instrument_confidence,
                phase_confidence,
                step_confidence,
            ],
            dim=-1,
        )
        values = self.fusion(projected, confidences, padding_mask)
        values = self.sequence(values)

        flat = values.reshape(batch * time, -1)
        expert_values = torch.stack(
            [stem(flat) for stem in self.stems],
            dim=0,
        )
        expert_logits = torch.stack(
            [
                head(expert_value).squeeze(-1)
                for head, expert_value in zip(self.heads, expert_values)
            ],
            dim=-1,
        )
        positive_gate = torch.softmax(expert_logits, dim=-1)
        negative_gate = torch.softmax(-expert_logits, dim=-1)
        timeline = (
            positive_gate * expert_logits
            + negative_gate * expert_logits
        ).sum(dim=-1)
        timeline = timeline.view(batch, time)
        mask = padding_mask | no_instrument
        timeline = timeline.masked_fill(mask, -torch.inf)
        aggregation_mask = (
            _apply_additional_mask(mask) if random_mask else mask
        )
        attention_logit = _masked_lse_pool(timeline, aggregation_mask)

        attention_values = timeline.masked_fill(aggregation_mask, -torch.inf)
        attention = torch.sigmoid(attention_values)
        attention = torch.where(
            aggregation_mask,
            torch.zeros_like(attention),
            attention,
        )
        attention = attention / (attention.sum(dim=1, keepdim=True) + 1e-6)
        video_feature = (attention.unsqueeze(-1) * values).sum(dim=1)
        video_logit = self.pred_head(video_feature).squeeze(-1)
        return {
            "video_logit": video_logit,
            "timeline": timeline,
            "attention_logit": attention_logit,
            "mask": mask,
            "expert_values": expert_values,
            "positive_gate": positive_gate.view(
                batch,
                time,
                NUM_EXPERTS,
            ),
            "negative_gate": negative_gate.view(
                batch,
                time,
                NUM_EXPERTS,
            ),
        }

    def forward(
        self,
        visual,
        phase,
        step,
        instances,
        instance_scores,
        instance_mask,
        phase_confidence,
        step_confidence,
        instrument_confidence,
        padding_mask=None,
    ):
        output = self._forward(
            visual,
            phase,
            step,
            instances,
            instance_scores,
            instance_mask,
            phase_confidence,
            step_confidence,
            instrument_confidence,
            padding_mask,
            random_mask=False,
        )
        return output["video_logit"], output["timeline"]

    def forward_train(
        self,
        visual,
        phase,
        step,
        instances,
        instance_scores,
        instance_mask,
        phase_confidence,
        step_confidence,
        instrument_confidence,
        padding_mask,
    ):
        return self._forward(
            visual,
            phase,
            step,
            instances,
            instance_scores,
            instance_mask,
            phase_confidence,
            step_confidence,
            instrument_confidence,
            padding_mask,
            random_mask=True,
        )


class DualBranchMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_mlp_mil = MILBranch()
        self.neg_mlp_mil = MILBranch()

    def forward(self, **features):
        risk_logit, risk_timeline = self.pos_mlp_mil(**features)
        safety_logit, safety_timeline = self.neg_mlp_mil(**features)
        return (
            risk_logit - safety_logit,
            risk_timeline,
            safety_timeline,
        )


def _to_model_inputs(features, device):
    return {
        "visual": torch.from_numpy(features["visual"]).unsqueeze(0).to(device),
        "phase": torch.from_numpy(features["phase"]).unsqueeze(0).to(device),
        "step": torch.from_numpy(features["step"]).unsqueeze(0).to(device),
        "instances": torch.from_numpy(features["instances"]).unsqueeze(0).to(device),
        "instance_scores": torch.from_numpy(features["instance_scores"]).unsqueeze(0).to(device),
        "instance_mask": torch.from_numpy(features["instance_mask"]).unsqueeze(0).to(device),
        "phase_confidence": torch.from_numpy(features["phase_confidence"]).unsqueeze(0).to(device),
        "step_confidence": torch.from_numpy(features["step_confidence"]).unsqueeze(0).to(device),
        "instrument_confidence": torch.from_numpy(features["instrument_confidence"]).unsqueeze(0).to(device),
    }


def run_prognosis_folds(features, checkpoint, fold_ids, device):
    probabilities = []
    risk_timelines = []
    safety_timelines = []

    for fold_id in fold_ids:
        fold = checkpoint["folds"][fold_id]
        normalized = normalize_features(features, fold["normalizer"])
        model_inputs = _to_model_inputs(normalized, device)

        for state_dict in fold["models"]:
            model = DualBranchMIL().to(device)
            model.load_state_dict(state_dict)
            model.eval()
            with torch.inference_mode():
                logit, risk_timeline, safety_timeline = model(**model_inputs)
            probabilities.append(torch.sigmoid(logit).item())
            risk_timelines.append(
                torch.sigmoid(risk_timeline[0]).cpu().numpy()
            )
            safety_timelines.append(
                torch.sigmoid(safety_timeline[0]).cpu().numpy()
            )

    return probabilities, risk_timelines, safety_timelines
