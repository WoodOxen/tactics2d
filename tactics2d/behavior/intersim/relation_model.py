# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tactics2D-native VectorNet relation predictor implementation."""

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Adapted from InterSim (github.com/Tsinghua-MARS-Lab/InterSim), MIT,
# Copyright (c) 2022 Tsinghua MARS Lab.

_HIDDEN = 128


class _LayerNorm(nn.Module):
    """Layer normalization with ``weight``/``bias`` parameters."""

    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class _MLP(nn.Module):
    """Linear + layer norm + ReLU."""

    def __init__(self, in_features, out_features=None):
        super().__init__()
        if out_features is None:
            out_features = in_features
        self.linear = nn.Linear(in_features, out_features)
        self.layer_norm = _LayerNorm(out_features)

    def forward(self, hidden_states):
        hidden_states = self.linear(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        return F.relu(hidden_states)


class _SubGraph(nn.Module):
    """VectorNet sub-graph over one polyline (three 128->64 MLPs + pooling)."""

    def __init__(self, depth=3, hidden_size=_HIDDEN):
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList([_MLP(hidden_size, hidden_size // 2) for _ in range(depth)])

    def forward(self, hidden_states: Tensor, vector_num: Optional[List[int]] = None):
        batch_size = hidden_states.shape[0]
        max_num_vectors = hidden_states.shape[1]
        if vector_num is None:
            vector_num = [max_num_vectors] * batch_size
        hidden_size = hidden_states.shape[2]
        device = hidden_states.device

        valid = (
            torch.arange(max_num_vectors, device=device)[None]
            < torch.as_tensor(vector_num, device=device)[:, None]
        )
        for layer in self.layers:
            encoded_hidden_states = layer(hidden_states)
            masked = encoded_hidden_states.masked_fill(~valid[..., None], -10000.0)
            prefix = torch.cummax(masked, dim=1).values
            suffix = torch.flip(torch.cummax(torch.flip(masked, dims=[1]), dim=1).values, dims=[1])
            fill = masked.new_full((batch_size, 1, hidden_size // 2), -10000.0)
            left = torch.cat([fill, prefix[:, :-1]], dim=1)
            right = torch.cat([suffix[:, 1:], fill], dim=1)
            pooled = torch.maximum(left, right).clamp_min(0.0)
            hidden_states = torch.cat((encoded_hidden_states, pooled), dim=-1)
        return torch.max(hidden_states, dim=1)[0]


class _GlobalGraph(nn.Module):
    """Single-head self attention (global graph)."""

    def __init__(self, hidden_size, attention_head_size=None):
        super().__init__()
        if attention_head_size is None:
            attention_head_size = hidden_size
        self.attention_head_size = attention_head_size
        self.num_attention_heads = 1
        self.all_head_size = attention_head_size
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

    def forward(self, hidden_states, attention_mask=None):
        query_layer = self.query(hidden_states)
        key_layer = self.key(hidden_states)
        value_layer = self.value(hidden_states)
        attention_scores = torch.matmul(
            query_layer / math.sqrt(self.attention_head_size), key_layer.transpose(-1, -2)
        )
        if attention_mask is not None:
            extended = (1.0 - attention_mask) * -10000.0
            attention_scores = attention_scores + extended
        attention_probs = F.softmax(attention_scores, dim=-1)
        return torch.matmul(attention_probs, value_layer)


class _GlobalGraphRes(nn.Module):
    """Concatenation of two global graphs (residual-style)."""

    def __init__(self, hidden_size):
        super().__init__()
        self.global_graph = _GlobalGraph(hidden_size, hidden_size // 2)
        self.global_graph2 = _GlobalGraph(hidden_size, hidden_size // 2)

    def forward(self, hidden_states, attention_mask=None):
        return torch.cat(
            [
                self.global_graph(hidden_states, attention_mask),
                self.global_graph2(hidden_states, attention_mask),
            ],
            dim=-1,
        )


class _CrossAttention(nn.Module):
    """Query/key/value cross attention (laneGCN_A2L)."""

    def __init__(self, hidden_size):
        super().__init__()
        self.attention_head_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, query, key_value):
        query_layer = self.query(query)
        key_layer = self.key(key_value)
        value_layer = self.value(key_value)
        scores = torch.matmul(
            query_layer / math.sqrt(self.attention_head_size), key_layer.transpose(-1, -2)
        )
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, value_layer)


class _DecoderResCat(nn.Module):
    """Residual-cat MLP decoder used by the relation head."""

    def __init__(self, in_features, out_features=2):
        super().__init__()
        self.mlp = _MLP(in_features, _HIDDEN)
        self.fc = nn.Linear(_HIDDEN + in_features, out_features)

    def forward(self, hidden_states):
        hidden_states = torch.cat([hidden_states, self.mlp(hidden_states)], dim=-1)
        return self.fc(hidden_states)


def _merge_tensors(tensors: List[Tensor], device) -> Tuple[Tensor, List[int]]:
    lengths = [tensor.shape[0] for tensor in tensors]
    res = torch.zeros([len(tensors), max(lengths), _HIDDEN], device=device)
    for i, tensor in enumerate(tensors):
        res[i][: tensor.shape[0]] = tensor
    return res, lengths


def _merge_sub_graph(tensor_list_list, module, device):
    """Run the sub-graph over every polyline of every sample."""

    output_tensor_list = []
    for tensor_list in tensor_list_list:
        inputs, lengths = _merge_tensors(tensor_list, device)
        outputs = module(inputs, lengths)
        output_tensor_list.append(outputs)
    return output_tensor_list


class RelationVectorNet(nn.Module):
    """Relation-only VectorNet matching the relation checkpoint structure.

    The sub-graph encodes each agent/road polyline, ``laneGCN_A2L`` refreshes
    lane states with the reactor, and the relation head scores the pair.
    """

    def __init__(self):
        super().__init__()
        self.sub_graph = _SubGraph(depth=3, hidden_size=_HIDDEN)
        self.global_graph = _GlobalGraphRes(_HIDDEN)
        self.laneGCN_A2L = _CrossAttention(_HIDDEN)
        self.decoder = nn.Module()
        self.decoder.inf_r_decoder = _DecoderResCat(in_features=_HIDDEN * 2, out_features=2)

    @torch.inference_mode()
    def forward(
        self, matrix: np.ndarray, polyline_spans: List[slice], map_start_polyline_idx: int, device
    ) -> np.ndarray:
        """Score one reactor/influencer pair.

        Args:
            matrix: ``(R, 128)`` feature rows (agents then roads).
            polyline_spans: per-polyline row slices.
            map_start_polyline_idx: number of agent polylines (road spans
                follow the agent spans).
            device: torch device.

        Returns:
            Two-class softmax scores (influencer index 0, reactor index 1).
        """

        tensor_list = [
            torch.tensor(matrix[span], device=device, dtype=torch.float32)
            for span in polyline_spans
        ]
        element_states = _merge_sub_graph([tensor_list], self.sub_graph, device)[0]

        agent_states = element_states[:map_start_polyline_idx]
        lane_states = element_states[map_start_polyline_idx:]
        lanes = lane_states.unsqueeze(0)
        lane_query = torch.cat([lanes, agent_states[0:1].unsqueeze(0)], dim=1)
        lanes = lanes + self.laneGCN_A2L(lanes, lane_query)
        element_states = torch.cat([agent_states, lanes.squeeze(0)])

        inputs, lengths = _merge_tensors([element_states], device)
        num_polylines = inputs.shape[1]
        attention_mask = torch.zeros([1, num_polylines, num_polylines], device=device)
        attention_mask[0][: lengths[0]][: lengths[0]].fill_(1)

        hidden_states = self.global_graph(inputs, attention_mask)  # [1, P, 128]
        pair_hidden = hidden_states[:, :2].reshape(1, -1)  # [1, 256]
        confidences = self.decoder.inf_r_decoder(pair_hidden)
        scores = torch.exp(F.log_softmax(confidences, dim=-1))
        return scores.detach().cpu().numpy()

    @torch.inference_mode()
    def forward_many(self, mappings: List[dict], device) -> np.ndarray:
        """Score multiple reactor/influencer mappings in one model pass."""

        if not mappings:
            return np.zeros((0, 2), dtype=np.float32)

        tensor_lists = [
            [
                torch.tensor(mapping["matrix"][span], device=device, dtype=torch.float32)
                for span in mapping["polyline_spans"]
            ]
            for mapping in mappings
        ]
        # Keep each mapping's historical sub-graph padding boundary. Combining
        # polylines from mappings with different maximum lengths changes the
        # released model's padded reduction by a small but observable amount.
        state_lists = _merge_sub_graph(tensor_lists, self.sub_graph, device)

        element_states = []
        for mapping, states in zip(mappings, state_lists):
            map_start = mapping["map_start_polyline_idx"]
            agent_states = states[:map_start]
            lane_states = states[map_start:]
            if len(lane_states):
                lanes = lane_states.unsqueeze(0)
                lane_query = torch.cat([lanes, agent_states[0:1].unsqueeze(0)], dim=1)
                lanes = lanes + self.laneGCN_A2L(lanes, lane_query)
                states = torch.cat([agent_states, lanes.squeeze(0)])
            element_states.append(states)

        inputs, lengths = _merge_tensors(element_states, device)
        num_polylines = inputs.shape[1]
        attention_mask = torch.zeros(
            [len(element_states), num_polylines, num_polylines], device=device
        )
        for index, length in enumerate(lengths):
            attention_mask[index, :length, :length] = 1
        hidden_states = self.global_graph(inputs, attention_mask)
        pair_hidden = hidden_states[:, :2].reshape(len(element_states), -1)
        confidences = self.decoder.inf_r_decoder(pair_hidden)
        scores = torch.exp(F.log_softmax(confidences, dim=-1))
        return scores.detach().cpu().numpy()

    @classmethod
    def from_checkpoint(cls, bin_path: str, device: str = "cpu") -> "RelationVectorNet":
        """Load a relation checkpoint into the relation-only VectorNet."""

        model = cls()
        state_dict = torch.load(bin_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        missing = [key for key in model.state_dict() if key not in state_dict]
        if missing:
            raise ValueError(f"Relation checkpoint is missing parameters: {missing}")
        model.to(device)
        model.eval()
        return model
