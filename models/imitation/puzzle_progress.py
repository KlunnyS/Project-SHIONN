"""Visual recurrent progress conditioning for the cube-button puzzle."""

import torch
from torch import nn

from .recurrent import RecurrentBinnedPolicy

PUZZLE_PROGRESS_ARCHITECTURE = "shionn_imitation_v5_gru_puzzle_progress_binned"
PUZZLE_PHASES = ("approach_pickup", "carry_place", "reach_exit")
PUZZLE_PROGRESS_FINE_AUX_ARCHITECTURE = "shionn_imitation_v5_gru_puzzle_progress_fine_aux_binned"


class PuzzleProgressPolicy(RecurrentBinnedPolicy):
    """Predict phase from frame history and use it to condition action logits."""

    def __init__(self, dx_classes, dy_classes, hidden_size=256, feature_gate=False):
        super().__init__(dx_classes, dy_classes, hidden_size, feature_gate)
        self.progress_head = nn.Linear(hidden_size, len(PUZZLE_PHASES))
        self.progress_action_heads = nn.ModuleDict({
            name: nn.Linear(len(PUZZLE_PHASES), head.out_features, bias=False)
            for name, head in self.binary_heads.items()
        })
        self.progress_action_heads["mouse_dx_logits"] = nn.Linear(
            len(PUZZLE_PHASES), dx_classes, bias=False
        )
        self.progress_action_heads["mouse_dy_logits"] = nn.Linear(
            len(PUZZLE_PHASES), dy_classes, bias=False
        )
        # A recurrent baseline can be transferred without disturbing its actions.
        for head in self.progress_action_heads.values():
            nn.init.zeros_(head.weight)

    def forward(self, frames, hidden=None, valid=None, return_features=False):
        actions, hidden, features = super().forward(frames, hidden, valid, return_features=True)
        progress_logits = self.progress_head(features)
        progress = torch.softmax(progress_logits, dim=-1)
        for name, head in self.progress_action_heads.items():
            actions[name] = actions[name] + head(progress)
        actions["progress_logits"] = progress_logits
        if return_features:
            return actions, hidden, features
        return actions, hidden


class FineAuxiliaryPuzzleProgressPolicy(PuzzleProgressPolicy):
    """Coarse action policy plus a fine auxiliary readout from the same GRU.

    The fine head never conditions action logits. Its supervised loss can shape
    the shared recurrent representation while preserving the coarse policy's
    action outputs exactly at initialization.
    """

    def __init__(self, dx_classes, dy_classes, hidden_size=256, feature_gate=False,
                 fine_phase_count=9):
        super().__init__(dx_classes, dy_classes, hidden_size, feature_gate)
        if fine_phase_count < 2:
            raise ValueError("Fine auxiliary phase head needs at least two classes")
        self.fine_progress_head = nn.Linear(hidden_size, fine_phase_count)

    def forward(self, frames, hidden=None, valid=None, return_features=False):
        actions, hidden, features = super().forward(
            frames, hidden=hidden, valid=valid, return_features=True,
        )
        actions["fine_progress_logits"] = self.fine_progress_head(features)
        if return_features:
            return actions, hidden, features
        return actions, hidden


def reviewed_phase_boundaries(manifests, labels):
    """Validate optional, operator-reviewed visible phase transitions.

    A ``None`` value keeps an episode in action training without inventing
    phase labels. The training caller separately requires at least one
    reviewed training episode before enabling the auxiliary objective.
    """
    boundaries = []
    for episode in manifests:
        value = labels[episode.name]
        if value is None:
            boundaries.append(None)
            continue
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{episode.name}: phase boundaries must be null or a pair")
        pickup, placement = value
        if (
            type(pickup) is not int or type(placement) is not int
            or not 0 < pickup < placement < episode.frame_count
        ):
            raise ValueError(f"{episode.name}: invalid reviewed pickup and placement frames")
        boundaries.append((pickup, placement))
    return boundaries
