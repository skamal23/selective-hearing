from pathlib import Path

import torch

from selective_hearing.vendor.lr_asd import LRASDNetwork


def test_lrasd_checkpoint_loads_strictly_with_expected_key_count() -> None:
    checkpoint = (
        Path(__file__).parents[1] / "checkpoints/LR-ASD/pretrain_AVA.model"
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = LRASDNetwork()

    result = model.load_state_dict(state, strict=True)

    assert len(state) == 168
    assert result.missing_keys == []
    assert result.unexpected_keys == []
