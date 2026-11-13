from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def _module(**children: torch.nn.Module) -> torch.nn.Module:
    result = torch.nn.Module()
    for name, child in children.items():
        result.add_module(name, child)
    return result


def _language_model() -> torch.nn.Module:
    indexer = _module(
        linear_q=torch.nn.Linear(3, 2, bias=False),
        linear_k=torch.nn.Linear(3, 2, bias=False),
    )
    attention = _module(
        core_attention=_module(indexer=indexer),
        linear_proj=torch.nn.Linear(3, 3, bias=False),
    )
    return _module(
        decoder=_module(layers=torch.nn.ModuleList([_module(self_attention=attention)]))
    )


@pytest.mark.mcore
@pytest.mark.parametrize(
    "wrapper", ["plain", "language", "llava", "thinker", "encoder"]
)
@pytest.mark.parametrize("model_list", [False, True])
def test_freeze_dsa_indexer_freezes_only_the_indexer(
    wrapper: str, model_list: bool
) -> None:
    from nemo_rl.models.megatron.setup import freeze_dsa_indexer_weights

    language = _language_model()
    models = {
        "plain": language,
        "language": SimpleNamespace(language_model=language),
        "llava": SimpleNamespace(llava_model=SimpleNamespace(language_model=language)),
        "thinker": SimpleNamespace(thinker=SimpleNamespace(language_model=language)),
        "encoder": SimpleNamespace(language_model=None),
    }
    model = [models[wrapper]] if model_list else models[wrapper]
    assert freeze_dsa_indexer_weights(model) is model
    frozen = wrapper != "encoder"
    for name, param in language.named_parameters():
        assert param.requires_grad != (frozen and ".indexer." in name), name


@pytest.mark.mcore
def test_freeze_dsa_indexer_raises_without_an_indexer() -> None:
    from nemo_rl.models.megatron.setup import freeze_dsa_indexer_weights

    language = _module(decoder=_module(linear=torch.nn.Linear(3, 3, bias=False)))
    with pytest.raises(ValueError, match="no sparse-attention indexer"):
        freeze_dsa_indexer_weights(language)


@pytest.mark.mcore
@pytest.mark.parametrize("other_stages", [0, 2])
def test_freeze_dsa_indexer_counts_over_the_pipeline(other_stages: int) -> None:
    from nemo_rl.models.megatron.setup import freeze_dsa_indexer_weights

    stage = _module(decoder=_module(linear=torch.nn.Linear(3, 3, bias=False)))
    stage.pp_group = object()

    def all_reduce(count: torch.Tensor, group: object) -> None:
        assert group is stage.pp_group
        count.add_(other_stages)

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=1),
        patch("torch.distributed.all_reduce", side_effect=all_reduce),
        patch("torch.cuda.current_device", return_value="cpu"),
    ):
        if other_stages:
            assert freeze_dsa_indexer_weights(stage) is stage
        else:
            with pytest.raises(ValueError, match="no sparse-attention indexer"):
                freeze_dsa_indexer_weights(stage)
