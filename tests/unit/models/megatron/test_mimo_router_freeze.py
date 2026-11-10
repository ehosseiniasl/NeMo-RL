from types import SimpleNamespace

import pytest
import torch


@pytest.mark.mcore
@pytest.mark.parametrize(
    "wrapper", ["plain", "language", "llava", "thinker", "encoder"]
)
@pytest.mark.parametrize("model_list", [False, True])
def test_mimo_router_freeze_preserves_optimizer_scope(
    wrapper: str, model_list: bool
) -> None:
    from nemo_rl.models.megatron.setup import freeze_moe_router_weights

    routers = [torch.nn.Linear(3, 2, bias=False) for _ in range(3)]
    mtp_router = torch.nn.Linear(3, 2, bias=False)

    def module(**children: torch.nn.Module) -> torch.nn.Module:
        result = torch.nn.Module()
        for name, child in children.items():
            result.add_module(name, child)
        return result

    language = SimpleNamespace(
        decoder=torch.nn.ModuleList(
            [
                module(mlp=module(router=routers[0])),
                module(moe_layer=module(mlp=module(router=routers[1]))),
                module(inner_layer=module(mlp=module(router=routers[2]))),
            ]
        ),
        mtp=module(router=mtp_router),
    )
    models = {
        "plain": language,
        "language": SimpleNamespace(language_model=language),
        "llava": SimpleNamespace(llava_model=SimpleNamespace(language_model=language)),
        "thinker": SimpleNamespace(thinker=SimpleNamespace(language_model=language)),
        "encoder": SimpleNamespace(language_model=None),
    }
    model = [models[wrapper]] if model_list else models[wrapper]
    before = [router.weight.detach().clone() for router in routers]
    mtp_before = mtp_router.weight.detach().clone()
    expert = torch.nn.Parameter(torch.ones(3))
    assert freeze_moe_router_weights(model) is model
    frozen = wrapper != "encoder"
    assert all(router.weight.requires_grad != frozen for router in routers)
    parameters = [expert, mtp_router.weight, *(router.weight for router in routers)]
    optimizer = torch.optim.SGD([p for p in parameters if p.requires_grad], lr=0.1)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all((id(router.weight) in optimizer_ids) != frozen for router in routers)
    sum(parameter.sum() for parameter in parameters).backward()
    optimizer.step()
    for router, original in zip(routers, before):
        assert torch.equal(router.weight, original) == frozen
        assert (router.weight.grad is None) == frozen
    assert not torch.equal(mtp_router.weight, mtp_before)
    assert not torch.equal(expert, torch.ones(3))
