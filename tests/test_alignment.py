import ast
from pathlib import Path
import pytest
import torch
from peft import LoraConfig, get_peft_model
from models import SiT
from alignment import Projector, alignment_loss


def test_one_batch_loss_updates_real_sit_adapters_and_projector():
    torch.manual_seed(3)
    base = SiT(input_size=8, patch_size=2, in_channels=4, hidden_size=32, depth=2, num_heads=4, num_classes=3)
    # Simulate a nonzero pretrained base: SiT's fresh adaLN gates/output are zero.
    with torch.no_grad():
        for block in base.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=.02)
        base.final_layer.linear.weight.normal_(std=.02)
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['qkv', 'fc1', 'fc2'], bias='none'))
    projector = Projector(base.hidden_size, 24)
    params = [p for p in model.parameters() if p.requires_grad] + list(projector.parameters())
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=.01)
    output, tokens = model(torch.randn(2, 4, 8, 8), torch.rand(2), torch.tensor([0, 1]), return_repa=True, repa_depth=1)
    assert output.shape == (2, 4, 8, 8)
    assert tokens.shape == (2, 16, 32)
    loss = (output - torch.randn_like(output)).square().mean() + .5 * alignment_loss(projector(tokens), torch.randn(2, 9, 24))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(p.grad is not None for p in projector.parameters())
    opt.step()
    adapter_count = sum(1 for p in model.parameters() if p.requires_grad)
    assert any(not torch.equal(old, new) for old, new in zip(before[:adapter_count], params[:adapter_count]))
    assert any(not torch.equal(old, new) for old, new in zip(before[adapter_count:], params[adapter_count:]))
    assert isinstance(model(torch.randn(1, 4, 8, 8), torch.rand(1), torch.tensor([0])), torch.Tensor)
    with pytest.raises(ValueError, match='repa_depth'):
        model(torch.randn(1, 4, 8, 8), torch.rand(1), torch.tensor([0]), return_repa=True, repa_depth=9)


def test_alignment_rejects_incompatible_features():
    with pytest.raises(ValueError, match='widths'):
        alignment_loss(torch.randn(2, 16, 24), torch.randn(2, 16, 32))


def test_training_script_parses():
    ast.parse((Path(__file__).parents[1] / 'train.py').read_text())
