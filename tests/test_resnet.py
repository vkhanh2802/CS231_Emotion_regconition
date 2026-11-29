import torch
import torchvision.models as tv

from emotion.models.resnet import ResNet18, load_imagenet_weights


def test_state_dict_keys_and_shapes_match_torchvision():
    ours = ResNet18(num_classes=7).state_dict()
    ref = tv.resnet18(num_classes=7).state_dict()
    assert ours.keys() == ref.keys()
    assert all(ours[k].shape == ref[k].shape for k in ref)


def test_param_count_matches_torchvision():
    def count(model):
        return sum(p.numel() for p in model.parameters())

    assert count(ResNet18(7)) == count(tv.resnet18(num_classes=7)) == 11_180_103


def test_forward_equals_torchvision_with_copied_weights():
    torch.manual_seed(0)
    ref = tv.resnet18(num_classes=7).eval()
    ours = ResNet18(7).eval()
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_output_shape():
    assert ResNet18(7).eval()(torch.zeros(2, 3, 112, 112)).shape == (2, 7)


def test_load_imagenet_weights_copies_backbone_and_keeps_fc(monkeypatch):
    torch.manual_seed(0)
    donor = tv.resnet18()  # 1000 classes, random weights stand in for the download
    requested = []
    monkeypatch.setattr(tv, "resnet18", lambda weights: requested.append(weights) or donor)
    model = ResNet18(7)
    fc_before = model.fc.weight.clone()

    assert load_imagenet_weights(model) is model
    assert requested == ["IMAGENET1K_V1"]
    state = model.state_dict()
    assert all(torch.equal(state[k], v) for k, v in donor.state_dict().items() if not k.startswith("fc."))
    assert torch.equal(model.fc.weight, fc_before)
