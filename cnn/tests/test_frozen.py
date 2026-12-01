"""The NumPy (frozen) engine must compute exactly what PlayerEncoder + embed.py compute."""
import numpy as np, torch
from nbacnn.fake import make_fake_split
from nbacnn.model import PlayerEncoder
from nbacnn.embed import embed_players
from nbacnn.frozen import FrozenEncoder, FrozenCNN, LAYERS, load_players
from nbacnn.data import load_split

def frozen_copy(model):
    sd = model.state_dict()
    return FrozenEncoder({f"{l}.{t}": sd[f"{l}.{t}"].numpy() for l in LAYERS for t in ("weight", "bias")})

def test_numpy_engine_matches_torch_on_random_models():
    data = make_fake_split(40, seed=3)
    for seed in range(3):
        torch.manual_seed(seed)
        model = PlayerEncoder().eval()
        ref = embed_players(model, data).numpy()                       # halves method, torch
        got = frozen_copy(model).embed(data.grid.numpy(), data.mask.numpy(), data.chart.numpy(), batch=16)
        assert np.abs(got - ref).max() < 1e-5

def test_ensemble_is_mean_of_unit_vectors_renormalized():
    a, b = np.random.default_rng(0).normal(size=(2, 10, 32)).astype(np.float32)
    e = FrozenCNN.ensemble({"s0": a, "s1": b})
    u = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    assert np.allclose(e, u(u(a) + u(b)), atol=1e-6)

def test_numpy_loader_matches_torch_loader():
    pl = load_players("../data/processed")
    va = load_split("val", "../data/processed")
    i = pl["split"].index("val")
    sl = slice(i, i + len(va))
    assert pl["ids"][sl] == va.ids and len(pl["ids"]) == 1207
    assert np.array_equal(pl["grid"][sl], va.grid.numpy()) and np.array_equal(pl["chart"][sl], va.chart.numpy())
