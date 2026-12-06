"""Structural zeros of an untrained equivariant field along the torus (E1, E2, dev)."""
import torch, numpy as np
from crystalatlas.catalogue import FIXTURE_EXPECTED_ROWS, MINIMAL_CATALOGUE, CertifiedCatalogue
from crystalatlas.full_catalogue import build_space_group_setting
from crystalatlas.composition import Composition
from crystalatlas.config import CrystalAtlasConfig, DomainConfig, ModelConfig
from crystalatlas.geometry import ContinuousCover, OrbitType
from crystalatlas.learned import CrystalAtlasModel
from crystalatlas.flow_oracle_learned import LearnedToyField

settings = {key: MINIMAL_CATALOGUE.get(key) for key in ("P1", "P-1")}
rows = dict(FIXTURE_EXPECTED_ROWS)
for n in (198, 205):
    s = build_space_group_setting(n); settings[s.key] = s; rows[s.key] = frozenset(s.wyckoff_positions)
cat = CertifiedCatalogue(settings, rows, certification_scope="structural zeros")
torch.manual_seed(0)
config = CrystalAtlasConfig(domain=DomainConfig(element_vocabulary=(6, 8), dng_element_vocabulary=(6, 8), max_distinct_elements=2, max_raw_atoms=8, max_formula_units=8),
    model=ModelConfig(composition_width=16, composition_layers=1, selector_width=16, selector_layers=1, geometry_scalar_width=32, geometry_vector_width=8, geometry_layers=2, attention_heads=2, radial_features=6))
model = CrystalAtlasModel(config, catalogue=cat).double().eval()
covers = {
    "dev P2_13 4a": ContinuousCover(nu=4, space_group="P2_13", composition=Composition(((6, 1),)), orbits=(OrbitType("4a", 6),)),
    "E1 Pa-3 8c": ContinuousCover(nu=8, space_group="Pa-3", composition=Composition(((6, 1),)), orbits=(OrbitType("8c", 6),)),
}
grid = torch.arange(0, 1, 1 / 96, dtype=torch.float64)
for name, cover in covers.items():
    field = LearnedToyField(model, cover)
    worst = torch.zeros_like(grid)
    for z in (-0.5, 0.4, 1.1):
        for t in (0.3, 0.8):
            with torch.no_grad():
                v = field(torch.tensor(t, dtype=torch.float64), torch.full((96, 1), z, dtype=torch.float64), grid[:, None]).eta[:, 0]
            worst = torch.maximum(worst, v.abs())
    scale = worst.max()
    zeros = [round(float(x), 4) for x, w in zip(grid, worst) if w < 1e-12 * scale]
    print(name, "structural zeros (|v| < 1e-12 scale at every z, t):", zeros)
# E2: two parameters; scan the diagonal family and a generic line
cover = ContinuousCover(nu=4, space_group="P2_13", composition=Composition(((6, 1), (8, 1))), orbits=(OrbitType("4a", 6), OrbitType("4a", 8)))
field = LearnedToyField(model, cover)
generic = torch.stack([grid, torch.remainder(0.37 + 0.5 * grid, 1.0)], dim=1)
worst = torch.zeros(96, dtype=torch.float64)
for z in (-0.5, 0.4, 1.1):
    with torch.no_grad():
        v = field(torch.tensor(0.5, dtype=torch.float64), torch.full((96, 1), z, dtype=torch.float64), generic).eta
    worst = torch.maximum(worst, v.abs().max(dim=1).values)
print("E2 generic line: min |v| / max |v| =", float(worst.min() / worst.max()))
for point in ([0.0, 0.0], [0.0, 0.25], [0.25, 0.5], [0.125, 0.375]):
    with torch.no_grad():
        v = field(torch.tensor(0.5, dtype=torch.float64), torch.tensor([[0.4]], dtype=torch.float64), torch.tensor([point], dtype=torch.float64)).eta
    print("E2 at", point, "|v| =", v.abs().tolist())
