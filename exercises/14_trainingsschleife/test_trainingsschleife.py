import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="PyTorch fehlt: pip install -r requirements.txt")

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from data_14 import person_split  # noqa: E402
from trainingsschleife import evaluate, make_model, run_seeds, train_epoch  # noqa: E402

BCE = nn.BCEWithLogitsLoss()


class Spy(nn.Module):
    """Lineares Modell w * x, das sich merkt, in welchem Zustand es aufgerufen wurde."""

    def __init__(self, w=0.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(w)))
        self.modes, self.grads = [], []

    def forward(self, x):
        self.modes.append(self.training)
        self.grads.append(torch.is_grad_enabled())
        return self.w * x


def _loader(x, y, batch_size):
    return DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)), batch_size=batch_size)


# ---------- Aufgabe 1 ----------
def test_model_output_shape():
    model = make_model()
    assert model(torch.zeros(5, 1, 24, 24)).shape == (5,)
    assert model(torch.zeros(1, 1, 24, 24)).shape == (1,)      # auch bei Batch-Größe 1
    assert model(torch.zeros(2, 1, 40, 32)).shape == (2,)      # globales Pooling: Bildgröße egal


def test_model_parameter_count():
    # (1·9 + 1)·8 + (8·9 + 1)·8 + (8 + 1)
    assert sum(p.numel() for p in make_model(8).parameters()) == 80 + 584 + 9


def test_model_returns_logits():
    torch.manual_seed(0)
    x = torch.randn(4, 1, 24, 24)
    outs = torch.cat([make_model()(50 * x) for _ in range(20)])
    assert outs.min() < 0 and outs.max() > 1                   # Wahrscheinlichkeiten lägen in [0, 1]


def test_model_uses_global_max():
    # Läsion in der Bildmitte verschieben ändert die Ausgabe nicht; ein zweites Exemplar auch nicht
    torch.manual_seed(1)
    model = make_model()
    a, b, both = torch.zeros(3, 1, 1, 24, 24)
    a[..., 6, 6] = 3.0
    b[..., 15, 12] = 3.0
    both[..., 6, 6] = both[..., 15, 12] = 3.0
    assert torch.allclose(model(a), model(b), atol=1e-5)
    assert torch.allclose(model(a), model(both), atol=1e-5)


# ---------- Aufgabe 2 ----------
def test_train_epoch_steps_by_hand():
    # MSE, x = 1, y = 1, lr = 0,25: Gradient 2(w − 1). w: 0 -> 0,5 -> 0,75
    # Ohne zero_grad() käme nach dem zweiten Schritt 1,25 heraus.
    model = Spy()
    train_epoch(model, _loader([1.0, 1.0], [1.0, 1.0], 1), nn.MSELoss(), torch.optim.SGD(model.parameters(), lr=0.25))
    assert model.w.item() == pytest.approx(0.75)


def test_train_epoch_ignores_old_gradients():
    model = Spy()
    model.w.grad = torch.tensor(100.0)                         # Rest aus einem früheren backward()
    train_epoch(model, _loader([1.0], [1.0], 1), nn.MSELoss(), torch.optim.SGD(model.parameters(), lr=0.25))
    assert model.w.item() == pytest.approx(0.5)


def test_train_epoch_loss_is_mean_per_image():
    # Batches der Größe 3 und 1 mit Loss 1 und 9 -> 12 / 4 = 3, nicht (1 + 9) / 2 = 5
    model = Spy()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    loss = train_epoch(model, _loader([1.0] * 4, [1.0, 1.0, 1.0, 3.0], 3), nn.MSELoss(), opt)
    assert isinstance(loss, float)
    assert loss == pytest.approx(3.0)


def test_modes_train_and_eval():
    model = Spy(1.0)
    loader = _loader([-1.0, 1.0, 2.0], [0.0, 1.0, 1.0], 2)
    model.eval()
    train_epoch(model, loader, BCE, torch.optim.SGD(model.parameters(), lr=0.0))
    assert all(model.modes) and all(model.grads)
    model.modes.clear()
    model.grads.clear()
    evaluate(model, loader, BCE)
    assert model.modes and not any(model.modes)                # eval(): Dropout/BatchNorm im Auswertungsmodus
    assert not any(model.grads)                                # no_grad(): kein Graph


def test_evaluate_loss_and_auc_over_all_images():
    # Jeder Batch enthält nur EINE Klasse: eine AUC je Batch gäbe es gar nicht
    model = Spy(1.0)
    x, y = [-2.0, 0.5, 0.0, 3.0, 1.0], [0.0, 0.0, 1.0, 1.0, 1.0]
    loss, auc = evaluate(model, _loader(x, y, 2), BCE)
    assert auc == pytest.approx(5 / 6)                         # 5 von 6 Paaren richtig geordnet
    assert loss == pytest.approx(BCE(torch.tensor(x), torch.tensor(y)).item(), abs=1e-6)
    assert isinstance(loss, float) and isinstance(auc, float)
    assert model.w.item() == 1.0


# ---------- Aufgabe 3 ----------
def test_run_seeds_table_and_reproducible():
    train_ds, val_ds = person_split()
    a = run_seeds(train_ds, val_ds, [3, 1], epochs=1)
    assert list(a.columns) == ["seed", "train_loss", "val_loss", "val_auc"]
    assert list(a["seed"]) == [3, 1]
    assert a.loc[0, "val_loss"] != a.loc[1, "val_loss"]
    torch.manual_seed(999)
    torch.rand(7)                                              # der globale Zufallszustand davor darf nichts ändern
    b = run_seeds(train_ds, val_ds, [1], epochs=1)
    assert b.loc[0, "val_loss"] == pytest.approx(a.loc[1, "val_loss"], abs=1e-6)


def test_run_seeds_learns():
    df = run_seeds(*person_split(), seeds=[0, 1, 2])
    assert df["val_auc"].median() > 0.85
    assert df["train_loss"].median() < 0.5                     # Raten wäre ln 2 = 0,69
