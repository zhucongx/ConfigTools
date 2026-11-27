"""Fit the coefficients of the energy and barrier model to a table.

A table (see :func:`configtools.ansys.build_table`) holds, for every jump of
the NEB calculations, the features of the two states and of the surroundings
of the jump, the DFT energies and the energies along the path.  From it
:func:`fit_coefficients` determines what LatticeMonteCarlo reads as its
coefficient file:

* ``Base``: the coefficients of the cluster expansion of the energy, by ridge
  regression on the energies of the states;
* one entry per migrating element: for the length ``D`` of the path and the
  sum ``Ks`` of the curvatures at its two ends, a standardization of the
  one-hot features, their leading principal components, and a ridge
  regression of ``log D`` and ``log Ks`` on these.

``D`` and ``Ks`` of a jump come from a quartic polynomial through the energies
of its path (:func:`quartic_path`); together with the energy difference they
give the barrier (:func:`barrier`).

    import pandas as pd
    from configtools import fit

    table = pd.read_pickle("data/processed/AlMgZn_compiled.pkl", compression="gzip")
    result = fit.fit_coefficients(table)
    print(result.summary())
    fit.write_coefficients(result.coefficients, "quartic_coefficients.json")
"""
import dataclasses
import json
import typing

import numpy as np
import pandas as pd

__all__ = ["quartic_path", "barrier", "fit_coefficients", "cross_validate", "predict", "errors_by",
           "read_coefficients", "write_coefficients", "FitResult"]


def quartic_path(distance_list, energy_list) -> typing.Dict[str, float]:
    """Fit ``a x^4 + b x^3 + c x^2`` to the energies along a path.

    ``x`` is the distance from the highest image, where the polynomial has its
    maximum, zero.  The two end points are weighted heavily and the slope there
    is asked to vanish.  Returned are the coefficients and what follows from
    them: the barrier ``Ea``, the energy difference ``dE``, the distance ``D``
    between the two minima and the curvatures ``Kf`` and ``Kb`` at them.
    """
    distance = np.asarray(distance_list, dtype=float).reshape(-1, 1)
    energy = np.asarray(energy_list, dtype=float).reshape(-1, 1)
    top = np.argmax(energy)
    energy = energy - energy[top]
    distance = distance - distance[top]
    ends = np.array([distance[0], distance[-1]]).reshape(-1, 1)
    matrix = np.vstack((np.hstack((distance ** 4, distance ** 3, distance ** 2)),
                        np.hstack((4 * ends ** 3, 3 * ends ** 2, 2 * ends))))
    target = np.array(energy.reshape(-1).tolist() + [0., 0.])
    weight = np.diag([1e5] + [1] * (len(distance) - 2) + [1e5, 1, 1])
    a, b, c = np.linalg.inv(matrix.T.dot(weight).dot(matrix)).dot(matrix.T).dot(weight).dot(target)

    def f(x):
        return a * x ** 4 + b * x ** 3 + c * x ** 2

    def curvature(x):
        return 2 * c + 6 * b * x + 12 * a * x ** 2

    with np.errstate(invalid="ignore"):
        root = np.sqrt(9 * b ** 2 - 32 * a * c)
    x1, x2 = (-3 * b - root) / (8 * a), (-3 * b + root) / (8 * a)
    return {"a": a, "b": b, "c": c, "Ea": -f(x1), "dE": f(x2) - f(x1), "D": root / 4 / a,
            "Kf": curvature(x1), "Kb": curvature(x2)}


def barrier(energy_difference, path_length, curvature_sum):
    """Barrier of a jump from its energy difference, ``D`` and ``Ks``.

    The quartic polynomial with minima a distance ``D`` apart, curvatures that
    add up to ``Ks`` and the given energy difference between the minima is
    unique; the barrier is the height of its maximum above the first minimum.
    """
    b = 4 * energy_difference / path_length ** 3
    a = curvature_sum / (4 * path_length ** 2)
    c = (9 * b ** 2 - 16 * a ** 2 * path_length ** 2) / (32 * a)
    x1 = (-3 * b - np.sqrt(9 * b ** 2 - 32 * a * c)) / (8 * a)
    return -(a * x1 ** 4 + b * x1 ** 3 + c * x1 ** 2)


def _standardize(values):
    """Mean and standard deviation of the columns, as StandardScaler of scikit-learn has them."""
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale < 10 * np.finfo(float).eps, 1.0, scale)
    return mean, scale


def _split(number_of_rows, test_size, random_state):
    """Row numbers of the training and the test part, as train_test_split of scikit-learn draws them."""
    number_test = int(np.ceil(test_size * number_of_rows))
    order = np.random.RandomState(random_state).permutation(number_of_rows)
    return order[number_test:], order[:number_test]


def _ridge(x, y, strength):
    return np.dot(np.linalg.inv(np.dot(x.T, x) + strength * np.identity(x.shape[1])), x.T).dot(y)


def _stack(frame, column):
    return np.stack([np.asarray(v, dtype=float) for v in frame[column]])


def _combine(tables, repeats, energy_shift):
    """One table of all rows, with the shift applied and the number of its table in "source"."""
    if isinstance(tables, pd.DataFrame):
        tables = [tables]
    repeats = [1] * len(tables) if repeats is None else list(repeats)
    parts = []
    for number, (table, repeat) in enumerate(zip(tables, repeats)):
        table = table.copy()
        if energy_shift is not None:
            shift = np.asarray(energy_shift(table), dtype=float)
            table["energy_start"] = table["energy_start"] - shift
            table["energy_end"] = table["energy_end"] - shift
        table["source"] = number
        parts.extend([table] * repeat)
    return pd.concat(parts, ignore_index=True)


def errors_by(table: pd.DataFrame, by=None) -> pd.DataFrame:
    """Root mean square error and R squared of the predictions in a table, for groups of rows.

    ``table`` has the columns ``predicted_de`` and ``predicted_Ea`` (and
    ``predicted_D``, ``predicted_Ks`` when present).  ``by`` is a column name,
    a list of them, or one label per row; without it all rows form one group.
    """
    pairs = [("dE", "energy_difference", "predicted_de"), ("Ea", "migration_barriers", "predicted_Ea"),
             ("D", "min_erg_distance", "predicted_D"), ("Ks", "quartic_Ks", "predicted_Ks")]
    pairs = [p for p in pairs if p[1] in table.columns and p[2] in table.columns]
    groups = table.groupby(by, sort=True) if by is not None else [("all", table)]
    rows = []
    for label, part in groups:
        row = {"group": label if not isinstance(label, tuple) or len(label) > 1 else label[0], "rows": len(part)}
        for name, truth, prediction in pairs:
            y = part[truth].to_numpy(dtype=float)
            p = part[prediction].to_numpy(dtype=float)
            ok = np.isfinite(p)
            row[f"rmse {name}"] = float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))) if ok.any() else np.nan
            spread = np.sum((y[ok] - y[ok].mean()) ** 2)
            row[f"R2 {name}"] = float(1 - np.sum((p[ok] - y[ok]) ** 2) / spread) if spread > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def _structures(df):
    """A label per row; rows share it when their states are linked by jumps.

    Two rows belong together when they have a state in common, which is seen
    from the table a row comes from and the energy of the state.  Rows of one
    label must not be split between training and test, or the test is not
    independent.
    """
    parent = {}

    def find(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    starts = [(s, round(float(e), 6)) for s, e in zip(df["source"], df["energy_start"])]
    ends = [(s, round(float(e), 6)) for s, e in zip(df["source"], df["energy_end"])]
    for a, b in zip(starts, ends):
        parent[find(a)] = find(b)
    return np.array([hash(find(a)) for a in starts])


def cross_validate(tables, folds: int = 5, random_state: int = 0, **options) -> pd.DataFrame:
    """Predict every row with coefficients that were fitted without its structure.

    The structures (cells and all states reached from them by the calculated
    jumps) are dealt into ``folds`` parts.  For every part the coefficients are
    fitted to the others with :func:`fit_coefficients` and ``options``, and
    the rows of the part are predicted.  Returned is the table of all rows,
    each once, with the columns ``predicted_de``, ``predicted_D``,
    ``predicted_Ks``, ``predicted_Ea`` and ``fold``; :func:`errors_by` turns
    it into errors, for instance by ``"source"`` or ``"migration_atom"``.

    Rows that a filter of ``options`` drops are still predicted, so fits with
    different filters are compared on the same rows.
    """
    shift = options.get("energy_shift")
    single = [tables] if isinstance(tables, pd.DataFrame) else list(tables)
    everything = _combine(single, None, shift)
    labels = _structures(everything)
    unique = np.unique(labels)
    np.random.RandomState(random_state).shuffle(unique)
    fold_of = {label: number % folds for number, label in enumerate(unique)}
    fold = np.array([fold_of[label] for label in labels])
    quartic = pd.DataFrame([quartic_path(d, e) for d, e in zip(everything["distance_list"], everything["energy_list"])],
                           index=everything.index)
    everything = everything.assign(quartic_D=quartic["D"], quartic_Ks=quartic["Kf"] + quartic["Kb"], fold=fold)
    fit_options = {key: value for key, value in options.items() if key != "energy_shift"}
    predictions = {name: np.full(len(everything), np.nan) for name in ("de", "D", "Ks", "Ea")}
    offsets = np.cumsum([0] + [len(t) for t in single])
    for number in range(folds):
        held_out = fold == number
        training = [everything[~held_out & (everything["source"] == i)].drop(columns=["source"])
                    for i in range(len(single))]
        keep = [i for i, part in enumerate(training) if len(part)]
        repeats = fit_options.get("repeats")
        result = fit_coefficients([training[i] for i in keep],
                                  **{**fit_options, "repeats": None if repeats is None else [repeats[i] for i in keep]})
        part = predict(result.coefficients, everything[held_out])
        for name in predictions:
            predictions[name][held_out] = part[name]
    del offsets
    return everything.assign(**{f"predicted_{name}": values for name, values in predictions.items()})


@dataclasses.dataclass
class FitResult:
    """What :func:`fit_coefficients` returns."""
    #: the content of the coefficient file
    coefficients: dict
    #: the rows that were used, with the quantities of the quartic polynomials and the predictions
    table: pd.DataFrame
    #: row labels of ``table`` in the training and in the test part
    train: np.ndarray
    test: np.ndarray

    def errors(self) -> pd.DataFrame:
        """Root mean square error and R squared of the training and the test part."""
        pairs = {"energy difference (eV)": ("energy_difference", "predicted_de"),
                 "D (A)": ("min_erg_distance", "predicted_D"),
                 "Ks (eV/A^2)": ("quartic_Ks", "predicted_Ks"),
                 "barrier (eV)": ("migration_barriers", "predicted_Ea")}
        rows = []
        for name, (truth, prediction) in pairs.items():
            row = {"quantity": name}
            for part, labels in (("train", self.train), ("test", self.test)):
                y = self.table.loc[labels, truth].to_numpy(dtype=float)
                p = self.table.loc[labels, prediction].to_numpy(dtype=float)
                row[f"rmse {part}"] = float(np.sqrt(np.mean((p - y) ** 2)))
                row[f"R2 {part}"] = float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
            rows.append(row)
        return pd.DataFrame(rows).set_index("quantity")

    def summary(self) -> str:
        return (f"{len(self.table)} rows, {len(self.train)} for training and {len(self.test)} for testing\n"
                + self.errors().to_string(float_format=lambda v: f"{v:.4f}"))


def fit_coefficients(tables: typing.Union[pd.DataFrame, typing.Sequence[pd.DataFrame]],
                     repeats: typing.Optional[typing.Sequence[int]] = None,
                     energy_shift: typing.Optional[typing.Callable[[pd.DataFrame], typing.Any]] = None,
                     path_length_range: typing.Optional[typing.Tuple[float, float]] = None,
                     energy_tolerances: typing.Sequence[float] = (),
                     components: int = 150,
                     ridge_energy: float = 1e-7,
                     ridge_barrier: float = 1.0,
                     test_size: float = 0.2,
                     random_state: int = 0) -> FitResult:
    """Fit the coefficients of the energy and barrier model.

    Parameters
    ----------
    tables
        One table or several with the same elements.
    repeats
        How many times each table enters; a table that is repeated more often
        weighs more.  One number per table.
    energy_shift
        A function that gets a table and returns one number per row, in eV.
        It is subtracted from the energies of both states of the row before
        anything else is done, which leaves barriers and energy differences
        as they are.  Use it to bring calculations with different settings
        (pseudopotentials, smearing, cell size) to one zero of energy.
    path_length_range
        Keep only jumps whose path length, as stored and as given by the
        quartic polynomial, lies inside this range (in Angstrom).
    energy_tolerances
        Before the fit, rows whose energy a trial fit misses by more than the
        tolerance are dropped, once for every tolerance in turn (in eV).
    components
        Number of principal components of the one-hot features.
    ridge_energy, ridge_barrier
        Strength of the ridge regression of the energy, and of ``log D`` and
        ``log Ks``.
    test_size, random_state
        Share of the rows that is kept out of the fit, and the seed of the
        random choice.
    """
    df = _combine(tables, repeats, energy_shift)

    if path_length_range is not None:
        low, high = path_length_range
        df = df[(df["min_erg_distance"] < high) & (df["min_erg_distance"] > low)]
    for tolerance in energy_tolerances:
        x, y = _stack(df, "cluster_expansion_start"), df["energy_start"].to_numpy(dtype=float).reshape(-1, 1)
        mean_x, scale_x = _standardize(x)
        mean_y, scale_y = _standardize(y)
        theta = _ridge((x - mean_x) / scale_x, (y - mean_y) / scale_y, ridge_energy)
        predicted = ((x - mean_x) / scale_x).dot(theta) * scale_y + mean_y
        df = df[np.abs(predicted - y).reshape(-1) < tolerance]

    quartic = pd.DataFrame([quartic_path(d, e) for d, e in zip(df["distance_list"], df["energy_list"])],
                           index=df.index)
    df = df.assign(quartic_Ea=quartic["Ea"], quartic_dE=quartic["dE"], quartic_D=quartic["D"],
                   quartic_Kf=quartic["Kf"], quartic_Kb=quartic["Kb"], quartic_Ks=quartic["Kf"] + quartic["Kb"])
    if path_length_range is not None:
        low, high = path_length_range
        df = df[(df["quartic_D"] > low) & (df["quartic_D"] < high)]

    train_rows, test_rows = _split(len(df), test_size, random_state)
    df_train = df.iloc[train_rows]

    theta_base = _ridge(_stack(df_train, "cluster_expansion_start"),
                        df_train["energy_start"].to_numpy(dtype=float).reshape(-1, 1), ridge_energy)
    coefficients = {}
    for element in sorted(set(df["migration_atom"])):
        part = df_train[df_train["migration_atom"] == element]
        entry = {}
        targets = {"D": np.log(part["quartic_D"].to_numpy(dtype=float)).reshape(-1, 1),
                   "Ks": np.log(part["quartic_Kf"].to_numpy(dtype=float).reshape(-1, 1)
                                + part["quartic_Kb"].to_numpy(dtype=float).reshape(-1, 1))}
        features = {"mmm": _stack(part, "one_hot_encode_forward_mmm"),
                    "mm2": _stack(part, "one_hot_encode_forward_mm2") + _stack(part, "one_hot_encode_backward_mm2")}
        for kind, quantity in (("mmm", "D"), ("mm2", "Ks")):
            mean_x, scale_x = _standardize(features[kind])
            x = (features[kind] - mean_x) / scale_x
            directions = np.linalg.svd(np.cov(x, rowvar=False))[0][:, :components]
            mean_y, scale_y = _standardize(targets[quantity])
            theta = _ridge(x.dot(directions), (targets[quantity] - mean_y) / scale_y, ridge_barrier)
            entry.update({f"mu_x_{kind}": mean_x.tolist(), f"sigma_x_{kind}": scale_x.tolist(),
                          f"U_{kind}": directions.T.tolist(), f"theta_{quantity}": theta.reshape(-1).tolist(),
                          f"mu_{quantity}": mean_y.item(), f"sigma_{quantity}": scale_y.item()})
        keys = ("mu_x_mmm", "mu_x_mm2", "sigma_x_mmm", "sigma_x_mm2", "U_mmm", "U_mm2", "theta_D", "theta_Ks",
                "mu_D", "mu_Ks", "sigma_D", "sigma_Ks")
        coefficients[element] = {key: entry[key] for key in keys}
    coefficients["Base"] = {"theta": theta_base.reshape(-1).tolist()}

    predictions = predict(coefficients, df)
    df = df.assign(**{f"predicted_{name}": values for name, values in predictions.items()})
    return FitResult(coefficients, df, df.index[train_rows].to_numpy(), df.index[test_rows].to_numpy())


def predict(coefficients: dict, table: pd.DataFrame) -> typing.Dict[str, np.ndarray]:
    """Energy difference ``de``, ``D``, ``Ks`` and barrier ``Ea`` of the rows of a table."""
    theta = np.asarray(coefficients["Base"]["theta"])
    d_e = (_stack(table, "cluster_expansion_end") - _stack(table, "cluster_expansion_start")).dot(theta)
    length = np.full(len(table), np.nan)
    curvature = np.full(len(table), np.nan)
    atoms = table["migration_atom"].to_numpy()
    for element in set(atoms):
        if element not in coefficients:
            raise KeyError(f"no coefficients for jumps of {element}")
        c = coefficients[element]
        rows = atoms == element
        part = table[rows]

        def log_value(features, kind, quantity):
            x = (features - np.asarray(c[f"mu_x_{kind}"])) / np.asarray(c[f"sigma_x_{kind}"])
            return x.dot(np.asarray(c[f"U_{kind}"]).T).dot(np.asarray(c[f"theta_{quantity}"])) \
                * c[f"sigma_{quantity}"] + c[f"mu_{quantity}"]

        length[rows] = np.exp((log_value(_stack(part, "one_hot_encode_forward_mmm"), "mmm", "D")
                               + log_value(_stack(part, "one_hot_encode_backward_mmm"), "mmm", "D")) / 2)
        curvature[rows] = np.exp(log_value(_stack(part, "one_hot_encode_forward_mm2")
                                           + _stack(part, "one_hot_encode_backward_mm2"), "mm2", "Ks"))
    with np.errstate(invalid="ignore"):
        e_a = barrier(d_e, length, curvature)
    return {"de": d_e, "D": length, "Ks": curvature, "Ea": e_a}


def read_coefficients(filename) -> dict:
    """Read a coefficient file."""
    with open(filename) as infile:
        return json.load(infile)


def write_coefficients(coefficients: dict, filename) -> None:
    """Write the coefficients as the JSON file that LatticeMonteCarlo reads."""
    with open(filename, "w") as outfile:
        json.dump(coefficients, outfile, indent=2)
