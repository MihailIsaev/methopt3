import csv
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from sklearn.datasets import load_svmlight_file
from sklearn.preprocessing import StandardScaler

import optimization
import oracles


def resolve_dataset_path(data_dir, config, label):
    data_dir = Path(data_dir)
    explicit_path = config.get('path')
    if explicit_path is None:
        raise ValueError('Для датасета {} должен быть явно указан путь.'.format(label))
    path = Path(explicit_path)
    if not path.is_absolute():
        path = data_dir / path
    if path.exists():
        return path
    raise FileNotFoundError('{} не найден по пути {}'.format(label, path))
def load_regression_dataset(data_dir, name, config):
    path = resolve_dataset_path(data_dir, config, name)
    x, y = load_svmlight_file(path, n_features=config.get('n_features'))
    return x.tocsr().astype(np.float64), np.asarray(y, dtype=np.float64).ravel()


def load_classification_dataset(data_dir, name, config):
    path = resolve_dataset_path(data_dir, config, name)
    x, y = load_svmlight_file(path, n_features=config.get('n_features'))
    x = x.tocsr().astype(np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    return x, np.where(y > 0, 1.0, -1.0)


def standardize_features(x):
    if sp.issparse(x):
        scaler = StandardScaler(with_mean=False)
        return scaler.fit_transform(x).tocsr(), scaler
    scaler = StandardScaler()
    return scaler.fit_transform(np.asarray(x, dtype=np.float64)), scaler


def make_matrix_ops(a_matrix):
    if sp.issparse(a_matrix):
        a_matrix = a_matrix.tocsr().astype(np.float64)
    else:
        a_matrix = np.asarray(a_matrix, dtype=np.float64)

    def matvec_ax(x):
        return a_matrix.dot(x)

    def matvec_atx(x):
        return a_matrix.T.dot(x)

    def matmat_atsa(weights):
        weights = np.asarray(weights, dtype=np.float64)
        if sp.issparse(a_matrix):
            return a_matrix.T @ sp.diags(weights) @ a_matrix
        weighted = weights[:, None] * a_matrix
        return a_matrix.T @ weighted

    return matvec_ax, matvec_atx, matmat_atsa


def build_oracle(task, x, y, regcoef):
    matvec_ax, matvec_atx, matmat_atsa = make_matrix_ops(x)
    if task == 'regression':
        return oracles.LogCoshL2Oracle(matvec_ax, matvec_atx, matmat_atsa, y, regcoef)
    if task == 'classification':
        return oracles.ExponentialL2Oracle(matvec_ax, matvec_atx, matmat_atsa, y, regcoef)
    raise ValueError('Неизвестный тип задачи {}'.format(task))


def relative_grad_norm_sq(history):
    grad_norms = np.asarray(history['grad_norm'], dtype=np.float64)
    if grad_norms.size == 0:
        return grad_norms
    baseline = max(grad_norms[0] ** 2, 1e-16)
    return (grad_norms ** 2) / baseline


def quadratic_relative_residual(history, f_star):
    func_values = np.asarray(history['func'], dtype=np.float64)
    baseline = max(abs(func_values[0] - f_star), 1e-16)
    return np.abs(func_values - f_star) / baseline


def plot_histories(ax, histories, labels, x_getter, y_getter, ylabel, title, logy=False):
    for history, label in zip(histories, labels):
        ax.plot(x_getter(history), y_getter(history), label=label)
    if logy:
        ax.set_yscale('log')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)


def pick_constant_step(oracle, x_0, candidate_steps, max_probe_iter=10, tolerance=1e-5):
    best_step = None
    best_value = np.inf

    for step in candidate_steps:
        _, message, history = optimization.gradient_descent(
            oracle,
            x_0,
            tolerance=tolerance,
            max_iter=max_probe_iter,
            line_search_options={'method': 'Constant', 'c': step},
            trace=True,
        )
        if history is None or len(history['func']) == 0:
            continue
        values = np.asarray(history['func'], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            continue
        stable = np.all(np.diff(values) <= 1e-10)
        final_value = values[-1]
        if stable and final_value < best_value:
            best_value = final_value
            best_step = step
        elif best_step is None and final_value < best_value:
            best_value = final_value
            best_step = step

    if best_step is None:
        raise RuntimeError('Не удалось выбрать устойчивый постоянный шаг.')
    return best_step


def generate_diagonal_quadratic(n, kappa, seed):
    rng = np.random.default_rng(seed)
    if n < 2:
        diag = np.array([1.0], dtype=np.float64)
    else:
        diag = rng.uniform(1.0, kappa, size=n)
        diag[0] = 1.0
        diag[-1] = float(kappa)
        rng.shuffle(diag)
    a_matrix = sp.diags(diag, format='dia')
    b = rng.normal(size=n)
    return a_matrix, b


def himmelblau_minima():
    return np.array(
        [
            [3.0, 2.0],
            [-2.805118, 3.131312],
            [-3.77931, -3.283186],
            [3.584428, -1.848126],
        ],
        dtype=np.float64,
    )


def classify_himmelblau_point(point, message, oracle, tol=1e-3):
    if message != 'success' or point is None or not np.all(np.isfinite(point)):
        return -1

    minima = himmelblau_minima()
    distances = np.linalg.norm(minima - np.asarray(point, dtype=np.float64), axis=1)
    if np.min(distances) <= tol:
        return int(np.argmin(distances))

    gradient_norm = np.linalg.norm(oracle.grad(point))
    if gradient_norm > 1e-2:
        return -1

    eigenvalues = np.linalg.eigvalsh(np.asarray(oracle.hess(point), dtype=np.float64))
    if np.all(eigenvalues > 0.0):
        return 4
    return 4


def build_himmelblau_basin(method, oracle, bounds=(-5.0, 5.0, -5.0, 5.0), grid_size=200, method_kwargs=None):
    method_kwargs = dict(method_kwargs or {})
    xs = np.linspace(bounds[0], bounds[1], grid_size)
    ys = np.linspace(bounds[2], bounds[3], grid_size)
    basin = np.full((grid_size, grid_size), -1, dtype=int)

    for i, x_1 in enumerate(xs):
        for j, x_2 in enumerate(ys):
            point, message, _ = method(oracle, np.array([x_1, x_2], dtype=np.float64), **method_kwargs)
            basin[j, i] = classify_himmelblau_point(point, message, oracle)

    return xs, ys, basin


def plot_basin_map(ax, xs, ys, basin, title):
    cmap = mcolors.ListedColormap(['tab:blue', 'tab:orange', 'tab:green', 'tab:red', '0.6', 'black'])
    display = basin.copy()
    display[display < 0] = 5
    ax.imshow(
        display,
        origin='lower',
        extent=[xs[0], xs[-1], ys[0], ys[-1]],
        cmap=cmap,
        interpolation='nearest',
        aspect='auto',
    )
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')


def load_prepared_ml_dataset(task, name, data_dir, dataset_config):
    if task == 'regression':
        x, y = load_regression_dataset(data_dir, name, dataset_config[name])
    else:
        x, y = load_classification_dataset(data_dir, name, dataset_config[name])
    x, scaler = standardize_features(x)
    return x, y, scaler


def subset_dataset(x, y, max_rows=None, max_features=None):
    if max_rows is not None and x.shape[0] > int(max_rows):
        if sp.issparse(x):
            x = x[: int(max_rows)]
        else:
            x = np.asarray(x)[: int(max_rows)]
        y = np.asarray(y)[: int(max_rows)]

    if max_features is not None and x.shape[1] > int(max_features):
        if sp.issparse(x):
            x = x[:, : int(max_features)].tocsr()
        else:
            x = np.asarray(x)[:, : int(max_features)]

    return x, np.asarray(y, dtype=np.float64).ravel()


def default_ml_x0(x):
    return np.zeros(x.shape[1], dtype=np.float64)


def plot_time_and_grad(histories, labels, title_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_histories(
        axes[0],
        histories,
        labels,
        x_getter=lambda history: history['time'],
        y_getter=lambda history: history['func'],
        ylabel='f(x_k)',
        title='{}: значение функции от времени'.format(title_prefix),
        logy=False,
    )
    plot_histories(
        axes[1],
        histories,
        labels,
        x_getter=lambda history: history['time'],
        y_getter=relative_grad_norm_sq,
        ylabel='||g_k||^2 / ||g_0||^2',
        title='{}: относительная норма градиента от времени'.format(title_prefix),
        logy=True,
    )
    axes[0].set_xlabel('время, с')
    axes[1].set_xlabel('время, с')
    plt.tight_layout()
    return fig, axes


def plot_levels(func, xrange=None, yrange=None, levels=None, ax=None):
    ax = ax or plt.gca()
    xrange = xrange or [-6, 6]
    yrange = yrange or [-5, 5]
    levels = levels or [0, 0.25, 1, 4, 9, 16, 25]

    x_grid = np.linspace(xrange[0], xrange[1], 100)
    y_grid = np.linspace(yrange[0], yrange[1], 100)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    values = np.zeros_like(x_mesh)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            values[i, j] = func(np.array([x_mesh[i, j], y_mesh[i, j]], dtype=np.float64))

    contour = ax.contour(x_mesh, y_mesh, values, levels=levels, colors='k', linewidths=1.5)
    ax.clabel(contour, inline=1, fontsize=8)
    ax.grid(True, alpha=0.3)
    return contour


def plot_trajectory(history_points, ax=None, label=None, color=None):
    if not history_points:
        return
    ax = ax or plt.gca()
    x_values, y_values = zip(*history_points)
    ax.plot(
        x_values,
        y_values,
        '-o',
        linewidth=2.0,
        markersize=4.0,
        alpha=0.9,
        label=label,
        color=color,
    )


def ensure_artifact_dir(project_root, notebook_name):
    artifact_dir = Path(project_root) / 'output' / notebook_name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def save_figure(fig, artifact_dir, stem):
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    png_path = artifact_dir / '{}.png'.format(stem)
    fig.savefig(png_path, dpi=180, bbox_inches='tight')
    return png_path, None


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def dataset_density(x):
    if sp.issparse(x):
        total = x.shape[0] * x.shape[1]
        return 0.0 if total == 0 else float(x.nnz) / float(total)
    total = x.size
    return 0.0 if total == 0 else float(np.count_nonzero(x)) / float(total)


def final_relative_grad(history):
    values = relative_grad_norm_sq(history)
    return float(values[-1]) if values.size > 0 else np.nan
