"""XPFN-10M: single-table regression and additive feature attributions."""
import math
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.validation import check_array, check_is_fitted, validate_data
from torch import nn
from torch.nn import functional as F

__all__ = ["XPFN", "XPFNRegressor", "XPFNExplanation"]
_SHA256 = "21534cdc65c570b5dfddf250c87b38133b792c0688c7e0816e9d32059c2aa524"


def _resolve_weights(weights, repo_id, revision, local_files_only):
    if weights is not None and repo_id is not None:
        raise ValueError("Choose either weights or repo_id, not both.")
    if repo_id is None:
        if revision is not None:
            raise ValueError("revision requires repo_id")
        path = Path(weights).expanduser() if weights is not None else Path(__file__).with_name("xpfn-10m.pt")
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo_id=repo_id, filename="xpfn-10m.pt",
                                    revision=revision, local_files_only=local_files_only))
    if not path.is_file():
        raise FileNotFoundError("Supply weights='/path/to/xpfn-10m.pt' or a Hugging Face repo_id.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != _SHA256:
        raise ValueError("Weight checksum differs from the XPFN-10M paper release.")
    return path


class Explanation(NamedTuple):
    prediction: torch.Tensor
    base: torch.Tensor
    contributions: torch.Tensor


class Attention(nn.Module):
    def __init__(self, across_rows):
        super().__init__()
        self.q_proj = nn.Linear(192, 192)
        self.kv_proj = nn.Linear(192, 384)
        self.out_proj = nn.Linear(192, 192)
        self.q_norm = nn.RMSNorm(64, eps=1e-6)
        self.k_norm = nn.RMSNorm(64, eps=1e-6)
        self.ssmax_scale = nn.Parameter(torch.ones(3)) if across_rows else None

    def forward(self, x, memory):
        b, n, _ = x.shape
        length = memory.size(1)
        q = self.q_proj(x).view(b, n, 3, 64).transpose(1, 2)
        k, v = self.kv_proj(memory).view(b, length, 2, 3, 64).unbind(2)
        q = self.q_norm(q)
        k = self.k_norm(k.transpose(1, 2))
        if self.ssmax_scale is not None:
            q = q * (self.ssmax_scale * math.log(length)).view(1, 3, 1, 1)
        out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2))
        return self.out_proj(out.transpose(1, 2).reshape(b, n, 192))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention_between_features = Attention(False)
        self.self_attention_between_datapoints = Attention(True)
        self.linear1 = nn.Linear(192, 1024)
        self.linear2 = nn.Linear(512, 192)
        self.norm1 = nn.LayerNorm(192)
        self.norm2 = nn.LayerNorm(192)
        self.norm3 = nn.LayerNorm(192)

    def forward(self, x, memory=None):
        x = self.norm1(self.self_attention_between_features(x, x) + x).transpose(0, 1)
        # Only context rows supply keys and values, even for batched queries.
        if memory is None:
            memory = x
        x = self.norm2((self.self_attention_between_datapoints(x, memory) + x).transpose(0, 1))
        gate, value = self.linear1(x).chunk(2, dim=-1)
        return self.norm3(self.linear2(F.silu(gate) * value) + x), memory


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_encoder = nn.Sequential(nn.Linear(2, 192), nn.GELU(), nn.Linear(192, 192))
        self.categorical_value_embedding = nn.Embedding(12, 192)
        self.categorical_missing_embedding = nn.Parameter(torch.zeros(192))
        self.categorical_cardinality_proj = nn.Linear(1, 192)
        self.column_distinguisher_proj = nn.Linear(16, 192, bias=False)
        self.register_buffer("eval_column_distinguisher", torch.empty(1, 1, 4096, 16))

    def forward(self, x, context, categories):
        work = torch.float32 if x.device.type == "mps" else torch.float64
        context = context.to(work)
        valid = torch.isfinite(context)
        count = valid.sum(0).clamp_min(1)
        mean = context.masked_fill(~valid, 0).sum(0) / count
        std = ((context - mean).masked_fill(~valid, 0).square().sum(0) / count).sqrt()
        constant = std <= 1e-8 * (1 + mean.abs())
        missing = ~torch.isfinite(x)
        z = (x.to(work) - mean).masked_fill(missing | constant, 0) / std.masked_fill(constant, 1)
        z = (z * torch.rsqrt(1 + (z / 10).square())).float()
        tokens = self.value_encoder(torch.stack((z, missing.float()), -1))
        for col, size in categories.items():
            if not isinstance(col, int) or not 0 <= col < x.size(1):
                raise ValueError("Invalid categorical column index")
            if not isinstance(size, int) or not 2 <= size <= 12:
                raise ValueError("Category counts must be integers in [2, 12]")
            codes = x[:, col].masked_fill(missing[:, col], 0)
            if ((codes != codes.round()) | (codes < 0) | (codes >= size)).any():
                raise ValueError(f"Column {col} requires integer IDs in [0, {size})")
            h = col * 1103515245 + size * 12345
            slots = (codes.long() * (1, 5, 7, 11)[h % 4] + (h // 4) % 12) % 12
            embedding = self.categorical_value_embedding(slots)
            signal = x.new_tensor([size]).log1p() / math.log1p(12)
            tokens[:, col] = torch.where(
                missing[:, col, None], self.categorical_missing_embedding, embedding
            ) + self.categorical_cardinality_proj(signal)
        ids = self.eval_column_distinguisher[0, 0, :x.size(1)]
        columns = self.column_distinguisher_proj(F.normalize(ids, dim=-1, eps=1e-6))
        return tokens + columns, columns


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(192, 768)
        self.linear2 = nn.Linear(768, 1)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x))).squeeze(-1)


class XPFN(nn.Module):
    """Load the paper model once, then fit a context for each regression task."""

    def __init__(self, device="cpu", weights=None, *, repo_id=None, revision=None, local_files_only=False):
        super().__init__()
        path = _resolve_weights(weights, repo_id, revision, local_files_only)
        self.feature_encoder = Features()
        self.target_encoder = nn.Module()
        self.target_encoder.linear_layer = nn.Linear(1, 192)
        self.thinking_row_embedding = nn.Parameter(torch.zeros(32, 192))
        self.encoder = nn.Module()
        self.encoder.transformer_blocks = nn.ModuleList(Block() for _ in range(16))
        self.base_head = Head()
        self.attr_head = Head()
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.to(device).eval()
        self._context = None

    def _tensor(self, data):
        if isinstance(data, np.ndarray) and (not data.flags.writeable or any(s < 0 for s in data.strides)):
            data = data.copy()
        return torch.as_tensor(data, device=self.thinking_row_embedding.device, dtype=torch.float32)

    @torch.inference_mode()
    def fit(self, X, y, *, categories=None):
        """Cache a labeled context. categories maps zero-based columns to cardinalities."""
        x = self._tensor(X).clone()
        y = self._tensor(y)
        if x.ndim != 2 or not 1 <= x.size(1) <= 4096 or len(x) < 2:
            raise ValueError("Expected at least two context rows and 1-4096 columns")
        if y.shape not in ((len(x),), (len(x), 1)) or not y.isfinite().all():
            raise ValueError("Expected one finite target per context row")
        self._context = None
        categories = dict(categories or {})
        y = y.flatten()
        mean, scale = y.mean(), y.std() + 1e-8
        tokens, columns = self.feature_encoder(x, x, categories)
        tokens += self.target_encoder.linear_layer(((y - mean) / scale)[:, None])[:, None]
        hidden = torch.cat((self.thinking_row_embedding[:, None] + columns, tokens))
        cache = []
        for block in self.encoder.transformer_blocks:
            hidden, memory = block(hidden)
            cache.append(memory)
        base = self.base_head(hidden[32:].mean(1).mean(0, keepdim=True))
        self._context = x, categories, cache, mean, scale, base
        return self

    @torch.inference_mode()
    def forward(self, X, batch_size=128):
        """Explain query rows in original target units."""
        if self._context is None:
            raise RuntimeError("Call fit before inference")
        context, categories, cache, mean, scale, base = self._context
        x = self._tensor(X)
        if x.ndim != 2 or not len(x) or x.size(1) != context.size(1) or batch_size < 1:
            raise ValueError("Expected nonempty queries matching context columns and a positive batch size")
        parts = []
        for rows in x.split(batch_size):
            hidden, _ = self.feature_encoder(rows, context, categories)
            for block, memory in zip(self.encoder.transformer_blocks, cache):
                hidden, _ = block(hidden, memory)
            parts.append(self.attr_head(hidden + hidden.mean(1, keepdim=True)))
        phi = torch.cat(parts)
        return Explanation((base + phi.sum(-1)) * scale + mean,
                           (base * scale + mean).expand(len(x)), phi * scale)

    def predict(self, X, batch_size=128):
        return self(X, batch_size).prediction

    def explain(self, X, batch_size=128):
        return self(X, batch_size)


@dataclass(frozen=True)
class XPFNExplanation:
    """Direct model output in target units, aligned with query rows and columns."""

    predictions: np.ndarray
    base_values: np.ndarray
    values: np.ndarray
    data: np.ndarray
    feature_names: tuple[str, ...]
    display_data: np.ndarray | None = None

    def to_shap(self):
        """Wrap existing values for SHAP plots without running another explainer."""
        import shap
        return shap.Explanation(values=self.values, base_values=self.base_values,
                                data=self.data, display_data=self.display_data,
                                feature_names=list(self.feature_names))


class XPFNRegressor(RegressorMixin, BaseEstimator):
    """Regression with cached labeled examples. No gradient updates in fit.

    categorical_features_indices adds zero-based column positions to the
    inferred string and pandas category columns. Codes are learned in fit; missing
    and unseen labels map to NaN. Alternatively, pass
    categories={column: size} for inputs already coded from 0 to size - 1.
    """

    def __init__(self, *, device="cpu", batch_size=128, categorical_features_indices=None,
                 categories=None, weights=None,
                 repo_id=None, revision=None, local_files_only=False):
        self.device = device
        self.batch_size = batch_size
        self.categorical_features_indices = categorical_features_indices
        self.categories = categories
        self.weights = weights
        self.repo_id = repo_id
        self.revision = revision
        self.local_files_only = local_files_only

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    @staticmethod
    def _infer_categories(X):
        if hasattr(X, "columns") and hasattr(X, "iloc"):
            from pandas.api.types import infer_dtype
            return [i for i, dtype in enumerate(X.dtypes)
                    if dtype.name in ("category", "string", "str")
                    or (dtype.kind == "O" and infer_dtype(X.iloc[:, i], skipna=True) == "string")]
        values = np.asarray(X, dtype=object) if isinstance(X, (list, tuple)) else X
        if not isinstance(values, np.ndarray) or values.ndim != 2 or values.dtype.kind not in "OU":
            return []
        # NumPy may promote an entire mixed table to strings, including numeric columns.
        columns = []
        for i, col in enumerate(values.T):
            try:
                col.astype(np.float64)
            except (ValueError, TypeError):
                if any(isinstance(v, str) for v in col):
                    columns.append(i)
        return columns

    def _category_columns(self, keys):
        names = list(getattr(self, "feature_names_in_", []))
        if len(set(names)) != len(names):
            raise ValueError("Column names must be unique")
        columns = []
        for key in keys:
            if self.categories is not None and isinstance(key, str):
                if key not in names:
                    raise ValueError(f"Unknown categorical feature: {key}")
                key = names.index(key)
            if (not isinstance(key, Integral) or isinstance(key, bool)
                    or not 0 <= key < self.n_features_in_ or key in columns):
                raise ValueError(f"Invalid or duplicate categorical feature: {key}")
            columns.append(int(key))
        return columns

    @staticmethod
    def _labels(X):
        # Normalize pandas nullable values before sklearn converts to an array.
        if hasattr(X, "isna") and hasattr(X, "columns"):
            return X.astype(object).mask(X.isna(), np.nan)
        return X

    def _encode(self, X, *, fit):
        columns = self.categorical_features_indices_
        if columns:
            labels = X[:, columns]
            labels[np.equal(labels, None)] = np.nan
            if fit:
                self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value",
                                               unknown_value=np.nan)
                codes = self.encoder_.fit_transform(labels)
            else:
                codes = self.encoder_.transform(labels)
            X = X.copy()
            X[:, columns] = codes
        return check_array(X, dtype=np.float32, ensure_all_finite="allow-nan")

    def fit(self, X, y):
        """Encode context rows; named query columns must match in name and order."""
        self.__dict__.pop("model_", None)
        self.__dict__.pop("encoder_", None)
        if hasattr(X, "columns") and not all(isinstance(c, str) for c in X.columns):
            raise ValueError("Use string column names or pass a NumPy array")
        keys = self.categorical_features_indices
        if self.categories is not None:
            if keys is not None or not isinstance(self.categories, Mapping):
                raise ValueError("Use categorical_features_indices or a categories mapping, not both")
            keys = self.categories
        else:
            if keys is None:
                keys = []
            if not isinstance(keys, (list, tuple, range, np.ndarray)) or np.ndim(keys) != 1:
                raise ValueError("categorical_features_indices must be a sequence of column indices")
            keys = list(keys)
            keys.extend(i for i in self._infer_categories(X) if i not in keys)
        encode = self.categories is None and len(keys) > 0
        X, y = validate_data(self, self._labels(X) if encode else X, y, reset=True,
                             dtype=object if encode else np.float32, y_numeric=True,
                             ensure_min_samples=2, ensure_all_finite="allow-nan")
        columns = self._category_columns(keys)
        self.categorical_features_indices_ = columns
        categories = {}
        if encode:
            X = self._encode(X, fit=True)
            for col in columns:
                size = len(np.unique(X[np.isfinite(X[:, col]), col]))
                if not 2 <= size <= 12:
                    name = getattr(self, "feature_names_in_", range(self.n_features_in_))[col]
                    raise ValueError(f"Feature {name!r} has {size} training levels; expected 2 to 12")
                categories[col] = size
        else:
            for col, size in zip(columns, (self.categories or {}).values()):
                if not isinstance(size, Integral):
                    raise ValueError("Use integer cardinalities")
                categories[col] = int(size)
        with torch.random.fork_rng(devices=[]):
            model = XPFN(self.device, self.weights, repo_id=self.repo_id,
                         revision=self.revision, local_files_only=self.local_files_only)
        self.model_ = model.fit(np.ascontiguousarray(X), np.ascontiguousarray(y), categories=categories)
        return self

    def _infer(self, X):
        check_is_fitted(self, "model_")
        if not isinstance(self.batch_size, Integral) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if hasattr(self, "feature_names_in_") and not hasattr(X, "columns"):
            raise ValueError("Provide the same named columns used in fit")
        if hasattr(self, "encoder_"):
            x = validate_data(self, self._labels(X), reset=False, dtype=object,
                              ensure_all_finite="allow-nan")
            x = self._encode(x, fit=False)
        else:
            x = validate_data(self, X, reset=False, dtype=np.float32, ensure_all_finite="allow-nan")
        x = np.ascontiguousarray(x)
        return x, self.model_.explain(x, int(self.batch_size))

    def predict(self, X):
        """Return a one-dimensional NumPy array."""
        return self._infer(X)[1].prediction.cpu().numpy()

    def explain(self, X):
        """Get predictions and additive explanations together in one inference call."""
        x, out = self._infer(X)
        names = getattr(self, "feature_names_in_", [f"x{i}" for i in range(x.shape[1])])
        display = None
        if hasattr(self, "encoder_"):
            display = x.astype(object)
            raw = np.asarray(self._labels(X), dtype=object)
            for col in self.categorical_features_indices_:
                display[:, col] = raw[:, col].astype(str)
                display[np.isnan(x[:, col]), col] = "Missing"
        return XPFNExplanation(out.prediction.cpu().numpy(), out.base.cpu().numpy().copy(),
                               out.contributions.cpu().numpy(), x.copy(), tuple(names), display)
