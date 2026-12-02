"""Native Keras 3 Inductive Demographic-Graph GAT-GRU for Cold-Start EMS Forecasting.

Key leak-free design properties:
1. Self-Inductive Branch: Encodes each node's static public demographics (CDC PLACES)
   and target-shift weather/calendar features without cell IDs or coordinates.
2. Masked Dynamic GRU Branch: Encodes 48h lagged calls + weather history per cell,
   with held-out cells' call lags zeroed in both train and test inputs.
3. No-Self-Loop Sender-Masked GAT: Each cell i attends strictly to its top-K
   demographically similar *other* active training land cells (j != i, j in train & land).
   Enforcing j != i during training as well ensures zero train-to-cold-start shift.
"""

from typing import Tuple
import numpy as np
import keras
from keras import layers, models, regularizers
import keras.ops as ops


class MaskedPoisson(keras.losses.Loss):
    """Poisson deviance loss computed strictly over active training cells (mask == 1)."""

    def __init__(self, mask: np.ndarray, eps: float = 1e-7, name: str = "masked_poisson"):
        super().__init__(name=name)
        self.mask = ops.convert_to_tensor(mask, dtype="float32")
        self.eps = eps

    def call(self, y_true, y_pred):
        y_pred_safe = ops.maximum(y_pred, self.eps)
        deviance = y_pred_safe - y_true * ops.log(y_pred_safe)
        masked_dev = deviance * self.mask
        denom = ops.sum(self.mask) * ops.cast(ops.shape(y_true)[0], "float32") + 1e-8
        return ops.sum(masked_dev) / denom


class MaskedDemographicGAT(layers.Layer):
    """Single-head scaled dot-product GAT with demographic prior & sender masking."""

    def __init__(self, d_model: int = 32, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.dropout_rate = dropout_rate
        self.q_proj = layers.Dense(d_model, use_bias=False)
        self.k_proj = layers.Dense(d_model, use_bias=False)
        self.v_proj = layers.Dense(d_model, use_bias=False)
        self.attn_drop = layers.Dropout(dropout_rate)

    def call(self, query_feat, sender_feat, adj_prior, training=None):
        """
        Args:
            query_feat: (B, N, D_q) target node static embeddings
            sender_feat: (B, N, D_s) sender node GRU temporal embeddings
            adj_prior: (B, N, N) non-negative demographic similarity weights;
                       0.0 indicates masked/disallowed sender edge (including self & test nodes)
        Returns:
            agg: (B, N, d_model) aggregated neighbor representation
            alpha: (B, N, N) attention weights
        """
        q = self.q_proj(query_feat)
        k = self.k_proj(sender_feat)
        v = self.v_proj(sender_feat)

        scale = ops.sqrt(ops.cast(self.d_model, "float32"))
        logits = ops.matmul(q, ops.swapaxes(k, -1, -2)) / scale

        valid_edge = adj_prior > 0.0
        log_prior = ops.log(ops.maximum(adj_prior, 1e-4))
        masked_logits = ops.where(valid_edge, logits + log_prior, -1e9)

        alpha = ops.softmax(masked_logits, axis=-1)
        has_any_edge = ops.cast(ops.sum(ops.cast(valid_edge, "float32"), axis=-1, keepdims=True) > 0.0, "float32")
        alpha = alpha * has_any_edge
        alpha_dropped = self.attn_drop(alpha, training=training)

        agg = ops.matmul(alpha_dropped, v)
        return agg, alpha

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"d_model": self.d_model, "dropout_rate": self.dropout_rate})
        return cfg


def build_demographic_similarity_graph(
    spatial_raw: np.ndarray,
    land_mask: np.ndarray,
    train_mask: np.ndarray,
    top_k: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds leak-free demographic cosine-similarity matrix A_demo (N, N).

    Only active training land cells (train_mask & land_mask) can be senders,
    and self-loops are excluded (j != i) so training matches cold-start inference.
    """
    from sklearn.preprocessing import StandardScaler

    nr_rows, nr_cols, n_feat = spatial_raw.shape
    n_nodes = nr_rows * nr_cols
    flat_feat = spatial_raw.reshape(n_nodes, n_feat).copy()

    land_flat = land_mask.ravel()
    sender_flat = (train_mask & land_mask).ravel()

    # Standardize strictly on active training land cells
    scaler = StandardScaler()
    scaler.fit(flat_feat[sender_flat])
    z = scaler.transform(flat_feat).astype(np.float32)

    # Cosine similarity across normalized demographic profiles (exclude land_frac col 1 if desired, keep all 8)
    norms = np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    z_unit = z / norms
    cos_sim = np.clip(z_unit @ z_unit.T, 0.0, 1.0)

    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    valid_senders = np.where(sender_flat)[0]

    for i in range(n_nodes):
        if not land_flat[i]:
            continue
        # Exclude self-loop so training cells cannot cheat from their own lagged calls
        cand = valid_senders[valid_senders != i]
        sims = cos_sim[i, cand]
        pos_idx = np.where(sims > 0.0)[0]
        if len(pos_idx) > 0:
            chosen = cand[pos_idx]
            chosen_sims = sims[pos_idx]
        else:
            # Fallback to single closest demographic training neighbor if all cosine sims <= 0
            best = int(np.argmax(sims))
            chosen = np.array([cand[best]])
            chosen_sims = np.array([1e-3], dtype=np.float32)

        if len(chosen) > top_k:
            top_order = np.argsort(chosen_sims)[-top_k:]
            chosen = chosen[top_order]
            chosen_sims = chosen_sims[top_order]

        adj[i, chosen] = chosen_sims

    return adj, z.reshape(nr_rows, nr_cols, n_feat)


class BatchedNodeGRU(layers.Layer):
    """Applies a single shared GRU across all N nodes by folding (B, N) into batch."""

    def __init__(self, units: int = 32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.gru = layers.GRU(units)

    def call(self, seq_in, training=None):
        shape = ops.shape(seq_in)
        b, n, l, f = shape[0], shape[1], shape[2], shape[3]
        flat = ops.reshape(seq_in, (b * n, l, f))
        h = self.gru(flat, training=training)
        return ops.reshape(h, (b, n, self.units))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


def build_gat_gru_model(
    nr_rows: int,
    nr_cols: int,
    look_back: int,
    n_seq_features: int,
    n_static_features: int,
    d_model: int = 16,
    lr: float = 1e-3,
    l2_reg: float = 1e-3,
    dropout_rate: float = 0.25,
) -> Tuple[models.Model, models.Model]:
    """Builds the Keras 3 Inductive GAT-GRU model and an attention-inspector model."""
    n_nodes = nr_rows * nr_cols
    reg = regularizers.l2(l2_reg)

    seq_in = layers.Input(shape=(n_nodes, look_back, n_seq_features), name="seq_in")
    static_in = layers.Input(shape=(n_nodes, n_static_features), name="static_in")
    adj_in = layers.Input(shape=(n_nodes, n_nodes), name="adj_prior_in")

    # Branch A: Inductive static encoder (demographics + target weather/calendar)
    h_self = layers.Dense(d_model, activation="relu", kernel_regularizer=reg)(static_in)
    h_self = layers.Dropout(dropout_rate)(h_self)
    h_self = layers.Dense(d_model, activation="relu", kernel_regularizer=reg)(h_self)

    # Branch B: Batched shared GRU over 48h lookback, then masked GAT over training peers
    h_dyn = BatchedNodeGRU(units=d_model, name="temporal_gru")(seq_in)
    h_dyn = layers.Dropout(dropout_rate)(h_dyn)

    gat_layer = MaskedDemographicGAT(d_model=d_model, dropout_rate=0.2, name="demographic_gat")
    h_neigh, attn_weights = gat_layer(h_self, h_dyn, adj_in)

    # Fusion & shared scalar head
    fused = layers.Concatenate(axis=-1)([h_self, h_neigh])
    fused = layers.Dense(d_model, activation="relu", kernel_regularizer=reg)(fused)
    fused = layers.Dropout(dropout_rate)(fused)
    out = layers.Dense(1, activation="softplus")(fused)
    out_grid = layers.Reshape((nr_rows, nr_cols))(out)

    model = models.Model(inputs=[seq_in, static_in, adj_in], outputs=out_grid, name="InductiveGAT_GRU")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0))

    attn_model = models.Model(
        inputs=[seq_in, static_in, adj_in],
        outputs=[out_grid, attn_weights],
        name="InductiveGAT_GRU_Attn",
    )
    return model, attn_model
