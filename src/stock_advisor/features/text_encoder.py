"""GPU-accelerated FinBERT encoding and daily per-ticker text feature aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def modality_scalar_cols(prefix: str) -> list[str]:
    return [
        f"{prefix}_sent_pos_mean",
        f"{prefix}_sent_neg_mean",
        f"{prefix}_sent_neu_mean",
        f"{prefix}_sent_net_mean",
        f"{prefix}_sent_net_max",
        f"{prefix}_sent_net_min",
        f"{prefix}_sent_net_std",
        f"{prefix}_log1p_count",
        f"{prefix}_has_modality",
    ]


@dataclass
class DailyTextFeatures:
    scalars: pd.DataFrame
    cls_embeddings: np.ndarray  # shape (len(scalars), 768)


class FinBertTextEncoder:
    """Batch FinBERT scorer returning sentiment probabilities and 768-dim [CLS] embeddings."""

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        batch_size: int = 256,
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.pos_idx = next(i for i, lbl in id2label.items() if "pos" in lbl)
        self.neg_idx = next(i for i, lbl in id2label.items() if "neg" in lbl)
        self.neu_idx = next(i for i, lbl in id2label.items() if "neu" in lbl)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], show_progress: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return (probs [N, 3] as [pos, neg, neu], cls_embeddings [N, 768])."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 768), dtype=np.float32)

        probs_out = np.zeros((n, 3), dtype=np.float32)
        cls_out = np.zeros((n, 768), dtype=np.float32)

        use_amp = self.device.startswith("cuda")
        iterator = range(0, n, self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"FinBERT ({self.device})", unit="batch")

        for start in iterator:
            end = min(n, start + self.batch_size)
            batch_texts = texts[start:end]
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.model(**enc, output_hidden_states=True)
            else:
                out = self.model(**enc, output_hidden_states=True)

            softmax_probs = torch.softmax(out.logits.float(), dim=-1)
            reordered = torch.stack(
                [
                    softmax_probs[:, self.pos_idx],
                    softmax_probs[:, self.neg_idx],
                    softmax_probs[:, self.neu_idx],
                ],
                dim=-1,
            )
            cls_vec = out.hidden_states[-1][:, 0, :].float()

            probs_out[start:end] = reordered.cpu().numpy()
            cls_out[start:end] = cls_vec.cpu().numpy()

        return probs_out, cls_out


def aggregate_daily_text_features(
    df: pd.DataFrame,
    text_series: pd.Series,
    prefix: str,
    encoder: FinBertTextEncoder,
    max_per_day: int = 25,
    show_progress: bool = False,
) -> DailyTextFeatures:
    """Cap per-day items, score via FinBERT, and aggregate into daily stats + mean [CLS]."""
    cols = ["ticker", "session_date", *modality_scalar_cols(prefix)]
    if df.empty:
        return DailyTextFeatures(
            scalars=pd.DataFrame(columns=cols),
            cls_embeddings=np.zeros((0, 768), dtype=np.float32),
        )

    work = df[["ticker", "session_date", "published_utc", "is_date_only"]].copy()
    work["_text"] = text_series.fillna("").astype(str).str.strip()
    work = work[work["session_date"].notna() & (work["_text"].str.len() > 0)].copy()

    if work.empty:
        return DailyTextFeatures(
            scalars=pd.DataFrame(columns=cols),
            cls_embeddings=np.zeros((0, 768), dtype=np.float32),
        )

    # Prefer items with exact intraday timestamps over date-only items, then earliest published
    work = work.sort_values(
        ["ticker", "session_date", "is_date_only", "published_utc"],
        ascending=[True, True, True, True],
    )
    work = work.groupby(["ticker", "session_date"], sort=False).head(max_per_day).reset_index(drop=True)

    probs, cls_vecs = encoder.encode_texts(work["_text"].tolist(), show_progress=show_progress)
    work["pos"] = probs[:, 0]
    work["neg"] = probs[:, 1]
    work["neu"] = probs[:, 2]
    work["net"] = probs[:, 0] - probs[:, 1]

    grouped = work.groupby(["ticker", "session_date"], sort=True)
    scalar_rows: list[dict] = []
    cls_rows: list[np.ndarray] = []

    for (ticker, session_date), grp in grouped:
        idx = grp.index.to_numpy()
        cnt = len(idx)
        net_vals = grp["net"].to_numpy(dtype=np.float32)
        scalar_rows.append(
            {
                "ticker": ticker,
                "session_date": session_date,
                f"{prefix}_sent_pos_mean": float(grp["pos"].mean()),
                f"{prefix}_sent_neg_mean": float(grp["neg"].mean()),
                f"{prefix}_sent_neu_mean": float(grp["neu"].mean()),
                f"{prefix}_sent_net_mean": float(net_vals.mean()),
                f"{prefix}_sent_net_max": float(net_vals.max()),
                f"{prefix}_sent_net_min": float(net_vals.min()),
                f"{prefix}_sent_net_std": float(net_vals.std(ddof=1)) if cnt > 1 else 0.0,
                f"{prefix}_log1p_count": float(np.log1p(cnt)),
                f"{prefix}_has_modality": 1.0,
            }
        )
        cls_rows.append(cls_vecs[idx].mean(axis=0))

    scalars_df = pd.DataFrame(scalar_rows, columns=cols)
    cls_mat = np.vstack(cls_rows).astype(np.float32)
    return DailyTextFeatures(scalars=scalars_df, cls_embeddings=cls_mat)
