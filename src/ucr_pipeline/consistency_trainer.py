"""Plan D 的干预一致性训练器。"""

import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .interventions import SUPPORTED_INTERVENTIONS, apply_torch_intervention
from .model import create_dataloader
from .trainer import UCRTrainer


class ConsistencyTrainer(UCRTrainer):
    """在基础损失之外约束原始窗口与干预窗口的异常分数一致。"""

    def train_consistency(
        self,
        train_data,
        epochs=50,
        batch_size=32,
        learning_rate=5e-4,
        window_size=100,
        interventions=("scale", "offset", "gaussian_noise", "channel_dropout"),
        strengths=(0.1, 0.2, 0.4),
        affected_fraction=0.5,
        lambda_aug=0.0,
        lambda_score=0.01,
        consistency_mode="normalized",
        seed=42,
    ):
        if not interventions or any(k not in SUPPORTED_INTERVENTIONS for k in interventions):
            raise ValueError(f"无效干预列表: {interventions}")
        if not strengths or any(not 0 < r <= 1 for r in strengths):
            raise ValueError("训练干预强度必须在 (0,1]")
        if consistency_mode not in ("raw", "normalized"):
            raise ValueError("consistency_mode 必须是 raw 或 normalized")

        loader = create_dataloader(
            train_data, window_size=window_size, batch_size=batch_size, shuffle=True
        )
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        rng = np.random.default_rng(seed)
        history = []

        print(f"\n[一致性训练] 数据={train_data.shape}, 窗口={window_size}")
        print(f"[一致性训练] lambda_aug={lambda_aug}, lambda_score={lambda_score}, "
              f"mode={consistency_mode}, 干预={list(interventions)}")

        for epoch in range(epochs):
            self.model.train()
            sums = {"total": 0.0, "clean": 0.0, "aug": 0.0, "consistency": 0.0}
            t0 = time.time()
            for batch in loader:
                x = batch.to(self.device, non_blocking=True)
                kind = str(rng.choice(interventions))
                strength = float(rng.choice(strengths))
                x_aug = apply_torch_intervention(
                    x, kind, strength, affected_fraction=affected_fraction
                )

                clean_output = self.model(x)
                aug_output = self.model(x_aug)
                clean_loss = self.model.compute_loss(clean_output, x)["total_loss"]
                aug_loss = self.model.compute_loss(aug_output, x_aug)["total_loss"]
                clean_score = clean_output["fused_score"].detach()
                aug_score = aug_output["fused_score"]
                if consistency_mode == "normalized":
                    clean_score = self._normalize_score(clean_score)
                    aug_score = self._normalize_score(aug_score)
                score_loss = F.smooth_l1_loss(aug_score, clean_score)
                total_loss = clean_loss + lambda_aug * aug_loss + lambda_score * score_loss

                optimizer.zero_grad()
                if torch.isnan(total_loss):
                    continue
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                optimizer.step()

                sums["total"] += total_loss.item()
                sums["clean"] += clean_loss.item()
                sums["aug"] += aug_loss.item()
                sums["consistency"] += score_loss.item()

            n = max(len(loader), 1)
            row = {k: v / n for k, v in sums.items()}
            history.append(row)
            print(f"  epoch [{epoch+1:03d}/{epochs}] total={row['total']:.6f} "
                  f"clean={row['clean']:.6f} aug={row['aug']:.6f} "
                  f"cons={row['consistency']:.6f} {time.time()-t0:.1f}s")
        print("[一致性训练] 完成")
        return history

    @staticmethod
    def _normalize_score(score):
        """窗口内标准化，约束异常排序形状而非分数绝对尺度。"""
        mean = score.mean(dim=1, keepdim=True)
        std = score.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (score - mean) / std
