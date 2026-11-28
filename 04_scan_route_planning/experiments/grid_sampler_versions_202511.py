"""Before/after adding a sparse-grid fallback when threshold is zero."""
import random
import numpy as np

class SafeNeighborhoodSampler:
    def grid_sample_points(self, matrix, grid_h=6, grid_w=6, threshold=0.8, safe_radius=1):
        """
        将矩阵按 grid_h x grid_w 网格化，每个网格挑选一个安全点作为采样点。
        
        参数：
            matrix : np.array(bool)，要采样的矩阵
            grid_h, grid_w : int，每个网格的高度和宽度
            threshold : float，网格中 True 占比阈值
            safe_radius : int，候选点周围 safe_radius 范围内必须全部为 True

        返回：
            samples : np.array，形状 (N,2)，每行是 (y,x) 坐标
        """
        h, w = matrix.shape
        samples = []

        for y0 in range(0, h, grid_h):
            y1 = min(y0 + grid_h, h)
            for x0 in range(0, w, grid_w):
                x1 = min(x0 + grid_w, w)
                sub = matrix[y0:y1, x0:x1]

                # 网格中 True 占比不足，跳过
                if np.mean(sub) < threshold:
                    continue

                # 收集当前网格内所有符合 safe_radius 条件的候选点
                candidates = []
                for yy in range(y0, y1):
                    for xx in range(x0, x1):
                        yy0, yy1 = max(0, yy - safe_radius), min(h, yy + safe_radius + 1)
                        xx0, xx1 = max(0, xx - safe_radius), min(w, xx + safe_radius + 1)
                        if np.all(matrix[yy0:yy1, xx0:xx1]):
                            candidates.append([yy, xx])

                # 如果有候选点，随机选择一个加入 samples
                if candidates:
                    chosen = candidates[np.random.randint(len(candidates))]
                    samples.append(chosen)

        return np.array(samples, dtype=int)


class SparseFallbackSampler:
    def grid_sample_points(self, matrix, grid_h=6, grid_w=6, threshold=0.8, safe_radius=1):
        """
        将矩阵按 grid_h x grid_w 网格化，每个网格挑选一个安全点作为采样点。
        
        参数：
            matrix : np.array(bool)，要采样的矩阵
            grid_h, grid_w : int，每个网格的高度和宽度
            threshold : float，网格中 True 占比阈值
            safe_radius : int，候选点周围 safe_radius 范围内必须全部为 True

        返回：
            samples : np.array，形状 (N,2)，每行是 (y,x) 坐标
        """
        h, w = matrix.shape
        samples = []

        for y0 in range(0, h, grid_h):
            y1 = min(y0 + grid_h, h)
            for x0 in range(0, w, grid_w):
                x1 = min(x0 + grid_w, w)
                sub = matrix[y0:y1, x0:x1]

                            # ✅ threshold == 0：随机挑选 sub 中的 True 点
                if threshold == 0:
                    true_points = np.argwhere(sub)
                    if len(true_points) > 0:
                        yy_sub, xx_sub = random.choice(true_points)
                        samples.append([y0 + yy_sub, x0 + xx_sub])
                    continue
                # 网格中 True 占比不足，跳过
                if np.mean(sub) < threshold:
                    continue

                # 收集当前网格内所有符合 safe_radius 条件的候选点
                candidates = []
                for yy in range(y0, y1):
                    for xx in range(x0, x1):
                        yy0, yy1 = max(0, yy - safe_radius), min(h, yy + safe_radius + 1)
                        xx0, xx1 = max(0, xx - safe_radius), min(w, xx + safe_radius + 1)
                        if np.all(matrix[yy0:yy1, xx0:xx1]):
                            candidates.append([yy, xx])

                # 如果有候选点，随机选择一个加入 samples
                if candidates:
                    chosen = candidates[np.random.randint(len(candidates))]
                    samples.append(chosen)

        return np.array(samples, dtype=int)


