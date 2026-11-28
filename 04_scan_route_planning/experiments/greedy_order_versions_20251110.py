"""KD-tree candidate lookup, then direct distance ordering and dense-point suppression."""
import numpy as np
from scipy.spatial import cKDTree

class KDTreeGreedyTrial:
    def greedy_route(self, all_samples, start_x, start_y, layer_step=10, min_dist=6):
        """
        使用贪心最近邻策略生成近似最短路径，仅选择距离上一个点 >= min_dist 的点。

        参数:
            all_samples : np.array, shape (N,2), (y,x) 坐标
            start_x, start_y : int, 起点坐标
            layer_step : 保留参数
            min_dist : float，相邻点的最小距离阈值

        返回:
            route : list[(y,x)] 路径点序列
        """
        if len(all_samples) == 0:
            return []

        points = np.array(all_samples)
        visited = np.zeros(len(points), dtype=bool)
        current = np.array([start_y, start_x])
        route = [tuple(current)]

        tree = cKDTree(points)

        while not np.all(visited):
            # 查找所有未访问点
            unvisited_idx = np.where(~visited)[0]
            if len(unvisited_idx) == 0:
                break

            # 查询当前点到所有未访问点的距离
            dists, idxs = tree.query(current, k=len(points))
            idxs = [i for i in idxs if not visited[i]]  # 过滤未访问的点

            next_idx = None
            for idx in idxs:
                dist = np.linalg.norm(points[idx] - current)
                if dist >= min_dist:
                    next_idx = idx
                    break

            # 如果没有满足最小距离要求的点，则退出
            if next_idx is None:
                break

            next_point = points[next_idx]
            visited[next_idx] = True
            route.append(tuple(next_point))
            current = next_point

        return route


class DenseSuppressionGreedyTrial:
    def greedy_route(self, all_samples, start_x, start_y, layer_step=10, min_dist=6):
        """
        使用贪心最近邻策略生成近似最短路径。
        额外逻辑：
            - 只选择距离 >= min_dist 的点
            - 所有距离 < min_dist/2 的点视为“太近”，直接标记为已访问

        参数:
            all_samples : np.array, shape (N,2), (y,x) 坐标
            start_x, start_y : int, 起点坐标
            layer_step : 保留参数
            min_dist : float，相邻点最小距离

        返回:
            route : list[(y,x)] 路径点序列
        """
        if len(all_samples) == 0:
            return []

        points = np.array(all_samples)
        visited = np.zeros(len(points), dtype=bool)
        current = np.array([start_y, start_x])
        route = [tuple(current)]

        tree = cKDTree(points)

        while not np.all(visited):
            # 仅保留未访问点的索引
            unvisited_idx = np.where(~visited)[0]
            if len(unvisited_idx) == 0:
                break

            # 查询当前点到所有未访问点的距离
            dists = np.linalg.norm(points[unvisited_idx] - current, axis=1)
            sorted_idx = np.argsort(dists)
            sorted_unvisited = unvisited_idx[sorted_idx]

            next_idx = None
            for idx in sorted_unvisited:
                dist = np.linalg.norm(points[idx] - current)
                if dist >= min_dist:
                    next_idx = idx
                    break

            # 如果找不到符合 min_dist 的点，就结束
            if next_idx is None:
                break

            # 标记过近的点为已访问（密集区域过滤）
            too_close = unvisited_idx[dists < (min_dist / 2)]
            visited[too_close] = True

            # 移动到下一个点
            next_point = points[next_idx]
            visited[next_idx] = True
            route.append(tuple(next_point))
            current = next_point

        return route


