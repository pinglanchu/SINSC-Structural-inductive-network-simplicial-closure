import os
from pathlib import Path
import torch
from itertools import combinations
import numpy as np
from collections import defaultdict


CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
DATA_DIR = ROOT / "Data"
RESULTS_DIR = ROOT / "Results"

# ============================================================
# 1. 数据加载与单纯复形构建
# ============================================================

# Per-dataset/order split overrides. The defaults (0.5, 0.7) reproduce every
# previously reported number; only the listed combinations use a different
# temporal split. Keys are (dataset, prediction_order).
SPLIT_QUANTILE_OVERRIDES = {
    # bills-house order-3 has too few late closure positives for a readable PR
    # curve under the default 50/20/30 split. 60/15/25 keeps the observed
    # window at the 75th percentile (9 test positives instead of 5) while
    # giving the training split more positives as well.
    ("bills-house", 3): (0.60, 0.75),
}


def split_quantiles(dataset, order=None):
    """Return the (start, med) time quantiles for one dataset/order.

    ``order=None`` returns the default split and keeps callers that do not
    know the prediction order bit-for-bit on the original behavior.
    """
    if order is None:
        return 0.5, 0.7
    return SPLIT_QUANTILE_OVERRIDES.get((str(dataset), int(order)), (0.5, 0.7))


# Rolling-origin runs need a third boundary: the end of the target window.
# The driver sets this environment variable per fold so every baseline script
# observes the same windows without a new CLI flag on each of them. When the
# variable is absent (the default), behavior is unchanged bit-for-bit.
TEMPORAL_OVERRIDE_ENV = "SCN_TEMPORAL_OVERRIDE"


def temporal_params(dataset, order):
    """Return (start, med, end) quantiles for one dataset/order.

    ``end=1.0`` means the original open-ended future window
    ``[med_t, max(times) + 1)``. A smaller value clips the future window at
    that quantile, which is what rolling-origin folds use to keep their test
    windows disjoint.
    """
    override = os.environ.get(TEMPORAL_OVERRIDE_ENV)
    if override:
        parts = [part.strip() for part in override.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"{TEMPORAL_OVERRIDE_ENV} must be 'start,med,end'; got "
                f"{override!r}."
            )
        return tuple(float(part) for part in parts)
    start_quantile, med_quantile = split_quantiles(dataset, order)
    return start_quantile, med_quantile, 1.0


def temporal_data_for(dataset, order, max_size=8):
    """Build TemporalSimplicialData with the split configured for this task."""
    start_quantile, med_quantile, end_quantile = temporal_params(dataset, order)
    return TemporalSimplicialData(
        dataset,
        max_size=max_size,
        start_quantile=start_quantile,
        med_quantile=med_quantile,
        end_quantile=end_quantile,
    )


class TemporalSimplicialData:
    """bills-house 的时序单纯形数据（nverts / times / simplices）。"""

    def __init__(
        self,
        dataset,
        max_size=8,
        start_quantile=0.5,
        med_quantile=0.7,
        end_quantile=1.0,
    ):
        if not 0.0 < start_quantile < med_quantile < end_quantile <= 1.0:
            raise ValueError(
                "Split quantiles must satisfy 0 < start < med < end <= 1; got "
                f"start={start_quantile}, med={med_quantile}, "
                f"end={end_quantile}."
            )
        self.dataset = dataset
        self.max_size = max_size
        self.start_quantile = float(start_quantile)
        self.med_quantile = float(med_quantile)
        self.end_quantile = float(end_quantile)
        d = DATA_DIR / dataset
        nverts = np.loadtxt(d / "nverts.txt", dtype=int)
        times = np.loadtxt(d / "times.txt")
        simplices = np.loadtxt(d / "simplices.txt", dtype=int)

        # 切成事件列表：每个事件 = (大小, 时间, 节点列表)
        self.events = []
        cur = 0
        for sz, t in zip(nverts, times):
            self.events.append((int(sz), float(t), [int(x) for x in simplices[cur:cur + sz]]))
            cur += sz

        self.min_t = float(np.min(times)) - 1
        # 默认在 0.5 分位点处切分训练/观测窗口、0.7 分位点处切分观测/未来窗口。
        self.start_t = float(np.quantile(times, self.start_quantile))
        self.med_t = float(np.quantile(times, self.med_quantile))
        # end_quantile=1.0 keeps the original open-ended window exactly; a
        # smaller value clips the target window for rolling-origin folds.
        if self.end_quantile >= 1.0:
            self.end_t = float(np.max(times)) + 1
        else:
            self.end_t = float(np.quantile(times, self.end_quantile))

        self._cache = {}


    def collect(self, start, end):
        """
        返回窗口 [start, end) 内的 (nodes, edges, triangles, tetrahedra) 四个集合，
        即 0/1/2/3 阶单纯形。

        注意：tets（3-单纯形）只在编码器表示阶数 >= 3 时才会被消费，
        但这里始终计算——它不参与任何随机数消耗，所以不影响
        --enc-order 2 路径的 bit-for-bit 复现。
        """
        key = (start, end)
        if key in self._cache:
            return self._cache[key]

        nodes, edges, tris, tets = set(), set(), set(), set()
        for sz, t, s in self.events:
            if sz <= self.max_size and start <= t < end:
                nodes.update(s)
                if sz >= 2:
                    for c in combinations(s, 2):
                        edges.add(tuple(sorted(c)))
                if sz >= 3:
                    for c in combinations(s, 3):
                        tris.add(tuple(sorted(c)))
                if sz >= 4:
                    for c in combinations(s, 4):
                        tets.add(tuple(sorted(c)))

        self._cache[key] = (nodes, edges, tris, tets)
        return nodes, edges, tris, tets
    

    @staticmethod
    def hollow_triangles(edges, tris):
        """所有 3 条边都存在、但三角形本身不存在的候选（即"空洞"三角形）。"""
        adj = defaultdict(set)
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        out = []
        for u, v in edges:
            for w in adj[u] & adj[v]:
                if w > v:
                    tri = (u, v, w)
                    if tri not in tris:
                        out.append(tri)
        return out

    @staticmethod
    def hollow_tetrahedra(tris, tets):
        """
        所有 4 个边界面（三角形）都存在、但四面体本身不存在的候选（"空洞"四面体）。

        做法：对每条边 e 收集"以 e 为边"的所有三角形顶点（book[e]），
        任取其中两个顶点 c、d 就得到候选 4-集 {a,b,c,d}；
        再验证剩下两个面 (a,c,d)、(b,c,d) 也在 tris 中。
        (a,b,c)、(a,b,d) 由 book 的构造天然成立。

        返回排序后的列表——四面体集合本身是无序的，排序保证跨进程可复现。
        """
        book = defaultdict(list)
        for a, b, c in tris:
            book[(a, b)].append(c)
            book[(a, c)].append(b)
            book[(b, c)].append(a)
        out = set()
        for (a, b), apexes in book.items():
            if len(apexes) < 2:
                continue
            apexes.sort()
            for i in range(len(apexes)):
                for j in range(i + 1, len(apexes)):
                    c, d = apexes[i], apexes[j]
                    if (a, c, d) in tris and (b, c, d) in tris:
                        q = (a, b, c, d)
                        if q not in tets:
                            out.add(q)
        return sorted(out)


def hollow_edges(nodes, edges, max_cand=0, seed=0):
    """
    1 阶候选：所有端点存在、但边本身不存在的节点对（"空洞边"）。

    这是 get_hollow_size_k 在 k=2 时的自然泛化，但候选规模是 O(n^2)：
    coauth-dblp 有 3.07e9 个非边，无法物化。因此当节点对总数超过 max_cand 时，
    改为在"节点对空间"上均匀随机抽样（用固定 seed 的独立 Generator，
    不触碰全局 np.random 状态），全程不物化全集。
    """
    # 忠实于"全部 0 阶面存在"的定义：所有出现过的节点都是候选端点，
    # 包括只在 size-1 事件里出现、在共现图里度数为 0 的孤立节点。
    # 它们会让 LR 特征里的 log(deg) 取到 log(0)，由 _LOG_FLOOR 兜底。
    node_list = sorted(nodes)
    n = len(node_list)
    total = n * (n - 1) // 2

    if max_cand <= 0 or total <= max_cand:
        return [(u, v) for u, v in combinations(node_list, 2)
                if (u, v) not in edges]

    pos = {v: i for i, v in enumerate(node_list)}
    rng = np.random.default_rng(seed)
    edge_codes = np.fromiter((pos[u] * n + pos[v] for u, v in edges),
                             dtype=np.int64, count=len(edges))
    edge_codes.sort()

    chunks = []
    got, empty_rounds = 0, 0
    while got < max_cand and empty_rounds < 5:
        batch = int((max_cand - got) * 1.3) + 16
        a = rng.integers(0, n, size=batch)
        b = rng.integers(0, n, size=batch)
        keep = a != b
        lo = np.minimum(a[keep], b[keep]).astype(np.int64)
        hi = np.maximum(a[keep], b[keep]).astype(np.int64)
        codes = lo * n + hi
        # 去掉已经是边的候选（大数据集上命中概率 < 0.01%）
        codes = codes[~np.isin(codes, edge_codes)]
        # 连续多轮抽不到新候选说明非边空间已近乎抽尽，避免死循环
        empty_rounds = empty_rounds + 1 if codes.size == 0 else 0
        chunks.append(codes)
        got += codes.size

    picked = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, np.int64)

    # np.unique 会排序，直接截断前 max_cand 个会退化成"取字典序最小的那些"，
    # 使 seed 失效并引入系统性偏差；这里改为随机无放回地取 max_cand 个。
    
    if picked.size > max_cand:
        sel = rng.choice(picked.size, size=max_cand, replace=False)
        picked = picked[sel]

    lo = (picked // n).tolist()
    hi = (picked % n).tolist()
    return [(node_list[x], node_list[y]) for x, y in zip(lo, hi)]


def hollow_candidates(k, window, max_cand=0, seed=0):
    """
    统一的候选生成入口：返回窗口内所有"全部 (k-1) 阶面存在、k 阶单纯形不存在"
    的 k 阶候选。

    k=1 -> 空洞边（节点对）    k=2 -> 空洞三角形    k=3 -> 空洞四面体

    k >= 2 时若候选数超过 max_cand，同样做固定种子的无放回抽样（这里候选已经
    物化，直接下标抽样即可）；k = 1 的抽样在 hollow_edges 内部完成。
    """
    nodes, edges, tris, tets = window
    if k == 1:
        return hollow_edges(nodes, edges, max_cand=max_cand, seed=seed)
    if k == 2:
        out = TemporalSimplicialData.hollow_triangles(edges, tris)
    elif k == 3:
        out = TemporalSimplicialData.hollow_tetrahedra(tris, tets)
    else:
        raise ValueError(f"pred_order 只支持 1/2/3，收到 {k}")

    if max_cand > 0 and len(out) > max_cand:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(out), size=max_cand, replace=False))
        out = [out[i] for i in sel]
    return out


def build_incidence(index_maps, n_simplices, present, max_order):
    """
    在固定的全局索引空间 (index_maps / n_simplices) 上构建归一化关联矩阵，
    但只包含 present[k] 中的 k-单纯形。

    这样训练复形与观测复形共用同一套索引，张量形状完全一致，
    同一个模型可以直接在两者之间迁移。
    """
    A_hat = {}
    for p in range(max_order):
        for q in range(p + 1, max_order + 1):
            rows, cols = [], []
            for qs in present[q]:
                j = index_maps[q][qs]
                for face in combinations(qs, p + 1):
                    # p == 0 时面是 1-元组，而 index_maps[0] 以节点 id 为键
                    key = face[0] if p == 0 else face
                    rows.append(index_maps[p][key])
                    cols.append(j)
            if not rows:
                A_hat[(p, q)] = torch.sparse_coo_tensor(
                    torch.empty((2, 0), dtype=torch.long),
                    torch.empty(0), size=(n_simplices[p], n_simplices[q])
                ).coalesce()
                continue
            idx = torch.tensor([rows, cols], dtype=torch.long)
            A_pq = torch.sparse_coo_tensor(
                idx, torch.ones(len(rows)), size=(n_simplices[p], n_simplices[q])
            ).coalesce()
            d_p = torch.sparse.sum(A_pq, dim=1).to_dense()
            d_q = torch.sparse.sum(A_pq, dim=0).to_dense()
            inv_p = 1.0 / torch.sqrt(d_p.clamp(min=1e-6))
            inv_q = 1.0 / torch.sqrt(d_q.clamp(min=1e-6))
            r, c = A_pq.indices()
            scaled = A_pq.values() * inv_p[r] * inv_q[c]
            A_hat[(p, q)] = torch.sparse_coo_tensor(
                A_pq.indices(), scaled, size=A_pq.size()
            ).coalesce()
    return A_hat
