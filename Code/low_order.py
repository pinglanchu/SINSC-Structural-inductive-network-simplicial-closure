from itertools import combinations
import scipy.sparse as sp
import numpy as np

# ============================================================
# 4. link_prediction.py 的 LR 基线（复现论文对照）
# ============================================================

_LOG_FLOOR = 1e-12


class CooccurrenceComplex:
    """复现 link_prediction.py 中 process_aux 得到的 B / G / S_deg。"""

    def __init__(self, data, start, end):
        # collect() 现在返回 4 元组（多了 3 阶单纯形）；LR 基线只用 0/1/2 阶
        node_ids, edges, tris, _tets = data.collect(start, end)
        self.node_list = sorted(node_ids)
        self.node_pos = {v: i for i, v in enumerate(self.node_list)}
        n = len(self.node_list)

        # 节点-单纯形关联矩阵（包含单点单纯形，与 process_aux 一致）
        rows, cols = [], []
        col = 0
        for sz, t, s in data.events:
            if sz <= data.max_size and start <= t < end:
                for v in s:
                    rows.append(self.node_pos[v])
                    cols.append(col)
                col += 1
        A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, col)).tocsr()
        B = (A @ A.T).tocsr()
        B.setdiag(0)
        B.eliminate_zeros()

        self.B = B
        self.adj = (B > 0).astype(np.int8)
        self.deg = np.asarray(self.adj.sum(axis=1)).ravel().astype(np.float64)
        self.sdeg = np.asarray(B.sum(axis=1)).ravel().astype(np.float64)
        # 节点数只有几百，直接转稠密更方便向量化
        self.adj_bool = self.adj.toarray().astype(bool)
        adj32 = self.adj.astype(np.int32)
        self.cn = (adj32 @ adj32.T).toarray()

    def features(self, cands, size=3):
        """
        严格复刻 link_prediction.py 的 create_feature_matrix。

        注意 size 是**候选含有的顶点数**（论文里的 k：边=2、三角形=3、四面体=4），
        不是单纯形的阶数。两者关系为 size = order + 1，调用时别传混了。

        size=3 走专门分支（节点对顺序 (1,2),(2,3),(1,3)），与改动前逐位一致；
        其余 size 走 else 分支：候选内部升序后取所有二组合（字典序）。
        size=2（边）时没有节点对特征，npairs=0。
        """
        cands = np.asarray(cands, dtype=np.int64)
        M = len(cands)
        nf = 2 * len(list(combinations(range(size), 2))) + 2 * size + 1   # size=3 -> 13
        X = np.zeros((M, 2 * nf))

        if size == 3:
            # 三对节点：(n1,n2), (n2,n3), (n1,n3)，每对内部排序
            P = np.stack([
                np.sort(cands[:, [0, 1]], axis=1),
                np.sort(cands[:, [1, 2]], axis=1),
                np.sort(cands[:, [0, 2]], axis=1),
            ], axis=1)                                              # (M, 3, 2)
        elif size == 2:
            P = np.sort(cands, axis=1)[:, None, :]                  # (M, 1, 2)
        else:
            # size >= 4：cands 已由候选生成保证升序，按位置取二组合即为字典序
            P = np.stack([np.sort(cands[:, list(p)], axis=1)
                          for p in combinations(range(size), 2)], axis=1)

        npairs = P.shape[1]
        for j in range(npairs):
            X[:, j] = np.asarray(self.B[P[:, j, 0], P[:, j, 1]]).ravel()
        c = npairs
        for j in range(size):
            X[:, c + j] = self.deg[cands[:, j]]
        c += size
        for j in range(size):
            X[:, c + j] = self.sdeg[cands[:, j]]
        c += size
        for j in range(npairs):
            X[:, c + j] = self.cn[P[:, j, 0], P[:, j, 1]]
        c += npairs
        # 所有顶点共同邻居数（分块，避免 M x N 的稠密布尔矩阵占满内存）
        # size=2（边）时退化为单个端点的邻居数，与 create_feature_matrix
        # 里 `for l in range(2, k+1)` 在 k=2 时为空循环的行为一致
        A = self.adj_bool
        for s in range(0, M, 50000):
            e = min(s + 50000, M)
            acc = np.ones((e - s, A.shape[1]), dtype=bool)
            for j in range(size):
                acc &= A[cands[s:e, j]]
            X[s:e, c] = acc.sum(axis=1)
        c += 1
        assert c == nf

        # 取 log 的这几列都是非负计数，可以为 0：
        #   - size=2（边）时，候选自身的 B[u][v] 恒为 0——候选按定义就不是边，
        #     这一列是结构性退化，对 LR 不携带任何信息；端点里还可能含有只在
        #     size-1 事件中出现、共现度数为 0 的孤立节点（deg / sdeg 也为 0）；
        #   - size>=3 时候选的 (size-1) 阶面全部存在，对应计数恒 >= 1。
        # 论文原版对这里直接 np.log()，跑 k=2 会得到 -inf 并被 StandardScaler 拒绝；
        # 它从未跑过 k=2 所以没暴露。这里用极小正常数兜底。
        # size>=3 时所有计数 >= 1，np.maximum 是恒等操作，旧结果不受影响。
        X[:, nf:nf + npairs + 2 * size] = np.log(
            np.maximum(X[:, 0:npairs + 2 * size], _LOG_FLOOR))
        X[:, nf + npairs + 2 * size:] = np.log(X[:, npairs + 2 * size:nf] + 1)
        return X

    def homophily_flag(self, cands, label_dict):
        """复刻 create_feature_matrix_homophily：只比较相邻节点对 (n1,n2),(n2,n3)..."""
        out = np.zeros(len(cands))
        for idx, row in enumerate(cands):
            homo = True
            try:
                for i in range(len(row) - 1):
                    if label_dict[int(row[i])] != label_dict[int(row[i + 1])]:
                        homo = False
            except Exception:
                homo = False
            out[idx] = 1.0 if homo else 0.0
        return out
