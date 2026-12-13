import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold


@torch.no_grad()
def cold_start_new_nodes(model, A_hat, seen_mask, rounds=3):
    W = model.encoder.node_emb.weight
    n_nodes = W.shape[0]
    E = torch.as_tensor(A_hat["edge_endpoints"], dtype=torch.long)
    if E.numel() == 0:
        return 0
    src = torch.cat([E[:, 0], E[:, 1]])
    dst = torch.cat([E[:, 1], E[:, 0]])
    adj = torch.sparse_coo_tensor(
        torch.stack([src, dst]), torch.ones(len(src)), (n_nodes, n_nodes)
    ).coalesce()

    unseen = ~seen_mask
    seen = seen_mask.clone()
    filled = 0
    for _ in range(rounds):
        m = seen.float().unsqueeze(1)
        denom = torch.sparse.mm(adj, m).squeeze(1)          # (n_nodes,) 已见邻居数
        num = torch.sparse.mm(adj, W * m)                   # (n_nodes, d)
        newly = unseen & (~seen) & (denom > 0)
        if not newly.any():
            break
        W[newly] = num[newly] / denom[newly].unsqueeze(1)
        seen = seen | newly
        filled += int(newly.sum())
    # print(f"冷启动节点数: {filled} / {int(unseen.sum())} 个未训练节点")
    return filled


def encode_candidate_index(cands, index_maps, order):
    """
    把候选 k 阶单纯形编码为 (M, k+1) 的边界面索引张量，供解码器取边界面表示。

    位置 i 对应"删掉第 (order-i) 个顶点"得到的那个面（即从后往前删）：
        order=1 -> (b,), (a,)
        order=2 -> (a,b), (a,c), (b,c)      <- 与改动前的 encode_node_index 逐位一致
        order=3 -> (a,b,c), (a,b,d), (a,c,d), (b,c,d)

    边界面的阶数是 order-1，因此查 index_maps[order-1]；order=1 时面是 0-单纯形，
    而 index_maps[0] 以节点 id（而非元组）为键，故单独取值。
    """
    idx = np.empty((len(cands), order + 1), dtype=np.int64)
    face_map = index_maps[order - 1]
    for m, cand in enumerate(cands):
        for i in range(order + 1):
            j = order - i
            face = cand[:j] + cand[j + 1:]
            idx[m, i] = face_map[face[0] if order == 1 else face]
    return torch.from_numpy(idx)


@torch.no_grad()
def score_candidates(model, A_hat, face_idx, base_logits, order, batch=131072):
    """
    对一个候选集打分：p = sigmoid(b_sigma + residual)，返回概率。

    order 阶候选的边界面是 (order-1) 阶，故取编码器输出 H_list[order-1]，
    边界面个数是 order+1。order=2 时与改动前逐位一致（H_list[1]、3 个面）。
    """
    model.eval()
    base_logits = torch.as_tensor(base_logits, dtype=torch.float32)
    H_list = model.encoder(A_hat)
    H_face = H_list[order - 1]
    n_faces = order + 1
    out = torch.empty(face_idx.shape[0])
    for s in range(0, face_idx.shape[0], batch):
        e = min(s + batch, face_idx.shape[0])
        b = H_face[face_idx[s:e]]                       # (B, order+1, d)
        pos = torch.arange(n_faces).unsqueeze(0).expand(b.shape[0], -1)
        residual, _ = model.decoder(b, positions=pos)
        out[s:e] = torch.sigmoid(base_logits[s:e] + residual).cpu()
    return out.numpy()


def rel_ap_score(y_true, scores):
    return average_precision_score(y_true, scores) / np.mean(y_true)


def to_pos(cands, cc):
    """把候选三角形映射为某个 CooccurrenceComplex 节点空间中的位置索引。"""
    return np.array([[cc.node_pos[v] for v in t] for t in cands], dtype=np.int64)


def low_order_logits(X_fit, y_fit, X_val, X_test, n_folds=5, eps=1e-5, seed=0):
    """仅用 fit 数据训练 LR；返回 fit 的 OOF logits 及 val/test logits。"""
    y_fit = np.asarray(y_fit)
    oof = np.zeros(len(y_fit))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_i, oof_i in skf.split(X_fit, y_fit):
        fold_scaler = StandardScaler().fit(X_fit[tr_i])
        X_fold = fold_scaler.transform(X_fit[tr_i])
        X_oof = fold_scaler.transform(X_fit[oof_i])
        fold_clf = LogisticRegression(fit_intercept=True, solver="liblinear",
                                      C=1e42, max_iter=2000)
        fold_clf.fit(X_fold, y_fit[tr_i])
        oof[oof_i] = fold_clf.predict_proba(X_oof)[:, 1]

    scaler = StandardScaler().fit(X_fit)
    X_fit_scaled = scaler.transform(X_fit)
    clf = LogisticRegression(fit_intercept=True, solver="liblinear",
                             C=1e42, max_iter=2000)
    clf.fit(X_fit_scaled, y_fit)
    val = clf.predict_proba(scaler.transform(X_val))[:, 1]
    test = clf.predict_proba(scaler.transform(X_test))[:, 1]

    def logit(p):
        p = np.clip(p, eps, 1 - eps)
        return np.log(p / (1 - p))

    return (logit(oof).astype(np.float32), logit(val).astype(np.float32),
            logit(test).astype(np.float32), test)
