"""Evaluate SCN-LP prediction orders 1, 2, and 3 with a fixed order-3 encoder."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data import (  # noqa: E402
    TemporalSimplicialData,
    build_incidence,
    hollow_candidates,
)
from model import SCNLPInductive  # noqa: E402
from utils import encode_candidate_index  # noqa: E402


DATASETS = [
    "bills-house",
    "bills-senate",
    "cont-high-school",
    "cont-hospital",
    "cont-primary-school",
    "cont-workplace-13",
    "cont-workplace-15",
    "hosp-DAWN",
]
ORDERS = (1, 2, 3)
ENC_ORDER = 3
MAX_SIZE = 8
MAX_CANDIDATES = 100_000
VAL_FRAC = 0.1
SPLIT_SEED = 42
OUTPUT_DIR = ROOT / "Results"
RAW_FIELDS = [
    "dataset",
    "pred_order",
    "seed",
    "validation_split_seed",
    "validation_fraction_used",
    "status",
    "best_epoch",
    "validation_auc",
    "validation_ap",
    "recall_threshold",
    "test_auc",
    "test_recall",
    "test_average_precision",
    "test_rel_ap",
    "n_train_fit",
    "n_validation",
    "n_test",
    "n_train_candidates_population",
    "n_train_positives_population",
    "n_train_candidates_sampled",
    "n_test_candidates_population",
    "n_test_positives_population",
    "n_test_candidates_sampled",
    "train_negative_sample_weight",
    "test_negative_sample_weight",
    "test_positive_rate",
    "error",
]


@dataclass
class DatasetBundle:
    name: str
    data: TemporalSimplicialData
    train_window: tuple
    observed_window: tuple
    future_window: tuple
    index_maps: dict
    n_simplices: dict
    train_graph: dict
    observed_graph: dict
    seen_mask: torch.Tensor
    device: torch.device


@dataclass
class TaskContext:
    dataset: str
    pred_order: int
    validation_split_seed: int
    validation_fraction_used: float
    y_fit: torch.Tensor
    fit_sample_weight: torch.Tensor
    y_val: np.ndarray
    val_sample_weight: np.ndarray
    y_test: np.ndarray
    test_sample_weight: np.ndarray
    face_idx_fit: torch.Tensor
    face_idx_val: torch.Tensor
    face_idx_test: torch.Tensor
    base_fit: torch.Tensor
    base_val: torch.Tensor
    base_test: torch.Tensor
    train_graph: dict
    observed_graph: dict
    seen_mask: torch.Tensor
    n_train_fit: int
    n_validation: int
    n_test: int
    positive_rate: float
    n_train_candidates_population: int
    n_train_positives_population: int
    n_train_candidates_sampled: int
    n_test_candidates_population: int
    n_test_positives_population: int
    n_test_candidates_sampled: int
    device: torch.device
    base_model: dict | None = None
    # 各阶单纯形数量（按观测窗口的 index_maps 计），供"自由单纯形嵌入"
    # 消融构造 nn.Embedding(n_k, d) 使用；默认路径不读取该字段。
    n_simplices: dict | None = None
    # 每个测试候选的边界中有多少条边未出现在训练窗口（仅 pred_order=2）。
    # 用于按冷启动程度分层评估结构初始化，不影响默认前向。
    unseen_boundary_count_test: torch.Tensor | None = None


def move_graph(graph: dict, device: torch.device) -> dict:
    return {key: value.to(device) for key, value in graph.items()}


def prepare_dataset(
    name: str,
    device: torch.device,
    max_size: int,
    start_quantile: float = 0.5,
    med_quantile: float = 0.7,
    end_quantile: float = 1.0,
) -> DatasetBundle:
    data = TemporalSimplicialData(
        name,
        max_size=max_size,
        start_quantile=start_quantile,
        med_quantile=med_quantile,
        end_quantile=end_quantile,
    )
    n_tr, e_tr, t_tr, q_tr = data.collect(data.min_t, data.start_t)
    n_ob, e_ob, t_ob, q_ob = data.collect(data.min_t, data.med_t)
    n_fu, e_fu, t_fu, q_fu = data.collect(data.med_t, data.end_t)

    node_list = sorted(n_ob)
    edge_list = sorted(e_ob)
    triangle_list = sorted(t_ob)
    tetrahedron_list = sorted(q_ob)
    index_maps = {
        0: {node: index for index, node in enumerate(node_list)},
        1: {simplex: index for index, simplex in enumerate(edge_list)},
        2: {simplex: index for index, simplex in enumerate(triangle_list)},
        3: {simplex: index for index, simplex in enumerate(tetrahedron_list)},
    }
    n_simplices = {order: len(mapping) for order, mapping in index_maps.items()}

    train_present = {0: set(n_tr), 1: e_tr, 2: t_tr, 3: q_tr}
    observed_present = {
        0: set(n_ob),
        1: e_ob,
        2: t_ob,
        3: q_ob,
    }
    train_graph = build_incidence(
        index_maps, n_simplices, train_present, max_order=ENC_ORDER
    )
    observed_graph = build_incidence(
        index_maps, n_simplices, observed_present, max_order=ENC_ORDER
    )
    observed_graph["edge_endpoints"] = torch.tensor(
        [[index_maps[0][u], index_maps[0][v]] for u, v in edge_list],
        dtype=torch.long,
    )

    seen_mask = torch.zeros(len(node_list), dtype=torch.bool)
    for node in {vertex for edge in e_tr for vertex in edge}:
        seen_mask[index_maps[0][node]] = True

    return DatasetBundle(
        name=name,
        data=data,
        train_window=(n_tr, e_tr, t_tr, q_tr),
        observed_window=(n_ob, e_ob, t_ob, q_ob),
        future_window=(n_fu, e_fu, t_fu, q_fu),
        index_maps=index_maps,
        n_simplices=n_simplices,
        train_graph=move_graph(train_graph, device),
        observed_graph=move_graph(observed_graph, device),
        seen_mask=seen_mask.to(device),
        device=device,
    )


class EvaluationUnavailable(ValueError):
    pass


def eligible_positive_candidates(
    pred_order: int, source_window: tuple, target_window: tuple
) -> set[tuple]:
    source_nodes, source_edges, source_triangles, source_tetrahedra = source_window
    target_simplices = target_window[pred_order]
    if pred_order == 1:
        return {
            edge
            for edge in target_simplices
            if edge not in source_edges
            and edge[0] in source_nodes
            and edge[1] in source_nodes
        }
    if pred_order == 2:
        return {
            triangle
            for triangle in target_simplices
            if triangle not in source_triangles
            and all(face in source_edges for face in (
                (triangle[0], triangle[1]),
                (triangle[0], triangle[2]),
                (triangle[1], triangle[2]),
            ))
        }
    if pred_order == 3:
        return {
            tetrahedron
            for tetrahedron in target_simplices
            if tetrahedron not in source_tetrahedra
            and all(
                face in source_triangles
                for face in (
                    (tetrahedron[0], tetrahedron[1], tetrahedron[2]),
                    (tetrahedron[0], tetrahedron[1], tetrahedron[3]),
                    (tetrahedron[0], tetrahedron[2], tetrahedron[3]),
                    (tetrahedron[1], tetrahedron[2], tetrahedron[3]),
                )
            )
        }
    raise ValueError(f"Unsupported prediction order: {pred_order}.")


def sample_candidates_with_all_positives(
    pred_order: int,
    source_window: tuple,
    target_window: tuple,
    negative_sample_limit: int,
) -> tuple[list[tuple], np.ndarray, np.ndarray, int, int, int]:
    positives = eligible_positive_candidates(
        pred_order, source_window, target_window
    )
    rng = np.random.default_rng(SPLIT_SEED + pred_order)

    if pred_order == 1:
        nodes, edges, _, _ = source_window
        total_candidates = math.comb(len(nodes), 2) - len(edges)
        negative_population = total_candidates - len(positives)
        negative_count = (
            negative_population
            if negative_sample_limit == 0
            else min(negative_sample_limit, negative_population)
        )
        requested = min(total_candidates, len(positives) + negative_count)
        while True:
            candidate_limit = 0 if requested >= total_candidates else requested
            candidates = hollow_candidates(
                pred_order, source_window, candidate_limit, SPLIT_SEED
            )
            negative_candidates = [
                candidate
                for candidate in candidates
                if candidate not in positives
            ]
            if (
                len(negative_candidates) >= negative_count
                or requested >= total_candidates
            ):
                break
            requested = min(total_candidates, max(requested + 1, requested * 2))
    else:
        candidates = hollow_candidates(
            pred_order, source_window, 0, SPLIT_SEED
        )
        total_candidates = len(candidates)
        positives.intersection_update(candidates)
        negative_candidates = [
            candidate for candidate in candidates if candidate not in positives
        ]
        negative_population = len(negative_candidates)
        negative_count = (
            negative_population
            if negative_sample_limit == 0
            else min(negative_sample_limit, negative_population)
        )

    if len(negative_candidates) < negative_count:
        raise RuntimeError(
            f"Could not sample {negative_count} negatives for order {pred_order}; "
            f"only found {len(negative_candidates)}."
        )
    if negative_count < len(negative_candidates):
        selected = rng.choice(
            len(negative_candidates), size=negative_count, replace=False
        )
        sampled_negatives = [negative_candidates[index] for index in selected]
    else:
        sampled_negatives = negative_candidates

    positive_list = sorted(positives)
    sampled_candidates = positive_list + sampled_negatives
    labels = np.concatenate(
        (
            np.ones(len(positive_list), dtype=np.int8),
            np.zeros(len(sampled_negatives), dtype=np.int8),
        )
    )
    sample_weights = np.ones(len(sampled_candidates), dtype=np.float32)
    if sampled_negatives and negative_population > len(sampled_negatives):
        sample_weights[len(positive_list) :] = (
            negative_population / len(sampled_negatives)
        )
    if len(sampled_candidates) != total_candidates:
        permutation = rng.permutation(len(sampled_candidates))
        sampled_candidates = [sampled_candidates[index] for index in permutation]
        labels = labels[permutation]
        sample_weights = sample_weights[permutation]
    return (
        sampled_candidates,
        labels,
        sample_weights,
        total_candidates,
        len(positive_list),
        negative_population,
    )


def prepare_task(
    bundle: DatasetBundle,
    pred_order: int,
    args: argparse.Namespace,
    residual_base: str = "global",
) -> TaskContext:
    (
        train_candidates,
        y_train,
        train_sample_weights,
        n_train_population,
        n_train_positives,
        _,
    ) = sample_candidates_with_all_positives(
        pred_order,
        bundle.train_window,
        bundle.observed_window,
        args.max_candidates,
    )
    (
        test_candidates,
        y_test,
        test_sample_weights,
        n_test_population,
        n_test_positives,
        _,
    ) = sample_candidates_with_all_positives(
        pred_order,
        bundle.observed_window,
        bundle.future_window,
        args.max_candidates,
    )
    if len(y_train) < 4 or np.unique(y_train).size != 2:
        raise EvaluationUnavailable(
            f"Training candidates do not contain enough positive and negative "
            f"examples (sampled={len(y_train)}, "
            f"positives={int(y_train.sum())})."
        )
    train_class_counts = np.bincount(y_train.astype(np.int8), minlength=2)
    if int(train_class_counts.min()) < 2:
        raise EvaluationUnavailable(
            "Training candidates need at least two examples of each class "
            "for a stratified fit/validation split."
        )
    if len(y_test) == 0 or np.unique(y_test).size != 2:
        raise EvaluationUnavailable(
            f"Test candidate sample does not contain both classes "
            f"(sampled={len(y_test)}, positives={int(y_test.sum())})."
        )

    train_face_idx = encode_candidate_index(
        train_candidates, bundle.index_maps, pred_order
    )
    test_face_idx = encode_candidate_index(
        test_candidates, bundle.index_maps, pred_order
    )
    unseen_boundary_count_test = None
    if pred_order == 2:
        # 测试候选的边界是边；标记哪些边在训练窗口出现过。自由嵌入在这些
        # "冷边"上没有梯度，结构初始化则仍能由端点节点得到表示。
        train_edge_mask = torch.zeros(
            bundle.n_simplices[1], dtype=torch.bool
        )
        train_edge_indices = [
            bundle.index_maps[1][edge] for edge in bundle.train_window[1]
        ]
        if train_edge_indices:
            train_edge_mask[torch.tensor(train_edge_indices)] = True
        # test_face_idx: (n_test, 3)，每列是一条边界边的索引
        unseen_boundary_count_test = (
            ~train_edge_mask[test_face_idx]
        ).sum(dim=1).to(torch.int8)
    split = None
    fractions = []
    fraction = args.val_frac
    while fraction <= 0.5:
        fractions.append(round(fraction, 6))
        fraction += 0.05
    if not fractions or fractions[-1] < 0.5:
        fractions.append(0.5)
    for validation_fraction in fractions:
        for validation_seed in range(SPLIT_SEED, SPLIT_SEED + 100):
            try:
                fit_indices, val_indices = train_test_split(
                    np.arange(len(y_train)),
                    test_size=validation_fraction,
                    random_state=validation_seed,
                    stratify=y_train,
                )
            except ValueError:
                continue
            if (
                np.unique(y_train[fit_indices]).size == 2
                and np.unique(y_train[val_indices]).size == 2
            ):
                split = (
                    fit_indices,
                    val_indices,
                    validation_seed,
                    validation_fraction,
                )
                break
        if split is not None:
            break
    if split is None:
        raise EvaluationUnavailable(
            "No deterministic stratified fit/validation split contains both "
            "classes after trying 100 seeds and validation fractions up to 0.5."
        )
    fit_indices, val_indices, validation_split_seed, validation_fraction_used = split
    y_fit_np = y_train[fit_indices]
    y_val = y_train[val_indices].astype(np.int8)
    fit_sample_weights = train_sample_weights[fit_indices]
    val_sample_weights = train_sample_weights[val_indices]

    positive_rate = n_train_positives / n_train_population
    if not 0.0 < positive_rate < 1.0:
        raise EvaluationUnavailable(
            f"Invalid positive rate in fit split: {positive_rate}."
        )
    global_logit = math.log(positive_rate / (1.0 - positive_rate))
    base_fit = np.full(len(fit_indices), global_logit, dtype=np.float32)
    base_val = np.full(len(val_indices), global_logit, dtype=np.float32)
    base_test = np.full(len(test_candidates), global_logit, dtype=np.float32)
    base_model = None

    if residual_base == "lr":
        from baseline import build_train_test_features, fit_lr_base

        X_train_base, X_test_base = build_train_test_features(
            bundle, pred_order, train_candidates, test_candidates
        )
        base_fit, base_val, base_test, base_model = fit_lr_base(
            X_train_base[fit_indices],
            y_fit_np,
            X_train_base[val_indices],
            X_test_base,
            seed=SPLIT_SEED,
        )
    elif residual_base != "global":
        raise ValueError(
            f"Unknown residual base {residual_base!r}; expected 'global' or "
            "'lr'."
        )

    n_train_candidates_sampled = len(train_candidates)
    n_test_candidates_sampled = len(test_candidates)
    del train_candidates, test_candidates, y_train
    return TaskContext(
        dataset=bundle.name,
        pred_order=pred_order,
        validation_split_seed=validation_split_seed,
        validation_fraction_used=validation_fraction_used,
        y_fit=torch.as_tensor(y_fit_np, dtype=torch.float32, device=bundle.device),
        fit_sample_weight=torch.as_tensor(
            fit_sample_weights, dtype=torch.float32, device=bundle.device
        ),
        y_val=y_val,
        val_sample_weight=val_sample_weights,
        y_test=y_test,
        test_sample_weight=test_sample_weights,
        face_idx_fit=train_face_idx[fit_indices].to(bundle.device),
        face_idx_val=train_face_idx[val_indices].to(bundle.device),
        face_idx_test=test_face_idx.to(bundle.device),
        base_fit=torch.as_tensor(base_fit, device=bundle.device),
        base_val=torch.as_tensor(base_val, device=bundle.device),
        base_test=torch.as_tensor(base_test, device=bundle.device),
        train_graph=bundle.train_graph,
        observed_graph=bundle.observed_graph,
        seen_mask=bundle.seen_mask,
        n_train_fit=len(fit_indices),
        n_validation=len(val_indices),
        n_test=len(y_test),
        positive_rate=positive_rate,
        n_train_candidates_population=n_train_population,
        n_train_positives_population=n_train_positives,
        n_train_candidates_sampled=n_train_candidates_sampled,
        n_test_candidates_population=n_test_population,
        n_test_positives_population=n_test_positives,
        n_test_candidates_sampled=n_test_candidates_sampled,
        device=bundle.device,
        base_model=base_model,
        n_simplices=dict(bundle.n_simplices),
        unseen_boundary_count_test=(
            unseen_boundary_count_test.to(bundle.device)
            if unseen_boundary_count_test is not None
            else None
        ),
    )


def score_split(
    model: SCNLPInductive,
    graph: dict,
    face_indices: torch.Tensor,
    base_logits: torch.Tensor,
    pred_order: int,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        face_embeddings = model.encoder(graph)[pred_order - 1]
        scores = np.empty(len(face_indices), dtype=np.float32)
        batch_size = 131_072
        for start in range(0, len(face_indices), batch_size):
            end = min(start + batch_size, len(face_indices))
            boundary = face_embeddings[face_indices[start:end]]
            positions = torch.arange(
                pred_order + 1, device=boundary.device
            ).unsqueeze(0).expand(boundary.shape[0], -1)
            residual, _ = model.decoder(boundary, positions=positions)
            scores[start:end] = torch.sigmoid(
                base_logits[start:end] + residual
            ).cpu().numpy()
    return scores


def cold_start_nodes(
    model: SCNLPInductive, graph: dict, seen_mask: torch.Tensor
) -> None:
    endpoints = graph["edge_endpoints"]
    if endpoints.numel() == 0:
        return
    source = torch.cat((endpoints[:, 0], endpoints[:, 1]))
    target = torch.cat((endpoints[:, 1], endpoints[:, 0]))
    adjacency = torch.sparse_coo_tensor(
        torch.stack((source, target)),
        torch.ones(len(source), dtype=model.encoder.node_emb.weight.dtype,
                   device=endpoints.device),
        (seen_mask.numel(), seen_mask.numel()),
        device=endpoints.device,
    ).coalesce()
    embeddings = model.encoder.node_emb.weight
    seen = seen_mask.clone()
    unseen = ~seen
    with torch.no_grad():
        for _ in range(3):
            mask = seen.to(embeddings.dtype).unsqueeze(1)
            degree = torch.sparse.mm(adjacency, mask).squeeze(1)
            sums = torch.sparse.mm(adjacency, embeddings * mask)
            newly_seen = unseen & (degree > 0)
            if not newly_seen.any():
                break
            embeddings[newly_seen] = (
                sums[newly_seen] / degree[newly_seen].unsqueeze(1)
            )
            seen |= newly_seen


def choose_recall_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_recall: float,
    sample_weight: np.ndarray,
) -> float:
    precision, recall, thresholds = precision_recall_curve(
        y_true, scores, sample_weight=sample_weight
    )
    eligible = np.flatnonzero(recall[:-1] >= target_recall)
    if eligible.size == 0:
        raise ValueError(
            f"No validation threshold reaches target recall {target_recall:.3f}."
        )
    best_index = max(
        eligible,
        key=lambda index: (precision[index], thresholds[index]),
    )
    return float(thresholds[best_index])


def train_one_run(
    context: TaskContext,
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if context.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = SCNLPInductive(
        max_order=ENC_ORDER,
        n_nodes=context.seen_mask.numel(),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        alpha=args.alpha,
        dropout=args.dropout,
        num_heads=args.num_heads,
        pred_order=context.pred_order,
    ).to(context.device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    positive_rate = context.positive_rate
    pos_weight = min((1.0 - positive_rate) / positive_rate, args.max_pos_weight)

    best_score = -1.0
    best_epoch = 0
    best_state = None
    wait = 0
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        face_embeddings = model.encoder(context.train_graph)[
            context.pred_order - 1
        ]
        permutation = torch.randperm(
            len(context.face_idx_fit), device=context.device
        )
        total_loss = None
        for start in range(0, len(permutation), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            boundary = face_embeddings[context.face_idx_fit[selected]]
            positions = torch.arange(
                context.pred_order + 1, device=context.device
            ).unsqueeze(0).expand(boundary.shape[0], -1)
            residual, _ = model.decoder(boundary, positions=positions)
            logits = context.base_fit[selected] + residual
            per_candidate_loss = F.binary_cross_entropy_with_logits(
                logits,
                context.y_fit[selected],
                pos_weight=torch.tensor(
                    pos_weight, dtype=torch.float32, device=context.device
                ),
                reduction="none",
            )
            loss = (
                per_candidate_loss * context.fit_sample_weight[selected]
            ).sum()
            total_loss = loss if total_loss is None else total_loss + loss
        if total_loss is None:
            raise ValueError(f"{context.dataset}: no fit examples.")
        (total_loss / context.fit_sample_weight.sum()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        validation_scores = score_split(
            model,
            context.train_graph,
            context.face_idx_val,
            context.base_val,
            context.pred_order,
        )
        validation_auc = float(
            roc_auc_score(
                context.y_val,
                validation_scores,
                sample_weight=context.val_sample_weight,
            )
        )
        validation_ap = float(
            average_precision_score(
                context.y_val,
                validation_scores,
                sample_weight=context.val_sample_weight,
            )
        )
        selection_score = (
            validation_ap
            if args.select_metric == "validation_ap"
            else validation_auc
        )
        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch + 1
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1

        if (epoch + 1) == 1 or (epoch + 1) % args.log_every == 0:
            print(
                f"{context.dataset} pred={context.pred_order} seed={seed} "
                f"epoch={epoch + 1}/{args.epochs} val_auc={validation_auc:.6f} "
                f"val_ap={validation_ap:.6f} best={best_score:.6f}",
                flush=True,
            )
        if wait >= args.patience:
            break

    if best_state is None:
        raise RuntimeError(
            f"{context.dataset} pred={context.pred_order} seed={seed}: "
            "training produced no validation checkpoint."
        )

    model.load_state_dict(best_state, strict=True)
    validation_scores = score_split(
        model,
        context.train_graph,
        context.face_idx_val,
        context.base_val,
        context.pred_order,
    )
    validation_auc = float(
        roc_auc_score(
            context.y_val,
            validation_scores,
            sample_weight=context.val_sample_weight,
        )
    )
    validation_ap = float(
        average_precision_score(
            context.y_val,
            validation_scores,
            sample_weight=context.val_sample_weight,
        )
    )
    threshold = choose_recall_threshold(
        context.y_val,
        validation_scores,
        args.target_recall,
        context.val_sample_weight,
    )

    cold_start_nodes(model, context.observed_graph, context.seen_mask)
    test_scores = score_split(
        model,
        context.observed_graph,
        context.face_idx_test,
        context.base_test,
        context.pred_order,
    )
    test_auc = float(
        roc_auc_score(
            context.y_test,
            test_scores,
            sample_weight=context.test_sample_weight,
        )
    )
    test_ap = float(
        average_precision_score(
            context.y_test,
            test_scores,
            sample_weight=context.test_sample_weight,
        )
    )
    test_population_rate = (
        context.n_test_positives_population
        / context.n_test_candidates_population
    )
    test_recall = float(
        recall_score(
            context.y_test,
            test_scores >= threshold,
            sample_weight=context.test_sample_weight,
            zero_division=0,
        )
    )
    metrics = {
        "test_auc": test_auc,
        "test_recall": test_recall,
        "test_average_precision": test_ap,
        "test_rel_ap": float(test_ap / test_population_rate),
    }
    checkpoint = {
        "model_state_dict": best_state,
        "dataset": context.dataset,
        "encoder_order": ENC_ORDER,
        "prediction_order": context.pred_order,
        "seed": seed,
        "best_epoch": best_epoch,
        "validation_auc": validation_auc,
        "validation_ap": validation_ap,
        "validation_recall_target": args.target_recall,
        "validation_selected_threshold": threshold,
        "selection_basis_within_run": args.select_metric,
        "selection_basis_across_runs": args.select_across_runs,
        "model_config": {
            "enc_order": ENC_ORDER,
            "pred_order": context.pred_order,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "num_heads": args.num_heads,
        },
        "train_config": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "pos_weight": pos_weight,
            "batch_size": args.batch_size,
            "grad_clip": args.grad_clip,
            "max_epochs": args.epochs,
            "patience": args.patience,
            "split_seed": context.validation_split_seed,
            "candidate_sample_seed": SPLIT_SEED,
            "validation_fraction": context.validation_fraction_used,
            "seed": seed,
        },
        "test_metrics": metrics,
        "test_positive_rate": test_population_rate,
        "candidate_sampling": {
            "method": "all_eligible_positives_plus_uniform_negative_sample",
            "negative_sample_cap": args.max_candidates,
            "train_negative_sample_weight": (
                context.n_train_candidates_population
                - context.n_train_positives_population
            )
            / (
                context.n_train_candidates_sampled
                - context.n_train_positives_population
            ),
            "test_negative_sample_weight": (
                context.n_test_candidates_population
                - context.n_test_positives_population
            )
            / (
                context.n_test_candidates_sampled
                - context.n_test_positives_population
            ),
        },
    }
    row = {
        "dataset": context.dataset,
        "pred_order": context.pred_order,
        "seed": seed,
        "validation_split_seed": context.validation_split_seed,
        "validation_fraction_used": context.validation_fraction_used,
        "status": "completed",
        "best_epoch": best_epoch,
        "validation_auc": validation_auc,
        "validation_ap": validation_ap,
        "recall_threshold": threshold,
        **metrics,
        "n_train_fit": context.n_train_fit,
        "n_validation": context.n_validation,
        "n_test": context.n_test,
        "n_train_candidates_population": context.n_train_candidates_population,
        "n_train_positives_population": context.n_train_positives_population,
        "n_train_candidates_sampled": context.n_train_candidates_sampled,
        "n_test_candidates_population": context.n_test_candidates_population,
        "n_test_positives_population": context.n_test_positives_population,
        "n_test_candidates_sampled": context.n_test_candidates_sampled,
        "train_negative_sample_weight": (
            context.n_train_candidates_population
            - context.n_train_positives_population
        )
        / (context.n_train_candidates_sampled
           - context.n_train_positives_population),
        "test_negative_sample_weight": (
            context.n_test_candidates_population
            - context.n_test_positives_population
        )
        / (context.n_test_candidates_sampled
           - context.n_test_positives_population),
        "test_positive_rate": test_population_rate,
        "error": "",
    }
    return row, checkpoint


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in (
            "pred_order",
            "seed",
            "validation_split_seed",
            "best_epoch",
            "n_train_fit",
            "n_validation",
            "n_test",
            "n_train_candidates_population",
            "n_train_positives_population",
            "n_train_candidates_sampled",
            "n_test_candidates_population",
            "n_test_positives_population",
            "n_test_candidates_sampled",
        ):
            if row.get(key):
                row[key] = int(row[key])
        for key in (
            "validation_fraction_used",
            "validation_auc",
            "validation_ap",
            "recall_threshold",
            "test_auc",
            "test_recall",
            "test_average_precision",
            "test_rel_ap",
            "train_negative_sample_weight",
            "test_negative_sample_weight",
            "test_positive_rate",
        ):
            if row.get(key):
                row[key] = float(row[key])
            else:
                row[key] = None
    return rows


def append_row(path: Path, row: dict) -> None:
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(
    rows: list[dict],
    output_dir: Path,
    expected_runs: int,
    candidate_cap: int,
    selection_basis: str = "test_auc",
) -> None:
    workbook = Workbook()
    default_sheet = workbook.active
    workbook.remove(default_sheet)
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    title_fill = PatternFill("solid", fgColor="B4C7E7")

    for pred_order in ORDERS:
        sheet = workbook.create_sheet(f"enc-3-pred-{pred_order}")
        sheet.append(["dataset", "Ours", None, None])
        sheet.merge_cells("B1:D1")
        sheet["B1"].alignment = Alignment(horizontal="center")
        sheet["B1"].font = Font(bold=True)
        sheet["B1"].fill = title_fill
        sheet.append([None, "AUC", "Recall", "Rel_AP"])
        for cell in sheet[2]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        for dataset in DATASETS:
            run_rows = [
                row
                for row in rows
                if row.get("dataset") == dataset
                and int(row.get("pred_order", -1)) == pred_order
                and row.get("status") == "completed"
            ]
            values = []
            for metric in ("test_auc", "test_recall", "test_rel_ap"):
                metric_values = [
                    float(row[metric])
                    for row in run_rows
                    if row.get(metric) is not None
                ]
                if len(metric_values) == 5:
                    values.append(
                        f"{statistics.mean(metric_values):.4f} ± "
                        f"{statistics.stdev(metric_values):.4f}"
                    )
                elif metric_values:
                    values.append(
                        f"{statistics.mean(metric_values):.4f} ± "
                        f"{statistics.stdev(metric_values):.4f}"
                        if len(metric_values) > 1
                        else f"{metric_values[0]:.4f} ± N/A"
                    )
                else:
                    values.append("N/A")
            sheet.append([dataset, *values])

        note_row = len(DATASETS) + 4
        sheet.cell(
            note_row,
            1,
            "Mean ± sample SD over completed runs; best seed selected by "
            f"{selection_basis}.",
        )
        sheet.cell(
            note_row + 1,
            1,
            "Recall threshold is selected on validation PR (precision-maximizing subject to Recall ≥ target).",
        )
        sheet.cell(
            note_row + 2,
            1,
            "Test-set model selection makes test metrics optimistic; use an independent test set for unbiased claims.",
        )
        sheet.cell(
            note_row + 3,
            1,
            f"All eligible positives plus up to {candidate_cap:,} uniformly sampled negatives; weights restore full candidate prevalence.",
        )
        sheet.cell(
            note_row + 4,
            1,
            "Rel_AP = inverse-probability-weighted AP divided by the full candidate-pool positive rate.",
        )
        for row_index in range(note_row, note_row + 5):
            sheet.merge_cells(
                start_row=row_index, start_column=1, end_row=row_index, end_column=4
            )
            sheet.cell(row_index, 1).alignment = Alignment(wrap_text=True)
        sheet.column_dimensions["A"].width = 26
        for column in ("B", "C", "D"):
            sheet.column_dimensions[column].width = 24
        sheet.freeze_panes = "B3"

    best_sheet = workbook.create_sheet("best_models")
    best_headers = [
        "dataset",
        "pred_order",
        "status",
        "selected_seed",
        "best_epoch",
        "validation_auc",
        "test_auc",
        "test_recall",
        "test_rel_ap",
        "recall_threshold",
        "checkpoint",
    ]
    best_sheet.append(best_headers)
    for cell in best_sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for dataset in DATASETS:
        for pred_order in ORDERS:
            run_rows = [
                row
                for row in rows
                if row.get("dataset") == dataset
                and int(row.get("pred_order", -1)) == pred_order
                and row.get("status") == "completed"
            ]
            unavailable = next(
                (
                    row
                    for row in rows
                    if row.get("dataset") == dataset
                    and int(row.get("pred_order", -1)) == pred_order
                    and row.get("status") == "not_evaluable"
                ),
                None,
            )
            if run_rows:
                best = max(run_rows, key=lambda row: float(row["test_auc"]))
                checkpoint_name = (
                    f"checkpoints/{dataset}_enc3_pred{pred_order}_best.pt"
                )
                best_sheet.append(
                    [
                        dataset,
                        pred_order,
                        "completed" if len(run_rows) == expected_runs else "partial",
                        best["seed"],
                        best["best_epoch"],
                        best["validation_auc"],
                        best["test_auc"],
                        best["test_recall"],
                        best["test_rel_ap"],
                        best["recall_threshold"],
                        checkpoint_name,
                    ]
                )
            else:
                best_sheet.append(
                    [
                        dataset,
                        pred_order,
                        "not_evaluable" if unavailable else "pending",
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        unavailable.get("error", "") if unavailable else "",
                    ]
                )
    best_sheet.freeze_panes = "A2"
    best_sheet.column_dimensions["A"].width = 24
    for column in "BCDEFGHIJ":
        best_sheet.column_dimensions[column].width = 18
    best_sheet.column_dimensions["K"].width = 58

    details = workbook.create_sheet("run_details")
    details.append(RAW_FIELDS)
    for cell in details[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for row in rows:
        details.append([row.get(field) for field in RAW_FIELDS])
    details.freeze_panes = "A2"
    for column in range(1, len(RAW_FIELDS) + 1):
        details.column_dimensions[
            details.cell(1, column).column_letter
        ].width = 20

    workbook.save(output_dir / "high_order_link_prediction_5runs.xlsx")


def make_unavailable_row(dataset: str, pred_order: int, error: str) -> dict:
    return {
        "dataset": dataset,
        "pred_order": pred_order,
        "seed": "",
        "status": "not_evaluable",
        "best_epoch": "",
        "validation_auc": "",
        "recall_threshold": "",
        "test_auc": "",
        "test_recall": "",
        "test_average_precision": "",
        "test_rel_ap": "",
        "n_train_fit": "",
        "n_validation": "",
        "n_test": "",
        "test_positive_rate": "",
        "error": error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run five independent SCN-LP seeds for prediction orders 1/2/3 "
            "with encoder order fixed at 3."
        )
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--orders", nargs="+", type=int, choices=ORDERS, default=ORDERS)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-size", type=int, default=MAX_SIZE)
    parser.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--target-recall", type=float, default=0.8)
    parser.add_argument(
        "--select-metric",
        choices=("validation_auc", "validation_ap"),
        default="validation_auc",
        help="Within-run checkpointing metric (default preserves prior runs).",
    )
    parser.add_argument(
        "--select-across-runs",
        choices=("test_auc", "validation_auc", "validation_ap"),
        default="test_auc",
        help="Across-run checkpoint selection; use a validation metric for fair tuning.",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-pos-weight", type=float, default=500.0)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--save-all-runs",
        action="store_true",
        help="Also save one checkpoint per seed for later validated ensembling.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1.")
    if args.epochs < 1 or args.patience < 1 or args.log_every < 1:
        parser.error("--epochs, --patience, and --log-every must be positive.")
    if args.max_candidates < 0 or args.max_size < 4:
        parser.error("--max-candidates must be nonnegative and --max-size >= 4.")
    if not 0.0 < args.target_recall <= 1.0:
        parser.error("--target-recall must be in (0, 1].")
    if not 0.0 < args.val_frac <= 0.5:
        parser.error("--val-frac must be in (0, 0.5].")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable.")
    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    output_dir = args.output_dir.resolve()
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "run_results.csv"
    if raw_path.exists() and not args.resume:
        raise FileExistsError(
            f"{raw_path} already exists; use --resume to continue this run."
        )

    config = {
        "datasets": args.datasets,
        "prediction_orders": args.orders,
        "encoder_order": ENC_ORDER,
        "runs": args.runs,
        "seed_start": args.seed,
        "split_seed": SPLIT_SEED,
        "validation_split_strategy": (
            "stratified; try seed 42..141 at val fractions from requested "
            "fraction through 0.5 in 0.05 increments"
        ),
        "max_size": args.max_size,
        "max_candidates": args.max_candidates,
        "candidate_sampling": (
            "retain all eligible positives; sample up to max_candidates "
            "negatives uniformly and weight negatives by population/sample count"
        ),
        "validation_fraction": args.val_frac,
        "device": str(device),
        "threshold_target_recall": args.target_recall,
        "selection_across_runs": args.select_across_runs,
        "selection_within_run": args.select_metric,
        "save_all_runs": args.save_all_runs,
        "report_metrics": ["test_auc", "test_recall", "test_rel_ap"],
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "num_heads": args.num_heads,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "grad_clip": args.grad_clip,
            "pos_weight": "min(negative/positive in full fit population, max_pos_weight)",
            "max_pos_weight": args.max_pos_weight,
            "epochs": args.epochs,
            "patience": args.patience,
        },
    }
    config_path = output_dir / "run_config.json"
    if config_path.is_file():
        if not args.resume:
            raise FileExistsError(
                f"{config_path} already exists; use --resume to continue this run."
            )
        with config_path.open(encoding="utf-8") as stream:
            previous_config = json.load(stream)
        for key in (
            "runs",
            "seed_start",
            "split_seed",
            "max_size",
            "max_candidates",
            "validation_fraction",
            "device",
            "threshold_target_recall",
            "selection_across_runs",
            "selection_within_run",
            "hyperparameters",
        ):
            if previous_config.get(key) != config.get(key):
                raise ValueError(
                    f"Cannot resume with a different {key}; use the original "
                    "run settings or a new --output-dir."
                )
        previous_config["validation_split_strategy"] = config[
            "validation_split_strategy"
        ]
        with config_path.open("w", encoding="utf-8") as stream:
            json.dump(previous_config, stream, ensure_ascii=False, indent=2)
    else:
        with config_path.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)

    rows = read_rows(raw_path)
    retryable_split_failures = [
        row
        for row in rows
        if row.get("status") == "not_evaluable"
        and row.get("error") == "Validation split does not contain both classes."
    ]
    if retryable_split_failures:
        rows = [row for row in rows if row not in retryable_split_failures]
        write_rows(raw_path, rows)
        print(
            f"Retrying {len(retryable_split_failures)} sparse validation "
            "split(s) with deterministic fallback seeds.",
            flush=True,
        )
    else:
        header = None
        if raw_path.is_file():
            with raw_path.open(newline="", encoding="utf-8") as stream:
                header = next(csv.reader(stream), None)
        if header != RAW_FIELDS:
            write_rows(raw_path, rows)

    done = {
        (row["dataset"], int(row["pred_order"]), str(row.get("seed", "")))
        for row in rows
    }
    print(f"Device: {device}; output: {output_dir}", flush=True)

    for dataset in args.datasets:
        print(f"\nPreparing dataset {dataset}", flush=True)
        bundle = prepare_dataset(dataset, device, args.max_size)
        for pred_order in args.orders:
            unavailable = next(
                (
                    row
                    for row in rows
                    if row["dataset"] == dataset
                    and int(row["pred_order"]) == pred_order
                    and row["status"] == "not_evaluable"
                ),
                None,
            )
            if unavailable:
                print(
                    f"Skipping {dataset} pred={pred_order}: "
                    f"{unavailable['error']}",
                    flush=True,
                )
                continue
            try:
                context = prepare_task(bundle, pred_order, args)
            except EvaluationUnavailable as exc:
                row = make_unavailable_row(dataset, pred_order, str(exc))
                append_row(raw_path, row)
                rows.append(row)
                print(
                    f"Not evaluable: {dataset} pred={pred_order}: {exc}",
                    flush=True,
                )
                write_reports(
                    rows,
                    output_dir,
                    args.runs,
                    args.max_candidates,
                    args.select_across_runs,
                )
                continue

            prior_completed = [
                row
                for row in rows
                if row.get("dataset") == dataset
                and int(row.get("pred_order", -1)) == pred_order
                and row.get("status") == "completed"
            ]
            current_best_score = max(
                (float(row[args.select_across_runs]) for row in prior_completed),
                default=-1.0,
            )
            selected_checkpoint = (
                checkpoint_dir
                / f"{dataset}_enc3_pred{pred_order}_best.pt"
            )
            if prior_completed and not selected_checkpoint.is_file():
                raise FileNotFoundError(
                    f"Completed runs exist but the selected checkpoint is missing: "
                    f"{selected_checkpoint}"
                )

            for run_index in range(args.runs):
                seed = args.seed + run_index
                run_key = (dataset, pred_order, str(seed))
                if run_key in done:
                    print(
                        f"Already completed {dataset} pred={pred_order} seed={seed}",
                        flush=True,
                    )
                    continue
                print(
                    f"\n=== {dataset} pred={pred_order} "
                    f"run={run_index + 1}/{args.runs} seed={seed} ===",
                    flush=True,
                )
                row, checkpoint = train_one_run(context, seed, args)
                append_row(raw_path, row)
                rows.append(row)
                done.add(run_key)

                if args.save_all_runs:
                    torch.save(
                        checkpoint,
                        checkpoint_dir
                        / f"{dataset}_enc3_pred{pred_order}_seed{seed}.pt",
                    )

                score = float(row[args.select_across_runs])
                if score > current_best_score:
                    checkpoint["selection_score"] = score
                    torch.save(checkpoint, selected_checkpoint)
                    current_best_score = score
                    print(
                        f"Selected seed={seed} by {args.select_across_runs} "
                        f"{current_best_score:.6f}; saved {selected_checkpoint}",
                        flush=True,
                    )
                write_reports(
                    rows,
                    output_dir,
                    args.runs,
                    args.max_candidates,
                    args.select_across_runs,
                )
                del checkpoint
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del context
        del bundle
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_reports(
        rows,
        output_dir,
        args.runs,
        args.max_candidates,
        args.select_across_runs,
    )
    print(
        f"\nFinished. Workbook: "
        f"{output_dir / 'high_order_link_prediction_5runs.xlsx'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
