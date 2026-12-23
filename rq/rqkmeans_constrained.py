#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用平衡聚类约束的 RQ-KMeans
===============================================
通过 k-means-constrained 控制各簇的大小，使其保持均衡
"""

import os
import numpy as np
import polars as pl
import time
import argparse
import json
from collections import defaultdict

try:
    from k_means_constrained import KMeansConstrained
    HAS_CONSTRAINED = True
except ImportError:
    HAS_CONSTRAINED = False
    print("Warning: k-means-constrained not available")
    print("Install with: pip install k-means-constrained")


def balanced_kmeans_level_constrained(X, K, max_iter=100, tol=1e-7, random_state=None, verbose=False):
    """使用 k-means-constrained 实现的平衡 K-means"""
    start_time = time.time()
    n, d = X.shape
    X = X.astype(np.float32, copy=False)

    # 计算每个簇允许的最小和最大样本数
    min_size = max(1, n // K - 1)  # 允许簇的大小略有差异
    max_size = n // K + 1

    if verbose:
        print(f"    Starting constrained K-means with K={K}, n={n}, d={d}")
        print(f"    Cluster size constraints: [{min_size}, {max_size}]")

    # 使用 k-means-constrained 进行聚类
    kmeans = KMeansConstrained(
        n_clusters=K,
        size_min=min_size,
        size_max=max_size,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        n_init=3,
        verbose=verbose,
        n_jobs=16
    )

    # 训练并获取聚类标签
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_

    print(f"[Time] balanced_kmeans_level_constrained (K={K}): {time.time() - start_time:.2f}s")

    if verbose:
        # 检查簇大小的分布
        unique, counts = np.unique(labels, return_counts=True)
        print(f"    Cluster sizes: min={counts.min()}, max={counts.max()}, mean={counts.mean():.1f}")

    return labels, centroids


def residual_kmeans_constrained(X, K, L, max_iter=300, tol=1e-4, random_state=None, verbose=False):
    """
    使用平衡聚类约束的残差 K-means

    Args:
        X: 输入数据，形状为 (N, d)
        K: 每层的簇数，可为整数或整数列表
        L: 量化层数
        max_iter: K-means 的最大迭代次数
        tol: 收敛容差
        random_state: 随机种子
        verbose: 是否打印详细信息

    Returns:
        codes_all: 各层的整数编码，形状为 (L, N)
        codebooks: 包含 L 个码本的列表，每个码本的形状为 (K, d)
        recon: 重建数据，形状为 (N, d)
    """
    total_start = time.time()
    n, d = X.shape
    Ks = ([K] * L) if isinstance(K, int) else list(K)
    assert len(Ks) == L

    X = X.astype(np.float32, copy=False)
    R = X.copy()
    codes_all = np.empty((L, n), dtype=np.int32)
    codebooks = []

    for l in range(L):
        level_start = time.time()
        k_l = Ks[l]
        if verbose:
            mse_before = np.mean(R ** 2)
            print(f"\n=== Level {l+1}/{L} | K={k_l} ===")
            print(f"  Residual MSE before clustering: {mse_before:.6f}")

        # 为当前层生成随机种子
        seed_l = None if random_state is None else int(np.random.RandomState(random_state + l).randint(0, 2**31 - 1))

        codes_l, C_l = balanced_kmeans_level_constrained(
            R, k_l, max_iter=max_iter, tol=tol, random_state=seed_l, verbose=verbose
        )

        codes_all[l] = codes_l
        codebooks.append(C_l)

        # 从残差中减去已重建的部分
        R -= C_l[codes_l]

        print(f"[Time] Level {l+1}: {time.time() - level_start:.2f}s")
        if verbose:
            mse_after = np.mean(R ** 2)
            print(f"  Residual MSE after Level {l+1}: {mse_after:.6f}")

    recon = X - R
    print(f"[Time] residual_kmeans_constrained total: {time.time() - total_start:.2f}s")

    if verbose:
        total_mse = np.mean((X - recon) ** 2)
        print(f"\nFinal reconstruction MSE: {total_mse:.6f}")

    return codes_all, codebooks, recon


def deal_with_deduplicate(df):
    """追加行索引以区分重复编码"""
    df_with_index = df.with_row_index()

    result_df = df_with_index.with_columns(
        pl.when(pl.len().over("codes") > 1)
        .then(
            pl.col("codes").list.concat(
                pl.col("index").rank(method="ordinal").over("codes").cast(pl.Int64)
            )
        )
        .otherwise(pl.col("codes"))
        .alias("codes")
    ).drop("index")

    return result_df


def analyze_codes(codes, title="", verbose=True):
    """分析编码分布和碰撞率"""
    N, M = codes.shape
    if verbose:
        if title:
            print(f"\n{title}")
        print(f"  Total items: {N}")
        for l in range(M):
            unique_count = len(np.unique(codes[:, l]))
            print(f"  Level {l+1}: unique codes = {unique_count}")

        # 检查碰撞率
        combos = len(set(map(tuple, codes)))
        collision_rate = 1 - combos / N
        print(f"  Unique full-paths: {combos}")
        print(f"  Collision rate: {collision_rate:.4f}")
    return


def parse_args():
    parser = argparse.ArgumentParser(description="Constrained RQ-KMeans clustering")
    parser.add_argument('--root', type=str, default="./data/Amazon", help="Root directory for data")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., Industrial_and_Scientific)")
    parser.add_argument("--k", type=int, default=256, help="Number of clusters per level")
    parser.add_argument("--l", type=int, default=4, help="Number of levels")
    parser.add_argument("--max_iter", type=int, default=100, help="Maximum number of iterations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose", action="store_true", help="Print detailed information")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 检查 k-means-constrained 是否可用
    if not HAS_CONSTRAINED:
        print("Error: k-means-constrained is required but not installed")
        print("Install with: pip install k-means-constrained")
        exit(1)

    # 加载数据
    print("=" * 60)
    print(f"RQ-KMeans Constrained Training")
    print("=" * 60)

    t0 = time.time()
    print("root: ", args.root)
    print("dataset: ", args.dataset)
    data_path = os.path.join(args.root, args.dataset + '.emb-qwen-td.npy')

    if not os.path.exists(data_path):
        print(f"Error: Data file not found: {data_path}")
        exit(1)

    embeddings = np.load(data_path).astype(np.float32)
    print(f"Loaded embeddings from: {data_path}")
    print(f"Shape: {embeddings.shape}")
    print(f"[Time: {time.time()-t0:.2f}s]\n")

    K_values = [args.k] * args.l

    # 执行残差 K-means
    t1 = time.time()
    codes_all, codebooks, recon = residual_kmeans_constrained(
        embeddings, K=K_values, L=args.l, random_state=args.seed,
        verbose=args.verbose, max_iter=args.max_iter
    )
    print(f"\n[Time] Total training time: {time.time()-t1:.2f}s")

    # 分析编码
    analyze_codes(codes_all.T, title="Code Statistics:", verbose=True)

    # 保存码本
    output_dir = args.root
    os.makedirs(output_dir, exist_ok=True)

    t2 = time.time()
    codebook_path = os.path.join(output_dir, f'{args.dataset}.codebooks_constrained.npz')
    np.savez_compressed(codebook_path,
                       **{f'codebook_{i}': cb for i, cb in enumerate(codebooks)})
    print(f"\n[Time] Saved codebooks: {time.time()-t2:.2f}s")
    print(f"Codebooks saved to: {codebook_path}")

    # 准备编码，按词元格式将编号加 1
    codes_plus_one = codes_all.T + 1
    codes_df = pl.DataFrame({'codes': [list(c) for c in codes_plus_one]})

    # 去重
    t4 = time.time()
    codes_dedup = deal_with_deduplicate(codes_df)
    print(f"[Time] Deduplication: {time.time()-t4:.2f}s")

    # 保存去重前的原始编码
    codes_path = os.path.join(output_dir, f'{args.dataset}.codes_constrained.npy')
    np.save(codes_path, codes_all.T)
    print(f"Codes saved to: {codes_path}")

    # 生成 JSON 索引
    t5 = time.time()
    codes_json = {}
    for id, row in enumerate(codes_dedup.iter_rows(named=True)):
        codes_ = []
        for i, code in enumerate(row['codes']):
            codes_.append(f'<{chr(97+i)}_{code}>')
        codes_json[str(id)] = codes_

    # 保存 JSON 索引
    json_path = os.path.join(output_dir, f'{args.dataset}.index.json')
    with open(json_path, 'w') as f:
        json.dump(codes_json, f, indent=2)
    print(f"[Time] JSON index generation: {time.time()-t5:.2f}s")
    print(f"JSON index saved to: {json_path}")

    # 打印最终统计信息
    print("\n" + "=" * 60)
    print("Final Statistics:")
    print("=" * 60)
    print(f"- Original data shape: {embeddings.shape}")
    print(f"- Number of levels: {args.l}")
    print(f"- K values per level: {K_values}")
    print(f"- Final reconstruction error (MSE): {np.mean((embeddings - recon) ** 2):.6f}")

    # 去重统计
    codes_str = codes_df.with_columns(
        pl.col("codes").map_elements(lambda x: ','.join(map(str, x)), return_dtype=pl.Utf8).alias("codes_str")
    )
    duplicates = (codes_str
                  .group_by("codes_str")
                  .count()
                  .filter(pl.col("count") > 1)
                  .sort("count", descending=True))

    if len(duplicates) > 0:
        print(f"\nDeduplication Statistics:")
        print(f"- Number of duplicate groups: {len(duplicates)}")
        print(f"- Total duplicates: {duplicates['count'].sum() - len(duplicates)}")
        print(f"- Largest duplicate group size: {duplicates['count'].max()}")
    else:
        print("\nNo duplicates found!")

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
