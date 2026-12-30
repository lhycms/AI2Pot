# SPDX-License-Identifier: LGPL-3.0-only
"""Compile rotation-invariant density products into the shared MTP table ABI."""
from itertools import combinations_with_replacement
from math import factorial, prod

import torch


def evo_tables(level, basis="legendre"):
    if level not in (18, 20):
        raise ValueError("Evo TT supports mtp_level 18 and 20")
    if basis != "legendre" and (level != 20 or basis not in ("paired", "hybrid")):
        raise ValueError("Evo basis must be 'legendre' or (level 20 only) 'paired' / 'hybrid'")
    # Unlike level-weighted truncation, retain angular correlations between
    # all radial channels, including those with high radial indices.
    ranks = (3, 3, 3, 3, 2) if level == 18 else (4, 4, 3, 3, 3)
    basic, products, mapping = [], [], []
    blocks = {}
    for mu, rank in enumerate(ranks):
        for order in range(rank + 1):
            blocks[mu, order] = {}
            for axes in combinations_with_replacement(range(3), order):
                powers = tuple(axes.count(i) for i in range(3))
                blocks[mu, order][powers] = len(basic)
                basic.append((mu, *powers))
    count = len(basic)

    def contract(terms, *, scalar=True):
        nonlocal count
        products.extend((a, b, weight, count) for a, b, weight in terms)
        if scalar:
            mapping.append(count)
        count += 1
        return count - 1

    def multiply(a, b):
        return contract([(a, b, 1)])

    rho = [blocks[i, 0][0, 0, 0] for i in range(len(ranks))]
    mapping.extend(rho)
    # Integer multiples of Legendre polynomials remove lower-rank traces.
    legendre = ((1,), (0, 1), (-1, 0, 3), (0, -3, 0, 5), (3, 0, -30, 0, 35))
    pairs = {}
    for i, j in combinations_with_replacement(range(len(ranks)), 2):
        for order in range(min(ranks[i], ranks[j]) + 1):
            pair = contract((idx, blocks[j, k][p],
                             c * (factorial(k) // prod(map(factorial, p))))
                            for k, c in enumerate(legendre[order]) if c
                            for p, idx in blocks[i, k].items())
            pairs[i, j, order] = pair
            for k in range(j if not order else 0, len(rho)):
                multiply(pair, rho[k])
            if order and (level == 20 or i == j):
                multiply(pair, pair)
    if basis in ("paired", "hybrid"):
        # Correlate two neighbour pairs, either across angular orders on
        # the same radial channels or at one order with a shared channel.
        for i, j in combinations_with_replacement(range(len(ranks)), 2):
            for a, b in ((1, 2), (1, 3), (2, 3)):
                multiply(pairs[i, j, a], pairs[i, j, b])
        for j in range(len(ranks)):
            for i, k in combinations_with_replacement(range(len(ranks)), 2):
                if i != k:
                    for order in (1, 2):
                        multiply(pairs[min(i, j), max(i, j), order],
                                 pairs[min(j, k), max(j, k), order])
    if basis == "hybrid":
        # v_i^T (3 M_j - rho_j I) v_k, symmetric in i and k. The internal
        # vector components are not rotationally invariant by themselves.
        unit = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        vectors = [[blocks[i, 1][a] for a in unit] for i in range(len(ranks))]
        for j in range(len(ranks)):
            for i, left in enumerate(vectors):
                inner = []
                for a in unit:
                    terms = [(blocks[j, 2][tuple(x+y for x, y in zip(a, b))], v, 3)
                             for b, v in zip(unit, left)]
                    terms.append((rho[j], blocks[i, 1][a], -1))
                    inner.append(contract(terms, scalar=False))
                for right in vectors[i:]:
                    contract((a, b, 1) for a, b in zip(inner, right))
    # Balanced chains reduce graph depth. Degree 10/12 admits 11/13 bodies
    # counting the centre; repeated neighbour indices are allowed.
    for i in range(len(rho)):
        square = pairs[i, i, 0]
        fourth = multiply(square, square)
        sixth = multiply(fourth, square)
        multiply(fourth, fourth)
        multiply(sixth, fourth if level == 18 else sixth)

    return tuple(torch.tensor(x, dtype=torch.int32)
                 for x in (count, basic, products, mapping, len(ranks)))
