"""Gera docs/figuras/animacoes/als_exemplo.gif: o ALS explícito aprendendo no exemplo do relatório.

Exemplo de 3 pessoas × 4 filmes (Ana, Bruno, Carla × Matrix, Toy Story, Shrek, Nemo), k = 2,
λ = 0,05 e vieses com regularização 1, os mesmos números da seção do ALS em
notebooks/relatorio_final.ipynb. Cada iteração aparece em dois quadros, um por meio passo:
"fixa os filmes, resolve as pessoas" e "fixa as pessoas, resolve os filmes".

Uso: python scripts/gif_als_exemplo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from netflix.modelos import Vieses  # noqa: E402

PESSOAS = ["Ana", "Bruno", "Carla"]
FILMES = ["Matrix", "Toy Story", "Shrek", "Nemo"]
R = np.array([[5, 1, 0, 0], [5, 1, 2, 0], [1, 5, 5, 4]], dtype=float)    # 0 = não avaliou
ITERACOES, REG, SEMENTE = 10, 0.05, 42


def treinar():
    """ALS explícito no exemplo, guardando P e Q depois de cada meio passo."""
    M = R > 0
    u, i = np.nonzero(M)
    v = Vieses(reg_filme=1, reg_usuario=1).ajustar(pd.DataFrame({"u": u, "i": i, "nota": R[u, i]}), 3, 4)
    E = np.where(M, R - (v.mu + v.b_u[:, None] + v.b_i[None, :]), 0)    # resíduos das notas observadas
    rng = np.random.default_rng(SEMENTE)
    P, Q = rng.normal(0, 0.01, (3, 2)), rng.normal(0, 0.01, (4, 2))
    estados = [(P.copy(), Q.copy(), "início: vetores aleatórios perto de zero", 0)]
    for it in range(1, ITERACOES + 1):
        for a in range(3):                                   # fixa Q, resolve cada pessoa
            F = Q[M[a]]
            P[a] = np.linalg.solve(F.T @ F + REG * M[a].sum() * np.eye(2), F.T @ E[a, M[a]])
        estados.append((P.copy(), Q.copy(), "fixa os filmes, resolve as pessoas", it))
        for b in range(4):                                   # fixa P, resolve cada filme
            F = P[M[:, b]]
            Q[b] = np.linalg.solve(F.T @ F + REG * M[:, b].sum() * np.eye(2), F.T @ E[M[:, b], b])
        estados.append((P.copy(), Q.copy(), "fixa as pessoas, resolve os filmes", it))
    rmse = [float(np.sqrt(np.mean((E[M] - (p @ q.T)[M]) ** 2))) for p, q, _, _ in estados]
    return v, estados, rmse


def quadro(v, estados, rmse, n):
    P, Q, legenda, it = estados[n]
    fig = plt.figure(figsize=(9.6, 5.12), dpi=100)
    fig.text(0.03, 0.93, f"ALS explícito aprendendo: iteração {it} de {ITERACOES}  ·  exemplo 3 × 4",
             fontsize=13, weight="bold")
    fig.text(0.03, 0.875, f"k = 2 fatores, λ = {REG:g}. Agora: {legenda}", fontsize=9, color="0.3")

    ax = fig.add_axes([0.075, 0.1, 0.47, 0.68])
    lim = 1.25 * max(1.0, np.abs(np.vstack([p for p, _, _, _ in estados] + [q for _, q, _, _ in estados])).max())
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="fator 1", ylabel="fator 2")
    ax.axhline(0, color="0.85", lw=0.8)
    ax.axvline(0, color="0.85", lw=0.8)
    for (x, y), nome in zip(Q, FILMES):
        ax.scatter(x, y, s=70, marker="s", color="tab:orange", zorder=3)
        ax.annotate(nome, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=9, color="tab:orange")
    for (x, y), nome in zip(P, PESSOAS):
        ax.scatter(x, y, s=70, color="tab:blue", zorder=3)
        ax.annotate(nome, (x, y), xytext=(5, -12), textcoords="offset points", fontsize=9, color="tab:blue")
    ax.set_title("pessoas (●) e filmes (■) no espaço dos fatores", fontsize=9, loc="left")

    ax2 = fig.add_axes([0.63, 0.5, 0.33, 0.28])
    ax2.plot(range(n + 1), rmse[:n + 1], "o-", ms=3, color="tab:blue")
    ax2.set(xlim=(-0.5, len(rmse) - 0.5), ylim=(0, max(rmse) * 1.1), xlabel="meio passo")
    ax2.set_title("RMSE dos resíduos (notas observadas)", fontsize=9, loc="left")
    ax2.text(0.97, 0.85, f"{rmse[n]:.3f}", transform=ax2.transAxes, ha="right", color="tab:blue", weight="bold")
    ax2.grid(alpha=0.3)

    base = v.mu + v.b_u[0] + v.b_i[2]
    rank = v.b_i + P[0] @ Q.T                                # μ + b_u não muda a ordem
    ordem = [j for j in np.argsort(-rank) if R[0, j] == 0]
    fig.text(0.63, 0.33, "Nota prevista da Ana para Shrek", fontsize=10)
    ajuste = float(P[0] @ Q[2])
    parcela = 0.0 if abs(ajuste) < 0.005 else ajuste         # só na exibição: evita "-0.00"
    fig.text(0.63, 0.27, f"{base + ajuste:.2f} ≈ {base:.2f} (vieses) {parcela:+.2f} (fatores)", fontsize=10,
             weight="bold")
    fig.text(0.63, 0.18, "Ranking da Ana: " + " → ".join(FILMES[j] for j in ordem), fontsize=10)
    fig.text(0.63, 0.1, "Bruno parece a Ana (ama Matrix, não gosta de\nToy Story) e deu a Shrek menos que o esperado.",
             fontsize=8, color="0.35")
    fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    return img


def main():
    v, estados, rmse = treinar()
    quadros = [quadro(v, estados, rmse, n) for n in range(len(estados))]
    destino = RAIZ / "docs" / "figuras" / "animacoes" / "als_exemplo.gif"
    duracoes = [1200] + [600] * (len(quadros) - 2) + [2500]
    quadros[0].save(destino, save_all=True, append_images=quadros[1:], duration=duracoes, loop=0, optimize=True)
    print(f"{destino.relative_to(RAIZ)}: {len(quadros)} quadros, RMSE {rmse[0]:.3f} → {rmse[-1]:.3f}")


if __name__ == "__main__":
    main()
