import math
import random
import sys

import matplotlib.pyplot as plt
import numpy as np


def plot_metrics_vs_params(metrics_data, filename_prefix="metrics_plot"):
    metrics_data = sorted(metrics_data, key=lambda d: (d["p"], d["q"]))

    labels = [f"ARX({d['p']},{d['q']})" for d in metrics_data]
    x_pos = np.arange(len(labels))

    R2_mnk = [d["R2_mnk"] for d in metrics_data]
    R2_rmnk = [d["R2_rmnk"] for d in metrics_data]
    S_mnk = [d["S_mnk"] for d in metrics_data]
    S_rmnk = [d["S_rmnk"] for d in metrics_data]
    AIC_mnk = [d["AIC_mnk"] for d in metrics_data]
    AIC_rmnk = [d["AIC_rmnk"] for d in metrics_data]

    def setup_subplot(ax, title, ylabel, y_data_list):
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Модель ARX(p,q)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.grid(True, alpha=0.3, linestyle="--")

        flat_data = [val for sublist in y_data_list for val in sublist]
        if max(flat_data) - min(flat_data) < 1e-10:
            ax.set_ylim(min(flat_data) - 1e-5, max(flat_data) + 1e-5)

    fig_r2, (ax_r2_mnk, ax_r2_rmnk) = plt.subplots(1, 2, figsize=(14, 5))
    fig_r2.suptitle("Коефіцієнт детермінації R²", fontsize=14, fontweight="bold")

    ax_r2_mnk.plot(x_pos, R2_mnk, marker="o", color="#1f77b4", linewidth=2)
    setup_subplot(ax_r2_mnk, "МНК", "R²", [R2_mnk])

    ax_r2_rmnk.plot(x_pos, R2_rmnk, marker="s", color="#ff7f0e", linewidth=2)
    setup_subplot(ax_r2_rmnk, "РМНК", "R²", [R2_rmnk])

    fig_r2.tight_layout()
    fig_r2.savefig(f"{filename_prefix}_R2.png", dpi=150, bbox_inches="tight")

    fig_s, (ax_s_mnk, ax_s_rmnk) = plt.subplots(1, 2, figsize=(14, 5))
    fig_s.suptitle("Сума квадратів похибок S", fontsize=14, fontweight="bold")

    ax_s_mnk.plot(x_pos, S_mnk, marker="o", color="#1f77b4", linewidth=2)
    setup_subplot(ax_s_mnk, "МНК", "S", [S_mnk])
    if min(S_mnk) > 0 and max(S_mnk) / min(S_mnk) > 100:
        ax_s_mnk.set_yscale("log")

    ax_s_rmnk.plot(x_pos, S_rmnk, marker="s", color="#ff7f0e", linewidth=2)
    setup_subplot(ax_s_rmnk, "РМНК", "S", [S_rmnk])
    if min(S_rmnk) > 0 and max(S_rmnk) / min(S_rmnk) > 100:
        ax_s_rmnk.set_yscale("log")

    fig_s.tight_layout()
    fig_s.savefig(f"{filename_prefix}_S.png", dpi=150, bbox_inches="tight")

    fig_aic, (ax_aic_mnk, ax_aic_rmnk) = plt.subplots(1, 2, figsize=(14, 5))
    fig_aic.suptitle("Критерій Акайке AIC", fontsize=14, fontweight="bold")

    ax_aic_mnk.plot(x_pos, AIC_mnk, marker="o", color="#1f77b4", linewidth=2)
    setup_subplot(ax_aic_mnk, "МНК", "AIC", [AIC_mnk])

    ax_aic_rmnk.plot(x_pos, AIC_rmnk, marker="s", color="#ff7f0e", linewidth=2)
    setup_subplot(ax_aic_rmnk, "РМНК", "AIC", [AIC_rmnk])

    fig_aic.tight_layout()
    fig_aic.savefig(f"{filename_prefix}_AIC.png", dpi=150, bbox_inches="tight")

    print("\nГрафіки метрик збережено:")
    print(f"  {filename_prefix}_R2.png")
    print(f"  {filename_prefix}_S.png")
    print(f"  {filename_prefix}_AIC.png")

    plt.show()
    return fig_r2, fig_s, fig_aic


def plot_estimation_process(
    history_mnk,
    history_rmnk,
    true_theta=None,
    p=None,
    q=None,
    filename=None,
    show=True,
):
    n = len(history_mnk[0]) if history_mnk else len(history_rmnk[0])

    if p is None or q is None:
        if true_theta is not None:
            total = len(true_theta)
            p = total - 1
            q = 0
        else:
            p = n - 1
            q = 0

    names = ["a0"]
    for i in range(1, p + 1):
        names.append(f"a{i}")
    for j in range(1, q + 1):
        names.append(f"b{j}")

    H_mnk = np.array(history_mnk, dtype=float)
    H_rmnk = np.array(history_rmnk, dtype=float)
    N = H_mnk.shape[0]

    if true_theta is not None:
        true_theta = list(true_theta)
        if len(true_theta) < n:
            true_theta += [0.0] * (n - len(true_theta))

    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = np.array(axes).flatten()

    t = np.arange(N)

    for i in range(n):
        ax = axes[i]

        if true_theta is not None:
            ax.axhline(
                true_theta[i],
                color="green",
                linestyle="--",
                linewidth=1.5,
                label="Реальне",
            )

        ax.plot(
            t,
            H_mnk[:, i],
            color="blue",
            linewidth=1.2,
            label="МНК (кумулятивний)",
        )

        ax.plot(t, H_rmnk[:, i], color="red", linewidth=1.2, label="РМНК")

        ax.set_title(f"Коефіцієнт {names[i]}")
        ax.set_xlabel("Дискретний час k")
        ax.set_ylabel("Значення")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        if true_theta is not None:
            lo = min(
                true_theta[i],
                float(np.nanmin(H_mnk[:, i])),
                float(np.nanmin(H_rmnk[:, i])),
            )
            hi = max(
                true_theta[i],
                float(np.nanmax(H_mnk[:, i])),
                float(np.nanmax(H_rmnk[:, i])),
            )
            margin = 0.15 * (hi - lo + 1e-9)
            ax.set_ylim(lo - margin, hi + margin)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"Перехідний процес оцінювання коефіцієнтів моделі ARX({p},{q})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if filename:
        fig.savefig(filename, dpi=150, bbox_inches="tight")
        print(f"Графік збережено: {filename}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def generate_noise(n):
    return [random.gauss(0.0, 1.0) for _ in range(n)]


def generate_arx(N, p, q, a, b, v=None):
    y = [0.0] * N
    if v is None:
        v = generate_noise(N)

    for k in range(N):
        val = a[0] + v[k]
        for i in range(1, p + 1):
            if k - i >= 0:
                val += a[i] * y[k - i]
        for j in range(1, q + 1):
            if k - j >= 0:
                val += b[j - 1] * v[k - j]
        y[k] = val

    return y, v


def load_data(filename):
    data = []
    with open(filename, "r") as fin:
        for line in fin:
            for token in line.split():
                try:
                    data.append(float(token))
                except ValueError:
                    pass
    return data


def transpose(A):
    n = len(A)
    m = len(A[0])
    At = [[0.0] * n for _ in range(m)]
    for i in range(n):
        for j in range(m):
            At[j][i] = A[i][j]
    return At


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    p = len(B)
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for k in range(p):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


def mat_vec_mul(A, x):
    n = len(A)
    m = len(A[0])
    b = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(m):
            s += A[i][j] * x[j]
        b[i] = s
    return b


def inverse(A):
    n = len(A)
    A = [row[:] for row in A]
    I = [[0.0] * n for _ in range(n)]
    for i in range(n):
        I[i][i] = 1.0

    for i in range(n):
        pivot_row = max(range(i, n), key=lambda r: abs(A[r][i]))
        if abs(A[pivot_row][i]) < 1e-12:
            raise RuntimeError("Matrix is singular!")
        if pivot_row != i:
            A[i], A[pivot_row] = A[pivot_row], A[i]
            I[i], I[pivot_row] = I[pivot_row], I[i]

        diag = A[i][i]
        for j in range(n):
            A[i][j] /= diag
            I[i][j] /= diag

        for k in range(n):
            if k == i:
                continue
            factor = A[k][i]
            for j in range(n):
                A[k][j] -= factor * A[i][j]
                I[k][j] -= factor * I[i][j]

    return I


def build_X(y, v, p, q):
    N = len(y)
    cols = p + q + 1
    X = [[0.0] * cols for _ in range(N)]

    for k in range(N):
        X[k][0] = 1.0
        col = 1
        for i in range(1, p + 1):
            X[k][col] = y[k - i] if k - i >= 0 else 0.0
            col += 1
        for j in range(1, q + 1):
            X[k][col] = v[k - j] if k - j >= 0 else 0.0
            col += 1

    return X


def mnk(X, y):
    Xt = transpose(X)
    XtX = mat_mul(Xt, X)
    XtX_inv = inverse(XtX)
    XtX_inv_Xt = mat_mul(XtX_inv, Xt)
    return mat_vec_mul(XtX_inv_Xt, y)


def cumulative_mnk(X, y, step=1):
    N = len(X)
    n = len(X[0])
    history = []
    last_theta = [float("nan")] * n

    for k in range(N):
        if k >= n - 1 and k % step == 0:
            Xk = [X[i][:] for i in range(k + 1)]
            yk = [y[i] for i in range(k + 1)]
            try:
                last_theta = mnk(Xk, yk)
            except RuntimeError:
                pass
        history.append(last_theta[:])

    return history


def recursive_least_squares_history(X, y, beta):
    n = len(X[0])
    theta = [0.0] * n
    P = [[0.0] * n for _ in range(n)]
    for i in range(n):
        P[i][i] = beta

    history = []
    for k in range(len(X)):
        phi = X[k]
        yk = y[k]

        Pphi = [0.0] * n
        for i in range(n):
            for j in range(n):
                Pphi[i] += P[i][j] * phi[j]

        denom = 1.0
        for i in range(n):
            denom += phi[i] * Pphi[i]

        K = [Pphi[i] / denom for i in range(n)]

        err = yk
        for i in range(n):
            err -= phi[i] * theta[i]

        for i in range(n):
            theta[i] += K[i] * err

        for i in range(n):
            for j in range(n):
                P[i][j] -= K[i] * Pphi[j]

        history.append(theta[:])

    return history


def calc_S(X, y, theta):
    S = 0.0
    for i in range(len(X)):
        pred = 0.0
        for j in range(len(X[0])):
            pred += X[i][j] * theta[j]
        e = y[i] - pred
        S += e * e
    return S


def calc_R2(X, y, theta):
    mean_y = sum(y) / len(y)

    SS_tot = 0.0
    SS_res = 0.0
    for i in range(len(y)):
        pred = 0.0
        for j in range(len(X[0])):
            pred += X[i][j] * theta[j]
        SS_res += (y[i] - pred) ** 2
        SS_tot += (y[i] - mean_y) ** 2
    return 1.0 - SS_res / SS_tot


def calc_AIC(X, y, theta):
    N = len(y)
    n = len(theta)
    S = calc_S(X, y, theta)
    return (2 * n) + N * math.log(S / N)


def get_aligned_true_theta(a, b, p, q):
    if not a:
        return None
    a_part = [a[i] if i < len(a) else 0.0 for i in range(p + 1)]
    b_part = [b[j - 1] if j - 1 < len(b) else 0.0 for j in range(1, q + 1)]
    return a_part + b_part


def main():
    print(
        "1 - Generate ARX(p,q), 2 - Load teacher's files, 3 - Variant 9 ARX(3,3) + all models (1..3,1..3): ",
        end="",
    )
    choice = int(input().strip())

    y_data = []
    v_data = []
    p = 0
    q = 0
    a = []
    b = []

    if choice == 1:
        p = int(input("Enter AR order p: ").strip())
        q = int(input("Enter MA order q: ").strip())

        print("Enter coefficients a0..ap: ", end="")
        a = [float(x) for x in input().split()]
        if q > 0:
            print("Enter coefficients b1..bq: ", end="")
            b = [float(x) for x in input().split()]

        y_data, v_data = generate_arx(200, p, q, a, b)
        print("Data generated (200 points)")

    elif choice == 2:
        y_data = load_data("y.txt")
        v_data = load_data("v.txt")
        print("Loaded y.txt and v.txt")

        try:
            with open("test.txt", "r") as fin:
                tokens = fin.read().split()
        except FileNotFoundError:
            print("Cannot open test.txt!", file=sys.stderr)
            return 1

        i = 0
        while i < len(tokens):
            token = tokens[i]
            i += 1
            if "=" in token:
                name, val_str = token.split("=", 1)
                try:
                    val = float(val_str)
                except ValueError:
                    continue
            else:
                name = token
                if i >= len(tokens):
                    break
                try:
                    val = float(tokens[i])
                except ValueError:
                    continue
                i += 1

            if name and name[0] == "a":
                try:
                    idx = int(name[1:])
                except ValueError:
                    continue
                if len(a) <= idx:
                    a.extend([0.0] * (idx + 1 - len(a)))
                a[idx] = val
            elif name and name[0] == "b":
                try:
                    idx = int(name[1:])
                except ValueError:
                    continue
                if len(b) < idx:
                    b.extend([0.0] * (idx - len(b)))
                b[idx - 1] = val

        p = len(a) - 1
        q = len(b)
        print("Loaded coefficients from test.txt")
        print(f"Detected p={p} q={q}")

    elif choice == 3:
        N = 200
        p, q = 3, 3
        a = [0.0, -0.35, 0.12, 0.47]
        b = [0.1, 0.8, 0.1]
        y_data, v_data = generate_arx(N, p, q, a, b)
        print("Data generated (200 points for Variant 9 ARX(3,3))")

    X = build_X(y_data, v_data, p, q)
    theta_mnk = mnk(X, y_data)
    history_rmnk = recursive_least_squares_history(X, y_data, 1000.0)
    theta_rmnk = history_rmnk[-1]

    print(f"\n=== MNK for ARX({p},{q}) ===")
    print(" ".join(str(t) for t in theta_mnk))
    print(
        f"S={calc_S(X, y_data, theta_mnk)} "
        f"R2={calc_R2(X, y_data, theta_mnk)} "
        f"AIC={calc_AIC(X, y_data, theta_mnk)}"
    )

    print(f"\n=== RMNK for ARX({p},{q}) ===")
    print(" ".join(str(t) for t in theta_rmnk))
    print(
        f"S={calc_S(X, y_data, theta_rmnk)} "
        f"R2={calc_R2(X, y_data, theta_rmnk)} "
        f"AIC={calc_AIC(X, y_data, theta_rmnk)}"
    )

    history_mnk = cumulative_mnk(X, y_data, step=1)

    with open("rmnk_history.txt", "w") as fout:
        for row in history_rmnk:
            fout.write(" ".join(str(val) for val in row) + "\n")

    with open("mnk_history.txt", "w") as fout:
        for row in history_mnk:
            fout.write(" ".join(str(val) for val in row) + "\n")

    print("\n=== Testing models ARX(p,q), p=1..3, q=1..3 ===")
    metrics_data = []
    with open("metrics.txt", "w") as fout:
        fout.write("p q method n S R2 AIC\n")
        for pp in range(1, 4):
            for qq in range(1, 4):
                X_sub = build_X(y_data, v_data, pp, qq)

                theta_mnk_sub = mnk(X_sub, y_data)
                S1 = calc_S(X_sub, y_data, theta_mnk_sub)
                R21 = calc_R2(X_sub, y_data, theta_mnk_sub)
                AIC1 = calc_AIC(X_sub, y_data, theta_mnk_sub)
                fout.write(f"{pp} {qq} MNK {pp + qq + 1} {S1} {R21} {AIC1}\n")

                hist_rmnk_sub = recursive_least_squares_history(
                    X_sub, y_data, 1000.0
                )
                theta_rmnk_sub = hist_rmnk_sub[-1]
                S2 = calc_S(X_sub, y_data, theta_rmnk_sub)
                R22 = calc_R2(X_sub, y_data, theta_rmnk_sub)
                AIC2 = calc_AIC(X_sub, y_data, theta_rmnk_sub)
                fout.write(f"{pp} {qq} RMNK {pp + qq + 1} {S2} {R22} {AIC2}\n")

                hist_mnk_sub = cumulative_mnk(X_sub, y_data, step=1)
                true_theta_sub = get_aligned_true_theta(a, b, pp, qq)
                plot_estimation_process(
                    hist_mnk_sub,
                    hist_rmnk_sub,
                    true_theta=true_theta_sub,
                    p=pp,
                    q=qq,
                    filename=f"estimation_process_ARX_{pp}_{qq}.png",
                    show=(pp == p and qq == q),
                )

                print(f"\nModel ARX({pp},{qq}):")
                print(f"  MNK:  S={S1:.6f} R2={R21:.6f} AIC={AIC1:.6f}")
                print(f"  RMNK: S={S2:.6f} R2={R22:.6f} AIC={AIC2:.6f}")

                metrics_data.append(
                    {
                        "p": pp,
                        "q": qq,
                        "n": pp + qq + 1,
                        "S_mnk": S1,
                        "R2_mnk": R21,
                        "AIC_mnk": AIC1,
                        "S_rmnk": S2,
                        "R2_rmnk": R22,
                        "AIC_rmnk": AIC2,
                    }
                )

    print("\nMetrics saved in metrics.txt")

    plot_metrics_vs_params(metrics_data, filename_prefix="metrics_plot")

    print("Saved RMNK history to rmnk_history.txt")
    print("Saved MNK history to mnk_history.txt")

    return 0


if __name__ == "__main__":
    sys.exit(main())