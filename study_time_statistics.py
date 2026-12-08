"""Week 02 independent practical: study-time statistics."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# Eight fictional daily observations; generated for this teaching exercise.
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def safe_correlation(a, b):
    """Return None if either input has zero spread (correlation is undefined)."""
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def gradient_descent(rate, x, y, iterations=20):
    """Fit y ~= w*x with MSE loss; include loss before and after updates."""
    w = 0.0
    losses = [float(np.mean((w*x-y)**2))]
    weights = [w]
    for _ in range(iterations):
        residual = w*x-y
        gradient = 2*np.mean(x*residual)
        w -= rate*gradient
        weights.append(float(w))
        losses.append(float(np.mean((w*x-y)**2)))
    return weights, losses

def main():
    mean = float(np.mean(study_hours))
    median = float(np.median(study_hours))
    pop_var = float(np.var(study_hours, ddof=0))
    sample_var = float(np.var(study_hours, ddof=1))
    pop_sd = float(np.std(study_hours, ddof=0))
    sample_sd = float(np.std(study_hours, ddof=1))

    vector_a = np.array([2, 3], dtype=float)
    vector_b = np.array([4, 5], dtype=float)
    dot = float(np.dot(vector_a, vector_b))
    covariance = float(np.cov(study_hours, quiz_marks, ddof=0)[0, 1])
    correlation = safe_correlation(study_hours, quiz_marks)

    # Controlled outlier experiment: replace the final 5-hour value with 25.
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0

    # Boundary case: constant values have zero standard deviation.
    constant = np.full(8, 5.0)
    constant_corr = safe_correlation(constant, quiz_marks)

    # Three rates, identical x/y data and initial weight w=0.
    gx = np.array([1., 2., 3.])
    gy = np.array([2., 4., 6.])
    rates = [0.01, 0.05, 0.1]
    histories = {}
    for rate in rates:
        weights, losses = gradient_descent(rate, gx, gy, iterations=20)
        histories[rate] = (weights, losses)

    lines = [
        "WEEK 02 — STUDY-TIME STATISTICS: ACTUAL RUN OUTPUT",
        f"Study hours: {study_hours.tolist()}",
        f"Quiz marks: {quiz_marks.astype(int).tolist()}",
        f"Mean: {mean:.6f}",
        f"Median: {median:.6f}",
        f"Population variance (ddof=0): {pop_var:.6f}",
        f"Sample variance (ddof=1): {sample_var:.6f}",
        f"Population standard deviation: {pop_sd:.6f}",
        f"Sample standard deviation: {sample_sd:.6f}",
        f"Dot product [2, 3] · [4, 5]: {dot:.6f}",
        f"Population covariance (hours, marks): {covariance:.6f}",
        f"Pearson correlation (hours, marks): {correlation:.6f}",
        "",
        "OUTLIER TEST (replace 5.0 hours with 25.0 hours)",
        f"Original mean / median / population variance: {mean:.6f} / {median:.6f} / {pop_var:.6f}",
        f"Outlier mean / median / population variance: {np.mean(outlier_hours):.6f} / {np.median(outlier_hours):.6f} / {np.var(outlier_hours):.6f}",
        "",
        "CONSTANT-VECTOR TEST",
        f"Constant input: {constant.tolist()}",
        f"Standard deviation: {np.std(constant):.6f}",
        f"Correlation with quiz marks: {constant_corr} (undefined because one variable has zero spread)",
        "",
        "GRADIENT DESCENT (x=[1,2,3], y=[2,4,6], initial w=0, 20 updates)",
    ]
    for rate in rates:
        weights, losses = histories[rate]
        lines.append(
            f"rate={rate:.2f}: initial loss={losses[0]:.6f}, "
            f"final loss={losses[-1]:.6f}, final w={weights[-1]:.6f}, "
            f"loss decreased={losses[-1] < losses[0]}"
        )
    (OUT / "actual_output.txt").write_text("\n".join(lines) + "\n")

    # CSV loss history for reproducibility.
    with (OUT / "gradient_descent_history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "loss_rate_0.01", "loss_rate_0.05", "loss_rate_0.1"])
        for i in range(21):
            writer.writerow([i] + [histories[r][1][i] for r in rates])

    # Loss plot (iteration 0 is the shared starting point).
    plt.figure(figsize=(8, 5))
    for rate in rates:
        plt.plot(range(21), histories[rate][1], marker="o", markersize=3, label=f"rate={rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (loss)")
    plt.title("Gradient descent: loss vs iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

    # Test report based on observed run values.
    tests = [
        ("T01", "Study hours [1,1.5,2,2.5,3,3.5,4,5]", "Mean=2.8125; median=2.75", f"Mean={mean:.4f}; median={median:.4f}", "PASS" if np.isclose(mean, 2.8125) and np.isclose(median, 2.75) else "FAIL"),
        ("T02", "Same study hours; population variance", "ddof=0 variance=1.558594", f"ddof=0 variance={pop_var:.6f}", "PASS" if np.isclose(pop_var, 1.55859375) else "FAIL"),
        ("T03", "Dot product [2,3] and [4,5]", "23", f"{dot:.0f}", "PASS" if np.isclose(dot, 23) else "FAIL"),
        ("T04", "Replace 5.0 with 25.0", "Mean and variance rise; median changes little", f"Mean {mean:.3f}->{np.mean(outlier_hours):.3f}; median {median:.3f}->{np.median(outlier_hours):.3f}; variance {pop_var:.3f}->{np.var(outlier_hours):.3f}", "PASS" if np.mean(outlier_hours) > mean and np.var(outlier_hours) > pop_var and abs(np.median(outlier_hours)-median) < 1 else "FAIL"),
        ("T05", "Constant vector [5]*8 correlated with quiz marks", "Return undefined safely; no divide-by-zero warning", f"Returned {constant_corr}", "PASS" if constant_corr is None else "FAIL"),
        ("T06", "Gradient descent rates 0.01, 0.05, 0.1 from w=0", "Each rate should reduce loss on this convex example", "; ".join(f"{r}: {histories[r][1][0]:.3f}->{histories[r][1][-1]:.6f}" for r in rates), "PASS" if all(histories[r][1][-1] < histories[r][1][0] for r in rates) else "FAIL"),
    ]
    with (OUT / "test_report.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "input", "expected_behavior", "actual_behavior", "result"])
        writer.writerows(tests)

    # Calculation notes with hand-checks.
    notes = f"""Calculation checks
==================
Mean: sum(hours)/8 = {study_hours.sum():.4f}/8 = {mean:.4f}.
Median: average of sorted middle values (2.5 and 3.0) = {median:.4f}.
Population variance: sum((x-mean)^2)/8 = {pop_var:.6f}.
Sample variance: sum((x-mean)^2)/7 = {sample_var:.6f}.
The sample variance is larger because it uses n-1 rather than n.
Dot product: 2*4 + 3*5 = {dot:.0f}.
First gradient step at rate 0.01:
  x=[1,2,3], y=[2,4,6], w0=0.
  gradient = 2*mean(x*(w0*x-y)) = 2*mean([-2,-8,-18]) = -56/3.
  w1 = 0 - 0.01*(-56/3) = {histories[0.01][0][1]:.6f}.
  Initial loss = mean([(-2)^2,(-4)^2,(-6)^2]) = 56/3 = {histories[0.01][1][0]:.6f}.
"""
    (OUT / "calculation_steps.txt").write_text(notes)
    print("\n".join(lines))
    print("\nSaved outputs to:", OUT)

if __name__ == "__main__":
    main()
