"""Reproducible DOA quantized-feedback and LDPC beamforming simulation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SEED = 20261226
M = 8
SNAPSHOTS = 64
ARRAY_SNR_DB = 10.0
ANGLE_MIN = -60.0
ANGLE_MAX = 60.0
QUANT_BITS = 6
ANGLES_PER_CODEWORD = 8
N_FRAMES = 500
EBN0_DB = np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0])
LDPC_N = 96
LDPC_K = 48
LDPC_ITERATIONS = 30


def steering_vector(angles_deg: np.ndarray | float, elements: int = M) -> np.ndarray:
    angles = np.asarray(angles_deg, dtype=float)
    return np.exp(
        -1j * np.pi * np.arange(elements)[:, None] * np.sin(np.deg2rad(angles).reshape(1, -1))
    )


def quantize_angle(angle_deg: np.ndarray, bits: int = QUANT_BITS) -> np.ndarray:
    levels = 1 << bits
    idx = np.rint((angle_deg - ANGLE_MIN) * (levels - 1) / (ANGLE_MAX - ANGLE_MIN))
    return np.clip(idx, 0, levels - 1).astype(np.int64)


def index_to_angle(index: np.ndarray, bits: int = QUANT_BITS) -> np.ndarray:
    levels = 1 << bits
    return ANGLE_MIN + np.asarray(index) * (ANGLE_MAX - ANGLE_MIN) / (levels - 1)


def gray_encode(index: np.ndarray) -> np.ndarray:
    return np.asarray(index, dtype=np.int64) ^ (np.asarray(index, dtype=np.int64) >> 1)


def gray_decode(gray: np.ndarray) -> np.ndarray:
    value = np.asarray(gray, dtype=np.int64).copy()
    shift = 1
    while shift < 32:
        value ^= value >> shift
        shift <<= 1
    return value


def pack_indices_to_bits(indices: np.ndarray, bits: int = QUANT_BITS) -> np.ndarray:
    gray = gray_encode(indices).reshape(-1)
    shifts = np.arange(bits - 1, -1, -1)
    return ((gray[:, None] >> shifts) & 1).astype(np.uint8).reshape(indices.shape[0], -1)


def unpack_bits_to_indices(bits_matrix: np.ndarray, bits: int = QUANT_BITS) -> np.ndarray:
    bit_groups = np.asarray(bits_matrix, dtype=np.uint8).reshape(
        bits_matrix.shape[0], -1, bits
    )
    shifts = (1 << np.arange(bits - 1, -1, -1)).astype(np.int64)
    gray = bit_groups.astype(np.int64) @ shifts
    return gray_decode(gray)


def make_ldpc_parity_check(seed: int = SEED) -> np.ndarray:
    """Construct a sparse systematic H=[A I] with check degree four."""
    rng = np.random.default_rng(seed)
    checks = LDPC_K
    info_to_checks: list[list[int]] = []
    check_degree = np.zeros(checks, dtype=int)
    used_pairs: set[tuple[int, int]] = set()
    for _ in range(LDPC_K):
        for _attempt in range(20000):
            rows = sorted(rng.choice(checks, size=3, replace=False).tolist())
            pairs = [(rows[0], rows[1]), (rows[0], rows[2]), (rows[1], rows[2])]
            if np.any(check_degree[rows] >= 3) or any(pair in used_pairs for pair in pairs):
                continue
            info_to_checks.append(rows)
            check_degree[rows] += 1
            used_pairs.update(pairs)
            break
        else:
            raise RuntimeError("Could not construct the LDPC information submatrix.")

    h = np.zeros((checks, LDPC_N), dtype=np.uint8)
    for column, rows in enumerate(info_to_checks):
        h[rows, column] = 1
    h[:, LDPC_K:] = np.eye(checks, dtype=np.uint8)
    if not np.all(check_degree == 3) or not np.all(h.sum(axis=1) == 4):
        raise RuntimeError("Unexpected LDPC parity-check degree profile.")
    return h


def ldpc_encode(info_bits: np.ndarray, h: np.ndarray) -> np.ndarray:
    parity = (info_bits.astype(np.int64) @ h[:, :LDPC_K].T.astype(np.int64)) % 2
    return np.concatenate((info_bits.astype(np.uint8), parity.astype(np.uint8)), axis=1)


def ldpc_decode_min_sum(
    channel_llr: np.ndarray, h: np.ndarray, iterations: int = LDPC_ITERATIONS
) -> np.ndarray:
    """Batch normalized-min-sum decoder; positive LLR favors bit zero."""
    batch_size, block_length = channel_llr.shape
    check_nodes, variable_nodes = np.nonzero(h)
    edges = len(variable_nodes)
    check_degree = int(h.sum(axis=1).max())
    check_edges = np.arange(edges).reshape(h.shape[0], check_degree)

    variable_edge_lists: list[list[int]] = [[] for _ in range(block_length)]
    for edge, variable in enumerate(variable_nodes):
        variable_edge_lists[variable].append(edge)
    max_variable_degree = max(map(len, variable_edge_lists))
    variable_edge_index = np.zeros((block_length, max_variable_degree), dtype=np.int64)
    variable_edge_mask = np.zeros((block_length, max_variable_degree), dtype=bool)
    edge_slot = np.zeros(edges, dtype=np.int64)
    for variable, edge_list in enumerate(variable_edge_lists):
        for slot, edge in enumerate(edge_list):
            variable_edge_index[variable, slot] = edge
            variable_edge_mask[variable, slot] = True
            edge_slot[edge] = slot

    c2v_by_variable = np.zeros(
        (batch_size, block_length, max_variable_degree), dtype=float
    )
    channel_llr = np.clip(channel_llr, -40.0, 40.0)
    for _ in range(iterations):
        incoming_sum = c2v_by_variable.sum(axis=2)
        v2c = (
            channel_llr[:, variable_nodes]
            + incoming_sum[:, variable_nodes]
            - c2v_by_variable[:, variable_nodes, edge_slot]
        )
        check_values = v2c[:, check_edges]
        signs = np.where(check_values >= 0.0, 1.0, -1.0)
        magnitudes = np.abs(check_values)
        sorted_magnitudes = np.sort(magnitudes, axis=2)
        min1 = sorted_magnitudes[:, :, :1]
        min2 = sorted_magnitudes[:, :, 1:2]
        min_index = np.argmin(magnitudes, axis=2, keepdims=True)
        is_unique_min = np.arange(check_degree)[None, None, :] == min_index
        outgoing_magnitude = np.where(is_unique_min, min2, min1)
        outgoing = 0.8 * np.prod(signs, axis=2, keepdims=True) * signs * outgoing_magnitude

        c2v_by_variable[:, variable_nodes, edge_slot] = outgoing.reshape(batch_size, edges)
        posterior = channel_llr + c2v_by_variable.sum(axis=2)
        hard_bits = (posterior < 0.0).astype(np.uint8)
        syndrome = (hard_bits.astype(np.int64) @ h.T.astype(np.int64)) % 2
        if np.all(syndrome == 0):
            break
    return hard_bits[:, :LDPC_K]


def generate_music_estimates(
    count: int, rng: np.random.Generator, batch_size: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate single-source ULA observations and estimate DOA using MUSIC."""
    true_angles = rng.uniform(-50.0, 50.0, size=count)
    scan_angles = np.arange(-60.0, 60.0001, 0.25)
    scan_steering = steering_vector(scan_angles, M)
    estimates = np.empty(count, dtype=float)
    first_spectrum: np.ndarray | None = None
    noise_variance = 10.0 ** (-ARRAY_SNR_DB / 10.0)

    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        angles = true_angles[start:stop]
        n = len(angles)
        a = steering_vector(angles, M).T
        source = (
            rng.standard_normal((n, SNAPSHOTS))
            + 1j * rng.standard_normal((n, SNAPSHOTS))
        ) / np.sqrt(2.0)
        noise = np.sqrt(noise_variance / 2.0) * (
            rng.standard_normal((n, M, SNAPSHOTS))
            + 1j * rng.standard_normal((n, M, SNAPSHOTS))
        )
        observations = a[:, :, None] * source[:, None, :] + noise
        covariance = np.einsum(
            "qmn,qpn->qmp", observations, observations.conj(), optimize=True
        ) / SNAPSHOTS
        _, eigenvectors = np.linalg.eigh(covariance)
        noise_subspace = eigenvectors[:, :, :-1]
        projected = np.einsum(
            "qmk,mg->qkg", noise_subspace.conj(), scan_steering, optimize=True
        )
        denominator = np.sum(np.abs(projected) ** 2, axis=1)
        selected = np.argmin(denominator, axis=1)
        estimates[start:stop] = scan_angles[selected]
        if first_spectrum is None:
            first_spectrum = 1.0 / np.maximum(denominator[0], 1e-15)

    if first_spectrum is None:
        raise RuntimeError("No MUSIC estimates were generated.")
    return true_angles, estimates, first_spectrum


def beam_gain_db(true_angles: np.ndarray, feedback_angles: np.ndarray) -> np.ndarray:
    phase_step = np.pi * (
        np.sin(np.deg2rad(true_angles)) - np.sin(np.deg2rad(feedback_angles))
    )
    array_factor = np.abs(
        np.sum(
            np.exp(-1j * phase_step[:, None] * np.arange(M)[None, :]), axis=1
        )
    )
    gain = (array_factor / M) ** 2
    return 10.0 * np.log10(np.maximum(gain, 1e-12))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_simulation(output_dir: str | Path | None = None) -> dict:
    """Run all experiments, save analysis-ready tables/figures, and return summary."""
    rng = np.random.default_rng(SEED)
    out = Path(output_dir) if output_dir else Path.cwd() / "sim_results"
    out.mkdir(parents=True, exist_ok=True)

    n_angles = N_FRAMES * ANGLES_PER_CODEWORD
    true_angles, music_angles, example_spectrum = generate_music_estimates(n_angles, rng)
    angle_matrix = true_angles.reshape(N_FRAMES, ANGLES_PER_CODEWORD)
    estimate_matrix = music_angles.reshape(N_FRAMES, ANGLES_PER_CODEWORD)
    tx_indices = quantize_angle(estimate_matrix)
    tx_bits = pack_indices_to_bits(tx_indices)
    h = make_ldpc_parity_check()
    coded_bits = ldpc_encode(tx_bits, h)
    encoded_syndrome = (coded_bits.astype(np.int64) @ h.T.astype(np.int64)) % 2
    ldpc_syndrome_valid = bool(np.all(encoded_syndrome == 0))
    if not ldpc_syndrome_valid:
        raise RuntimeError("LDPC encoder produced a nonzero parity-check syndrome.")
    quantized_estimate = index_to_angle(tx_indices)

    estimator_rmse = float(np.sqrt(np.mean((music_angles - true_angles) ** 2)))
    ideal_gain_db = beam_gain_db(true_angles, music_angles)
    quantized_gain_db = beam_gain_db(true_angles, quantized_estimate.reshape(-1))

    sweep_rows: list[dict] = []
    trial_rows: list[dict] = []
    snr_records: list[dict] = []
    code_rate = LDPC_K / LDPC_N

    for ebn0_db in EBN0_DB:
        ebn0 = 10.0 ** (ebn0_db / 10.0)
        uncoded_noise_variance = 1.0 / (2.0 * ebn0)
        uncoded_symbols = 1.0 - 2.0 * tx_bits.astype(float)
        uncoded_rx = uncoded_symbols + np.sqrt(uncoded_noise_variance) * rng.standard_normal(
            uncoded_symbols.shape
        )
        uncoded_rx_bits = (uncoded_rx < 0.0).astype(np.uint8)

        coded_noise_variance = 1.0 / (2.0 * code_rate * ebn0)
        coded_symbols = 1.0 - 2.0 * coded_bits.astype(float)
        coded_rx = coded_symbols + np.sqrt(coded_noise_variance) * rng.standard_normal(
            coded_symbols.shape
        )
        coded_llr = 2.0 * coded_rx / coded_noise_variance
        ldpc_rx_bits = ldpc_decode_min_sum(coded_llr, h)

        decoded_uncoded_idx = unpack_bits_to_indices(uncoded_rx_bits)
        decoded_ldpc_idx = unpack_bits_to_indices(ldpc_rx_bits)
        uncoded_angles = index_to_angle(decoded_uncoded_idx).reshape(-1)
        ldpc_angles = index_to_angle(decoded_ldpc_idx).reshape(-1)

        uncoded_bit_errors = int(np.count_nonzero(uncoded_rx_bits != tx_bits))
        ldpc_bit_errors = int(np.count_nonzero(ldpc_rx_bits != tx_bits))
        uncoded_block_errors = int(
            np.count_nonzero(np.any(uncoded_rx_bits != tx_bits, axis=1))
        )
        ldpc_block_errors = int(np.count_nonzero(np.any(ldpc_rx_bits != tx_bits, axis=1)))

        method_metrics = []
        for method, decoded_angles, decoded_bits, block_errors in (
            ("uncoded", uncoded_angles, uncoded_rx_bits, uncoded_block_errors),
            ("ldpc", ldpc_angles, ldpc_rx_bits, ldpc_block_errors),
        ):
            angle_error = decoded_angles - true_angles
            gain_db = beam_gain_db(true_angles, decoded_angles)
            row = {
                "ebn0_db": float(ebn0_db),
                "method": method,
                "ber": float(np.mean(decoded_bits != tx_bits)),
                "bler": block_errors / N_FRAMES,
                "doa_rmse_deg": float(np.sqrt(np.mean(angle_error**2))),
                "doa_bias_deg": float(np.mean(angle_error)),
                "feedback_only_rmse_deg": float(
                    np.sqrt(np.mean((decoded_angles - quantized_estimate.reshape(-1)) ** 2))
                ),
                "mean_beam_gain_db": float(np.mean(gain_db)),
                "beam_loss_outage_gt_3db": float(np.mean(gain_db < -3.0)),
            }
            method_metrics.append(row)

            angle_errors = angle_error.reshape(N_FRAMES, ANGLES_PER_CODEWORD)
            gain_matrix = gain_db.reshape(N_FRAMES, ANGLES_PER_CODEWORD)
            feedback_matrix = decoded_angles.reshape(N_FRAMES, ANGLES_PER_CODEWORD)
            for frame in range(N_FRAMES):
                for slot in range(ANGLES_PER_CODEWORD):
                    item = {
                        "ebn0_db": float(ebn0_db),
                        "method": method,
                        "frame": frame,
                        "slot": slot,
                        "true_doa_deg": float(angle_matrix[frame, slot]),
                        "music_doa_deg": float(estimate_matrix[frame, slot]),
                        "feedback_doa_deg": float(feedback_matrix[frame, slot]),
                        "doa_error_deg": float(angle_errors[frame, slot]),
                        "beam_gain_db": float(gain_matrix[frame, slot]),
                    }
                    trial_rows.append(item)

        sweep_rows.extend(method_metrics)
        snr_records.append(
            {
                "ebn0_db": float(ebn0_db),
                "uncoded_ber": uncoded_bit_errors / tx_bits.size,
                "ldpc_ber": ldpc_bit_errors / tx_bits.size,
                "uncoded_bler": uncoded_block_errors / N_FRAMES,
                "ldpc_bler": ldpc_block_errors / N_FRAMES,
                "uncoded_doa_rmse_deg": method_metrics[0]["doa_rmse_deg"],
                "ldpc_doa_rmse_deg": method_metrics[1]["doa_rmse_deg"],
                "uncoded_mean_beam_gain_db": method_metrics[0]["mean_beam_gain_db"],
                "ldpc_mean_beam_gain_db": method_metrics[1]["mean_beam_gain_db"],
                "uncoded_outage_gt_3db": method_metrics[0]["beam_loss_outage_gt_3db"],
                "ldpc_outage_gt_3db": method_metrics[1]["beam_loss_outage_gt_3db"],
            }
        )

    quant_rows: list[dict] = []
    quant_rng = np.random.default_rng(SEED + 1)
    quant_angles = quant_rng.uniform(-50.0, 50.0, size=100000)
    for bits in range(2, 11):
        q_angles = index_to_angle(quantize_angle(quant_angles, bits), bits)
        q_gain = beam_gain_db(quant_angles, q_angles)
        quant_rows.append(
            {
                "quant_bits": bits,
                "levels": 1 << bits,
                "step_deg": (ANGLE_MAX - ANGLE_MIN) / ((1 << bits) - 1),
                "quantization_rmse_deg": float(np.sqrt(np.mean((q_angles - quant_angles) ** 2))),
                "mean_beam_gain_db": float(np.mean(q_gain)),
                "beam_loss_outage_gt_3db": float(np.mean(q_gain < -3.0)),
            }
        )

    write_csv(out / "feedback_sweep.csv", list(snr_records[0].keys()), snr_records)
    write_csv(out / "trial_metrics.csv", list(trial_rows[0].keys()), trial_rows)
    write_csv(out / "quantization_sweep.csv", list(quant_rows[0].keys()), quant_rows)

    config = {
        "seed": SEED,
        "array_elements": M,
        "array_spacing": "lambda/2",
        "array_snr_db": ARRAY_SNR_DB,
        "snapshots": SNAPSHOTS,
        "angle_range_deg": [ANGLE_MIN, ANGLE_MAX],
        "quantization_bits": QUANT_BITS,
        "gray_mapping": True,
        "angles_per_ldpc_codeword": ANGLES_PER_CODEWORD,
        "ldpc_n": LDPC_N,
        "ldpc_k": LDPC_K,
        "ldpc_rate": code_rate,
        "ldpc_decoder": "normalized min-sum",
        "ldpc_iterations": LDPC_ITERATIONS,
        "frames_per_ebn0": N_FRAMES,
        "ebn0_db": EBN0_DB.tolist(),
        "beam_gain_definition": "|a(theta)^H a(theta_fb)|^2 / M^2",
        "music_grid_step_deg": 0.25,
        "note": "Both feedback methods use the same MUSIC estimates and quantizer.",
    }
    (out / "simulation_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 140,
            "savefig.dpi": 180,
        }
    )
    snr = np.array([row["ebn0_db"] for row in snr_records])
    floor_rmse = float(np.sqrt(np.mean((quantized_estimate.reshape(-1) - true_angles) ** 2)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for method, label, color, marker in (
        ("uncoded", "未编码", "tab:orange", "o"),
        ("ldpc", "LDPC(96,48)", "tab:blue", "s"),
    ):
        method_rows = [row for row in sweep_rows if row["method"] == method]
        axes[0].semilogy(
            snr,
            [max(row["ber"], 0.5 / tx_bits.size) for row in method_rows],
            marker=marker,
            color=color,
            label=f"{label} BER",
        )
        axes[0].semilogy(
            snr,
            [max(row["bler"], 0.5 / N_FRAMES) for row in method_rows],
            marker=marker,
            linestyle="--",
            color=color,
            label=f"{label} BLER",
        )
    axes[0].set_xlabel("Eb/N0 (dB)")
    axes[0].set_ylabel("误比特率 / 误块率")
    axes[0].set_title("反馈链路误码性能")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    for method, label, color, marker in (
        ("uncoded", "未编码", "tab:orange", "o"),
        ("ldpc", "LDPC(96,48)", "tab:blue", "s"),
    ):
        method_rows = [row for row in sweep_rows if row["method"] == method]
        axes[1].plot(
            snr,
            [row["doa_rmse_deg"] for row in method_rows],
            marker=marker,
            color=color,
            label=label,
        )
    axes[1].axhline(floor_rmse, color="black", linestyle=":", label="无反馈误码基线")
    axes[1].set_xlabel("Eb/N0 (dB)")
    axes[1].set_ylabel("端到端 DOA RMSE (度)")
    axes[1].set_title("反馈失真传导到 DOA")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "link_and_doa_performance.png", bbox_inches="tight")
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for method, label, color, marker in (
        ("uncoded", "未编码", "tab:orange", "o"),
        ("ldpc", "LDPC(96,48)", "tab:blue", "s"),
    ):
        method_rows = [row for row in sweep_rows if row["method"] == method]
        axes[0].plot(
            snr,
            [row["mean_beam_gain_db"] for row in method_rows],
            marker=marker,
            color=color,
            label=label,
        )
        axes[1].plot(
            snr,
            [100.0 * row["beam_loss_outage_gt_3db"] for row in method_rows],
            marker=marker,
            color=color,
            label=label,
        )
    axes[0].axhline(float(np.mean(ideal_gain_db)), color="black", linestyle=":", label="MUSIC角直接波束")
    axes[0].axhline(float(np.mean(quantized_gain_db)), color="gray", linestyle="--", label="量化后无误码")
    axes[0].set_xlabel("Eb/N0 (dB)")
    axes[0].set_ylabel("平均波束增益 (dB)")
    axes[0].set_title("反馈链路对波束增益的影响")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Eb/N0 (dB)")
    axes[1].set_ylabel("波束损失 > 3 dB 的样本比例 (%)")
    axes[1].set_title("严重失配概率")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "beamforming_performance.png", bbox_inches="tight")
    plt.show()

    bits_axis = [row["quant_bits"] for row in quant_rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(bits_axis, [row["quantization_rmse_deg"] for row in quant_rows], "o-")
    axes[0].set_xlabel("均匀量化位数")
    axes[0].set_ylabel("量化角度 RMSE (度)")
    axes[0].set_title("理想反馈下的量化误差")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(bits_axis, [row["mean_beam_gain_db"] for row in quant_rows], "o-", label="平均增益")
    axes[1].set_xlabel("均匀量化位数")
    axes[1].set_ylabel("平均波束增益 (dB)")
    axes[1].set_title("量化精度与阵列增益")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "quantization_tradeoff.png", bbox_inches="tight")
    plt.show()

    scan_angles = np.arange(-60.0, 60.0001, 0.25)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(scan_angles, 10.0 * np.log10(np.maximum(example_spectrum / np.max(example_spectrum), 1e-12)))
    ax.set_xlabel("扫描角 (度)")
    ax.set_ylabel("归一化 MUSIC 伪谱 (dB)")
    ax.set_title("单源 MUSIC 前端示例")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "music_frontend_example.png", bbox_inches="tight")
    plt.show()

    summary = {
        "output_dir": str(out.resolve()),
        "music_estimator_rmse_deg": estimator_rmse,
        "ideal_feedback_music_beam_gain_db": float(np.mean(ideal_gain_db)),
        "error_free_quantized_beam_gain_db": float(np.mean(quantized_gain_db)),
        "error_free_quantized_doa_rmse_deg": floor_rmse,
        "frames": N_FRAMES,
        "feedback_snr_points": len(EBN0_DB),
        "ldpc_syndrome_valid": ldpc_syndrome_valid,
        "results": snr_records,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Output directory: {out.resolve()}")
    print(f"MUSIC frontend RMSE: {estimator_rmse:.4f} deg")
    print(f"Error-free 6-bit feedback: RMSE={floor_rmse:.4f} deg, mean gain={np.mean(quantized_gain_db):.4f} dB")
    print(" Eb/N0 | uncoded BER | LDPC BER | uncoded BLER | LDPC BLER | uncoded gain | LDPC gain")
    for row in snr_records:
        print(
            f"{row['ebn0_db']:6.1f} | {row['uncoded_ber']:11.4g} | {row['ldpc_ber']:8.4g} | "
            f"{row['uncoded_bler']:12.4g} | {row['ldpc_bler']:9.4g} | "
            f"{row['uncoded_mean_beam_gain_db']:12.4f} | {row['ldpc_mean_beam_gain_db']:9.4f}"
        )
    return summary


if __name__ == "__main__":
    run_simulation()
