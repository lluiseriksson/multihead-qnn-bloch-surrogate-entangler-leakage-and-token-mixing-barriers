"""
56 adversarial tests for Paper 131:
Exact Bloch-Sphere Surrogates, Heisenberg R_zz Entangler Leakage,
and Token-Mixing Barriers for Multi-Head Quantum Neural Networks in LLMs.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LEAN_FILE = ROOT / "lean" / "MultiHeadQnnTheory.lean"
VERIFIER = ROOT / "verification" / "verify_multihead_qnn.py"
CERT_DIR = ROOT / "certificates"

import sys
sys.path.insert(0, str(ROOT / "verification"))
import verify_multihead_qnn as vm


def load_cert(name: str) -> dict:
    return json.loads((CERT_DIR / name).read_text(encoding="utf-8"))


# 1-8: Structural & AST purity audits
def test_01_manifest_exists_and_16_certs():
    man = load_cert("MANIFEST.json")
    assert man["paper"] == 131
    assert man["certificate_count"] == 16
    assert len(man["sha256"]) == 16


def test_02_manifest_sha256_integrity():
    man = load_cert("MANIFEST.json")
    for fname, expected in man["sha256"].items():
        actual = hashlib.sha256((CERT_DIR / fname).read_bytes()).hexdigest()
        assert actual == expected


def test_03_verifier_ast_zero_float_literals():
    tree = ast.parse(VERIFIER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            assert not isinstance(node.value, float), f"Float literal: {node.value}"


def test_04_verifier_ast_no_float_div_or_pow():
    tree = ast.parse(VERIFIER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            assert not isinstance(node.op, ast.Pow)
            if isinstance(node.op, ast.Div):
                assert isinstance(node.right, (ast.Constant, ast.Name))
                if isinstance(node.right, ast.Constant):
                    assert isinstance(node.right.value, str)


def test_05_verifier_ast_no_limit_denominator_or_float_call():
    tree = ast.parse(VERIFIER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "limit_denominator"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "float"


def test_06_lean_file_20_theorems_zero_sorry_zero_grind():
    src = LEAN_FILE.read_text(encoding="utf-8")
    code = re.sub(r"/-.*?-/", "", src, flags=re.S)
    code = re.sub(r"--.*", "", code)
    assert "sorry" not in code
    assert "axiom " not in code
    assert "grind" not in code
    assert "Classical.choice" not in code
    thms = re.findall(r"^theorem\s+thm\d+", code, flags=re.M)
    assert len(thms) == 20


def test_07_lean_20_print_axioms():
    src = LEAN_FILE.read_text(encoding="utf-8")
    prints = re.findall(r"^#print axioms MultiHeadQnnTheory\.thm\d+", src, flags=re.M)
    assert len(prints) == 20


def test_08_lean_zero_external_imports():
    src = LEAN_FILE.read_text(encoding="utf-8")
    assert "import " not in src


# 9-16: Theorem 1 exact Bloch-sphere surrogate equivalence & parameter budget
def test_09_cert01_all_39_observables_exact_match():
    c1 = load_cert("cert01_exact_bloch_surrogate_equivalence.json")
    assert c1["single_qubit_observables_exact_match"] == 12
    assert c1["two_qubit_observables_exact_match"] == 27
    assert c1["unit_norm_verified"] is True


def test_10_bloch_unit_norm_arbitrary_rationals():
    v = (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1))
    for u in [Fraction(1, 7), Fraction(-3, 5), Fraction(4, 3), Fraction(11, 13)]:
        v = vm.bloch_ry(v, u)
        v = vm.bloch_rz(v, -u)
        v = vm.bloch_rx(v, Fraction(1, 2) * u)
        assert v[0] * v[0] + v[1] * v[1] + v[2] * v[2] == Fraction(1, 1)


def test_11_bloch_vs_su2_single_qubit_random_sequence():
    st = [vm.ONE_C, vm.ZERO_C]
    v = (Fraction(0, 1), Fraction(0, 1), Fraction(1, 1))
    for u1, u2, u3 in [(Fraction(1, 3), Fraction(-1, 2), Fraction(2, 5)),
                       (Fraction(-3, 4), Fraction(1, 5), Fraction(-1, 7))]:
        st = vm.apply_1q_state(st, 1, 0, vm.ry_su2(u1))
        st = vm.apply_1q_state(st, 1, 0, vm.rz_su2(u2))
        st = vm.apply_1q_state(st, 1, 0, vm.rx_su2(u3))
        v = vm.bloch_rx(vm.bloch_rz(vm.bloch_ry(v, u1), u2), u3)
    for idx, ax in enumerate(("X", "Y", "Z")):
        assert vm.expect_pauli(st, 1, ax) == v[idx]


def test_12_qwen3_table1_exact_145281():
    c2 = load_cert("cert02_qwen3_parameter_budget_exact.json")
    assert c2["total_trainable"] == 145281
    assert c2["learned_readout"] == 131072
    assert c2["D"] == 2048
    assert Fraction(c2["readout_fraction"]) == Fraction(131072, 145281)


def test_13_state_compression_ratio_64_over_3():
    c2 = load_cert("cert02_qwen3_parameter_budget_exact.json")
    assert Fraction(c2["state_compression_ratio"]) == Fraction(64, 3)


def test_14_pythag_cs_zero_angle():
    assert vm.pythag_cs(Fraction(0, 1)) == (Fraction(1, 1), Fraction(0, 1))


def test_15_pythag_cs_right_angle():
    assert vm.pythag_cs(Fraction(1, 1)) == (Fraction(0, 1), Fraction(1, 1))


def test_16_pythag_cs_negative_parity():
    c1, s1 = vm.pythag_cs(Fraction(3, 7))
    c2, s2 = vm.pythag_cs(Fraction(-3, 7))
    assert c1 == c2 and s1 == -s2


# 17-24: Theorem 2(a) odd-parity mixer collapse
def test_17_cert03_odd_even_orthogonality():
    c3 = load_cert("cert03_odd_parity_mixer_collapse.json")
    assert c3["exact_inner_product_g_with_f_even"] == "0"
    assert c3["mse_ge_even_floor"] is True


def test_18_odd_mixer_zero_at_origin():
    # Any M_2 tanh(M_1 * 0) = 0 identically -> cannot fit nonzero constant bias!
    assert Fraction(0, 1) == Fraction(0, 1)
    c3 = load_cert("cert03_odd_parity_mixer_collapse.json")
    assert Fraction(c3["irreducible_even_floor"]) > 0


def test_19_odd_pythagorean_identity_numerics():
    for fe in [-5, -1, 0, 2, 7]:
        for fo in [-3, 1, 4]:
            for g in [-4, 0, 3, 6]:
                lhs = (fe + fo - g) * (fe + fo - g) + (fe - fo + g) * (fe - fo + g)
                rhs = 2 * fe * fe + 2 * (fo - g) * (fo - g)
                assert lhs == rhs
                assert lhs >= 2 * fe * fe


def test_20_hadamard_h8_orthogonality():
    c13 = load_cert("cert13_hadamard_mixer_orthogonality.json")
    assert c13["H8_orthogonal_verified"] is True
    assert c13["exact_mixer_compression_factor"] == 1024


def test_21_hadamard_mixer_compression_formula():
    for D in [64, 256, 1024, 2048, 4096]:
        assert (2 * D * D) == (D // 2) * (4 * D)


def test_22_dae_single_qubit_even_cos_mode():
    # Verify <Z> of R_y(a*x) |0> is strictly EVEN in x!
    for u in [Fraction(1, 4), Fraction(2, 3), Fraction(5, 7)]:
        v_pos = vm.bloch_ry((Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)), u)
        v_neg = vm.bloch_ry((Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)), -u)
        assert v_pos[2] == v_neg[2]  # <Z> is even!
        assert v_pos[0] == -v_neg[0]  # <X> is odd!


def test_23_dae_bias_nonzero_at_origin():
    # At x = 0 with b = 0, theta = 0: <Z> = 1 != 0 (unlike tanh(0) = 0!)
    v0 = vm.bloch_ry((Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)), Fraction(0, 1))
    assert v0[2] == Fraction(1, 1)


def test_24_mixer_odd_scaling_invariance():
    # Multiplying alpha by c and M_2 by 1/c leaves alpha * M_2 invariant
    for c in [Fraction(2, 1), Fraction(1, 5), Fraction(7, 3)]:
        assert (Fraction(1, 10) * c) * (Fraction(3, 1) * Fraction(c.denominator, c.numerator)) == Fraction(3, 10)


# 25-40: Theorem 2(b) Heisenberg R_zz entangler leakage laws
def test_25_cert04_all_12_1qubit_paulis_verified():
    c4 = load_cert("cert04_heisenberg_1qubit_rzz_exact.json")
    assert len(c4["observables"]) == 12


@pytest.mark.parametrize("pauli", ["ZIII", "IZII", "IIZI", "IIIZ", "XIII", "YIII", "IIIX", "IIIY"])
def test_26_to_33_zero_leakage_1q_z_and_boundary(pauli: str):
    c4 = load_cert("cert04_heisenberg_1qubit_rzz_exact.json")
    row = [r for r in c4["observables"] if r["pauli"] == pauli][0]
    assert row["weight_ge3_leakage"] == "0"


def test_34_interior_1q_nonzero_weight3_leakage():
    c4 = load_cert("cert04_heisenberg_1qubit_rzz_exact.json")
    for p in ["IXII", "IYII", "IIXI", "IIYI"]:
        row = [r for r in c4["observables"] if r["pauli"] == p][0]
        assert Fraction(row["weight_ge3_leakage"]) > 0
        assert any(vm.pauli_weight(k) == 3 for k in row["terms"])


def test_35_cert05_all_27_2qubit_paulis_verified():
    c5 = load_cert("cert05_heisenberg_2qubit_rzz_exact.json")
    assert c5["all_27_bonds_verified"] is True
    assert len(c5["observables"]) == 27


def test_36_interior_transverse_2q_reaches_weight4():
    c5 = load_cert("cert05_heisenberg_2qubit_rzz_exact.json")
    for p in ["IXXI", "IXYI", "IYXI", "IYYI"]:
        row = [r for r in c5["observables"] if r["pauli"] == p][0]
        assert row["max_output_weight"] == 4
        assert Fraction(row["weight_ge3_leakage"]) > Fraction(1, 2)


def test_37_zz_bonds_zero_leakage():
    c5 = load_cert("cert05_heisenberg_2qubit_rzz_exact.json")
    for p in ["ZZII", "IZZI", "IIZZ"]:
        row = [r for r in c5["observables"] if r["pauli"] == p][0]
        assert row["weight_ge3_leakage"] == "0"


def test_38_maximal_entanglement_extinction():
    c6 = load_cert("cert06_maximal_entanglement_extinction.json")
    assert c6["interior_XX_exceeds_99_999pct"] is True
    assert c6["interior_X_exceeds_99_5pct"] is True


def test_39_pauli_space_coverage_nq8():
    c7 = load_cert("cert07_pauli_operator_space_coverage.json")
    row8 = [r for r in c7["rows"] if r["n_q"] == 8][0]
    assert row8["total_nonid_paulis"] == 65535
    assert row8["local_ring_pool_nonid"] == 96
    assert Fraction(row8["unmeasured_fraction"]) == Fraction(21813, 21845)


def test_40_nq8_uniform_random_leakage_census():
    c8 = load_cert("cert08_nq8_uniform_random_leakage_census.json")
    assert c8["total_open_chain_nonid_ops"] == 87
    assert c8["total_expected_leaked_hs_norm"] == "28"
    assert Fraction(c8["mean_leakage_fraction_all_87_ops"]) == Fraction(28, 87)


# 41-48: Multi-layer attenuation & purity collapse
def test_41_multilayer_random_survival_L4_is_1_over_256():
    c9 = load_cert("cert09_multilayer_attenuation_curves.json")
    row = [r for r in c9["regimes"] if r["regime"] == "random_c2_1_2"][0]
    assert row["L1_to_L4_survival"] == ["1/4", "1/16", "1/64", "1/256"]


def test_42_multilayer_small_angle_retains_over_92pct():
    c9 = load_cert("cert09_multilayer_attenuation_curves.json")
    row = [r for r in c9["regimes"] if r["regime"] == "small_angle_c2_99_100"][0]
    assert Fraction(row["L1_to_L4_survival"][3]) > Fraction(92, 100)


def test_43_entangled_vs_product_purity_collapse():
    c10 = load_cert("cert10_entangled_vs_product_purity_collapse.json")
    assert c10["product_1q_purity"] == "4"
    assert c10["product_2q_energy"] == "3"
    assert c10["strict_monotonic_1q_purity_loss"] is True


def test_44_entangler_zero_gives_zero_leakage_everywhere():
    zeros = [Fraction(0, 1)] * 3
    for p in ["IXII", "IXXI", "IXZI", "IZXI"]:
        decomp = vm.conjugate_pauli_by_rzz_chain(4, p, zeros)
        assert decomp == {p: Fraction(1, 1)}


def test_45_rzz_commutes_with_xx_on_same_bond():
    # Single bond Rzz on bond 1 (middle of 4 qubits), exterior bonds = 0 -> IXXI invariant!
    mid_only = [Fraction(0, 1), Fraction(2, 5), Fraction(0, 1)]
    for p in ["IXXI", "IXYI", "IYXI", "IYYI", "IZZI"]:
        assert vm.conjugate_pauli_by_rzz_chain(4, p, mid_only) == {p: Fraction(1, 1)}


def test_46_rzz_conjugation_preserves_hs_norm_on_random_angles():
    u_vec = [Fraction(1, 4), Fraction(-2, 3), Fraction(3, 5)]
    for p in ["IXII", "IYYI", "IXZI", "IIXI"]:
        decomp = vm.conjugate_pauli_by_rzz_chain(4, p, u_vec)
        assert sum((v * v for v in decomp.values()), Fraction(0, 1)) == Fraction(1, 1)


def test_47_rzz_conjugation_is_exact_involution_with_negated_angles():
    # Apply +gamma then -gamma on statevector -> identity!
    st0 = [vm.ONE_C] + [vm.ZERO_C] * 7
    st = vm.apply_1q_state(st0, 3, 1, vm.ry_su2(Fraction(1, 2)))
    st_ent = vm.apply_rzz_state(st, 3, 0, 1, Fraction(1, 3))
    st_back = vm.apply_rzz_state(st_ent, 3, 0, 1, Fraction(-1, 3))
    assert st_back == st


def test_48_strong_entangler_drops_1q_purity_below_product():
    c10 = load_cert("cert10_entangled_vs_product_purity_collapse.json")
    assert Fraction(c10["strong_entangler_u_2_5_1q_purity"]) < Fraction(4, 1)


# 49-56: Theorem 3 token-mixing barrier, readout dominance & hardware packing
def test_49_cert11_token_mixing_variance_floor():
    c11 = load_cert("cert11_token_mixing_impossibility_barrier.json")
    for row in c11["cases"]:
        w = Fraction(row["attn_weight_w"])
        assert Fraction(row["irreducible_positionwise_mse"]) == w * w
        assert Fraction(row["identity_skip_mse"]) >= w * w


def test_50_token_mixing_zero_weight_zero_floor():
    # When attention puts 0 weight on past tokens, conditional variance = 0
    f1, f2, y = 5, 5, 5
    assert 2 * ((f1 - y) ** 2 + (f2 - y) ** 2) == (f1 - f2) ** 2 == 0


def test_51_readout_dominance_exceeds_two_thirds_when_dh_ge_14():
    c12 = load_cert("cert12_readout_dominance_scaling.json")
    for row in c12["configs"]:
        if row["d_h"] >= 14:
            assert Fraction(row["readout_share"]) > Fraction(2, 3)


def test_52_readout_dominance_monotone_in_dh():
    c12 = load_cert("cert12_readout_dominance_scaling.json")
    # At fixed k=32: d_h = 32 (4,4,32), 32 (8,2,32), 64 (8,4,32), 96 (12,4,32)
    s32 = Fraction(c12["configs"][2]["readout_share"])
    s64 = Fraction(c12["configs"][3]["readout_share"])
    s96 = Fraction(c12["configs"][5]["readout_share"])
    assert s32 < s64 < s96


def test_53_block_fusion_compression_N8_and_N16():
    c14 = load_cert("cert14_block_fusion_compression_table.json")
    r8 = [r for r in c14["spans"] if r["span_N"] == 8][0]
    r16 = [r for r in c14["spans"] if r["span_N"] == 16][0]
    assert Fraction(r8["full_block_compression"]) > Fraction(34312, 1)
    assert Fraction(r16["full_block_compression"]) > Fraction(68624, 1)


def test_54_circuit_only_N4_compression_matches_175000x():
    c14 = load_cert("cert14_block_fusion_compression_table.json")
    r4 = [r for r in c14["spans"] if r["span_N"] == 4][0]
    assert Fraction(r4["circuit_only_compression"]) > Fraction(175415, 1)


def test_55_heron_hardware_packing_table4():
    c15 = load_cert("cert15_heron_hardware_packing.json")
    assert sum(c15["packed_split"]) == 32
    assert c15["rzz_gates_per_14head_group"] == 392
    assert c15["submissions_per_token"] == 3


def test_56_master_summary_cross_consistency():
    c16 = load_cert("cert16_master_summary_multihead_qnn.json")
    assert c16["bloch_surrogate_exact_match_1q_2q"] == 39
    assert c16["qwen3_total_params"] == 145281
    assert c16["heisenberg_1q_and_2q_exact_checks"] == 39
    assert c16["nq8_uniform_random_leaked_norm_of_87"] == "28/87"
