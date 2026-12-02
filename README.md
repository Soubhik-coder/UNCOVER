# GateLock (IDKLL) Locked-Gate Variant Datasets

Thank you for your interest in our work on evaluating and benchmarking **Input-Dependent Key-Based Logic Locking (IDKLL)**!

This repository hosts the curated **datasets of locked-gate variant databases** used to obfuscate combinational circuits under the **GateLock** paradigm. Each dataset is provided as a self-contained Python module defining polymorphic, input-dependent locked variants for standard logic primitives (`AND`, `OR`, `XOR`, `XNOR`, `NAND`, and `NOR`).

---

## Repository Structure

```text
.
├── README.md
├── TwoLevels/
│   ├── CWS_Bench.py
│   ├── EBQ_Corpus.py
│   ├── EKT_Corpus.py
│   ├── HFS_Corpus.py
│   ├── IPC_Corpus.py
│   └── MEMO_Corpus.py
└── TwoInputGates/
    └── ... (corresponding two-input constrained gate corpora)
```

### Dataset Categories
* **`TwoLevels/`**: Contains locked-gate variants minimized using **2-level Quine-McCluskey** synthesis into compact sum-of-products (SOP) Abstract Syntax Trees (ASTs).
* **`TwoInputGates/`**: Contains locked-gate variants constrained strictly to **two-input logic gates**, reflecting technology-mapped or fan-in-restricted synthesis constraints.

*(Note: Detailed descriptions of each corpus's partitioning strategy, key widths, and fill policies are documented directly in the header docstrings of the respective `.py` files.)*

---

## Anatomy of a Variant Database

Every database file exports a `VARIANTS` dictionary mapping each supported gate type (`"AND"`, `"OR"`, `"XOR"`, `"XNOR"`, `"NAND"`, `"NOR"`) to a list of `LockedVariant` objects. Each `LockedVariant` encapsulates:

| Attribute | Description |
| :--- | :--- |
| `gate_type` | Base logic primitive (e.g., `"AND"`, `"OR"`, `"XOR"`). |
| `key_width` | Number of key bits ($k$) required by the variant. |
| `valid_key_map` | Mapping of primary input patterns to their corresponding valid key sequences (the core of IDKLL). |
| `expression` | Compact AST realizing the locked Boolean function over data inputs (`A`, `B`) and key inputs (`K1`, ..., `Kk`). |
| `partition_desc` | Human-readable summary of the input-partitioning strategy and key sequences. |
| `fill_strategy` | Policy used to populate invalid-key rows in the truth table (e.g., `complement`, `dontcare_min`). |

---

## Getting Started

### 1. Inspecting & Verifying a Dataset
Every corpus file includes a built-in self-test that verifies both core **IDKLL invariants** (functional correctness under the input-dependent key map, and the absence of any single static key that unlocks all inputs).

You can run any dataset file directly with Python 3:

```bash
python TwoLevels/CWS_Bench.py
```

This prints a summary of all variants per gate type, including key width (`k`), gate/operation cost, fill strategy, and verification status (`OK` / `FAIL`).

### 2. Using a Dataset in Your Locking Pipeline
To use a specific corpus with a GateLock-compatible locking script (or your own synthesis flow):

1. Select your desired corpus script from either `TwoLevels/` or `TwoInputGates/`.
2. Copy it into your project's locking directory and rename it to `Database.py` (or import `VARIANTS` directly from the module):
   ```python
   from TwoLevels.CWS_Bench import VARIANTS

   and_variants = VARIANTS["AND"]
   print(f"Loaded {len(and_variants)} locked AND variants.")
   ```

### 3. Customizing Variants
You can easily create custom locked-gate mappings by editing the `_generate_2input_variants()` function inside any database file. You can customize:
* **Key Widths & Sequences:** Adjust $k$ and the assigned valid key tuples.
* **Partition Types:** Switch between single-wire splits (`P_A`, `P_B`), parity partitions (`P_XOR`, `P_XNOR`), or exhaustive 4-way quadrant partitions (`P_4`).
* **Fill Policies:** Modify how unassigned/invalid key rows are populated in the truth table before minimization.

---

## Reference

The locked-gate constructions in these datasets are based on the GateLock (IDKLL) paradigm introduced in:

> V. S. Rathor, M. Singh, K. S. Sahoo, and S. P. Mohanty, *"GateLock: Input-Dependent Key-Based Locked Gates for SAT Resistant Logic Locking,"* IEEE Transactions on Very Large Scale Integration (VLSI) Systems (TVLSI), 2024. DOI: `10.1109/TVLSI.2023.3340350`
