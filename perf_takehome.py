"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_vliw(self, slots):
        """Pack slots into VLIW bundles respecting dependencies."""

        def get_dests(engine, slot):
            if engine in ("alu", "valu"):
                if slot[0] == "vbroadcast":
                    return set(range(slot[1], slot[1] + VLEN))
                elif slot[0] == "multiply_add":
                    return set(range(slot[1], slot[1] + VLEN))
                return set(range(slot[1], slot[1] + VLEN)) if engine == "valu" else {slot[1]}
            elif engine == "load":
                if slot[0] in ("const", "load"):
                    return {slot[1]}
                elif slot[0] == "load_offset":
                    return {slot[1] + slot[3]}
                elif slot[0] == "vload":
                    return set(range(slot[1], slot[1] + VLEN))
            elif engine == "flow":
                if slot[0] in ("select", "add_imm", "coreid"):
                    return {slot[1]}
                elif slot[0] == "vselect":
                    return set(range(slot[1], slot[1] + VLEN))
            return set()

        def get_srcs(engine, slot):
            srcs = set()
            if engine in ("alu", "valu"):
                if slot[0] == "vbroadcast":
                    srcs.add(slot[2])
                elif slot[0] == "multiply_add":
                    srcs.update(range(slot[2], slot[2] + VLEN))
                    srcs.update(range(slot[3], slot[3] + VLEN))
                    srcs.update(range(slot[4], slot[4] + VLEN))
                elif engine == "valu":
                    srcs.update(range(slot[2], slot[2] + VLEN))
                    srcs.update(range(slot[3], slot[3] + VLEN))
                else:
                    srcs.add(slot[2])
                    srcs.add(slot[3])
            elif engine == "load":
                if slot[0] == "load":
                    srcs.add(slot[2])
                elif slot[0] == "load_offset":
                    srcs.add(slot[2] + slot[3])
                elif slot[0] == "vload":
                    srcs.add(slot[2])
            elif engine == "store":
                if slot[0] == "store":
                    srcs.update([slot[1], slot[2]])
                elif slot[0] == "vstore":
                    srcs.add(slot[1])
                    srcs.update(range(slot[2], slot[2] + VLEN))
            elif engine == "flow":
                if slot[0] == "select":
                    srcs.update([slot[2], slot[3], slot[4]])
                elif slot[0] == "vselect":
                    srcs.update(range(slot[2], slot[2] + VLEN))
                    srcs.update(range(slot[3], slot[3] + VLEN))
                    srcs.update(range(slot[4], slot[4] + VLEN))
            return srcs

        n = len(slots)
        slot_info = [(get_dests(slots[i][0], slots[i][1]), get_srcs(slots[i][0], slots[i][1])) for i in range(n)]

        # Compute dependencies
        deps = [set() for _ in range(n)]
        for i in range(n):
            dests_i, srcs_i = slot_info[i]
            for j in range(i):
                dests_j, srcs_j = slot_info[j]
                if dests_j & srcs_i:  # RAW
                    deps[i].add(j)
                if dests_j & dests_i:  # WAW
                    deps[i].add(j)
                if srcs_j & dests_i:  # WAR
                    deps[i].add(j)

        instrs = []
        scheduled = set()

        while len(scheduled) < n:
            bundle = {}
            counts = {k: 0 for k in SLOT_LIMITS}
            dests_in_bundle = set()
            srcs_in_bundle = set()
            scheduled_this_cycle = []

            for i in range(n):
                if i in scheduled:
                    continue
                if not deps[i].issubset(scheduled):
                    continue

                engine, slot = slots[i]
                limit = SLOT_LIMITS.get(engine, 1)
                if counts[engine] >= limit:
                    continue

                dests_i, srcs_i = slot_info[i]
                if dests_in_bundle & srcs_i:
                    continue
                if dests_in_bundle & dests_i:
                    continue
                if srcs_in_bundle & dests_i:
                    continue

                if engine not in bundle:
                    bundle[engine] = []
                bundle[engine].append(slot)
                counts[engine] += 1
                dests_in_bundle.update(dests_i)
                srcs_in_bundle.update(srcs_i)
                scheduled_this_cycle.append(i)

            scheduled.update(scheduled_this_cycle)
            if bundle:
                instrs.append(bundle)
            elif len(scheduled) < n:
                raise RuntimeError("VLIW scheduler deadlock")

        return instrs

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Highly optimized vectorized kernel using walker-major ordering with
        software pipelining and VLIW packing.
        """
        # Load memory pointers - use separate temp addresses to enable parallelism
        init_vars = ["rounds", "n_nodes", "batch_size", "forest_height",
                     "forest_values_p", "inp_indices_p", "inp_values_p"]
        for v in init_vars:
            self.alloc_scratch(v, 1)

        # Allocate temp addresses for each init var
        init_tmp_addrs = [self.alloc_scratch(f"init_tmp_{i}") for i in range(len(init_vars))]

        # Build init with VLIW packing - all const loads can be parallel
        early_init_slots = []
        for i, v in enumerate(init_vars):
            early_init_slots.append(("load", ("const", init_tmp_addrs[i], i)))
        # Then all memory loads can be parallel (different destinations)
        for i, v in enumerate(init_vars):
            early_init_slots.append(("load", ("load", self.scratch[v], init_tmp_addrs[i])))

        early_init_instrs = self.build_vliw(early_init_slots)
        self.instrs.extend(early_init_instrs)

        # Now build the rest of init with VLIW packing
        init_slots = []

        # Constants - all can be parallel
        zero_const = self.alloc_scratch("zero_const")
        one_const = self.alloc_scratch("one_const")
        two_const = self.alloc_scratch("two_const")
        init_slots.append(("load", ("const", zero_const, 0)))
        init_slots.append(("load", ("const", one_const, 1)))
        init_slots.append(("load", ("const", two_const, 2)))
        self.const_map[0] = zero_const
        self.const_map[1] = one_const
        self.const_map[2] = two_const

        # Pre-allocate hash scalar constants (12 consts - 6 stages × 2)
        hash_scalar_consts = []
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            c1 = self.alloc_scratch(f"hc1_{hi}")
            c2 = self.alloc_scratch(f"hc2_{hi}")
            init_slots.append(("load", ("const", c1, val1)))
            init_slots.append(("load", ("const", c2, val3)))
            self.const_map[val1] = c1
            self.const_map[val3] = c2
            hash_scalar_consts.append((c1, c2))

        # Vector constants - depend on scalar consts
        vzero = self.alloc_scratch("vzero", VLEN)
        vone = self.alloc_scratch("vone", VLEN)
        vtwo = self.alloc_scratch("vtwo", VLEN)
        init_slots.append(("valu", ("vbroadcast", vzero, zero_const)))
        init_slots.append(("valu", ("vbroadcast", vone, one_const)))
        init_slots.append(("valu", ("vbroadcast", vtwo, two_const)))

        vn_nodes = self.alloc_scratch("vn_nodes", VLEN)
        init_slots.append(("valu", ("vbroadcast", vn_nodes, self.scratch["n_nodes"])))

        vforest_values_p = self.alloc_scratch("vforest_values_p", VLEN)
        init_slots.append(("valu", ("vbroadcast", vforest_values_p, self.scratch["forest_values_p"])))

        # Pre-broadcast hash constants
        hash_consts = []
        for hi, (c1, c2) in enumerate(hash_scalar_consts):
            vconst1 = self.alloc_scratch(f"vhash_c1_{hi}", VLEN)
            vconst2 = self.alloc_scratch(f"vhash_c2_{hi}", VLEN)
            init_slots.append(("valu", ("vbroadcast", vconst1, c1)))
            init_slots.append(("valu", ("vbroadcast", vconst2, c2)))
            hash_consts.append((vconst1, vconst2))

        # Pack remaining init with VLIW
        init_instrs = self.build_vliw(init_slots)
        self.instrs.extend(init_instrs)
        self.instrs.append({"flow": [("pause",)]})

        # Allocate streams - testing different counts
        N_STREAMS = 23
        n_vectors = batch_size // VLEN
        n_groups = (n_vectors + N_STREAMS - 1) // N_STREAMS

        streams = []
        for s in range(N_STREAMS):
            idx = self.alloc_scratch(f"vidx_{s}", VLEN)
            val = self.alloc_scratch(f"vval_{s}", VLEN)
            node_val = self.alloc_scratch(f"vnode_{s}", VLEN)  # Also reused for cmp result
            addr = self.alloc_scratch(f"vaddr_{s}", VLEN)
            htmp1 = self.alloc_scratch(f"vhtmp1_{s}", VLEN)
            htmp2 = self.alloc_scratch(f"vhtmp2_{s}", VLEN)
            # Reuse node_val for cmp since node is consumed before cmp is computed
            streams.append((idx, val, node_val, addr, htmp1, htmp2, node_val))

        # Pre-allocate all offset constants - collect slots but don't build yet
        offset_const_slots = []
        offset_const_addrs = {}
        for v in range(n_vectors):
            offset = v * VLEN
            if offset not in self.const_map:
                addr = self.alloc_scratch(f"offset_{v}")
                offset_const_slots.append(("load", ("const", addr, offset)))
                self.const_map[offset] = addr
            offset_const_addrs[v] = self.const_map[offset]

        # Start body with offset const loads to allow interleaving with initial address computations
        body = list(offset_const_slots)

        for group in range(n_groups):
            base_vec = group * N_STREAMS
            active = min(N_STREAMS, n_vectors - base_vec)

            # Load initial idx/val with pipelined address computation
            # Compute first stream's addresses
            vec_idx = base_vec
            offset_const = offset_const_addrs[vec_idx]
            idx, val, node_val, addr, htmp1, htmp2, vtmp_cmp = streams[0]
            body.append(("alu", ("+", addr, self.scratch["inp_indices_p"], offset_const)))
            body.append(("alu", ("+", htmp1, self.scratch["inp_values_p"], offset_const)))

            # Pipeline: compute stream s+1 addresses while loading stream s
            for s in range(active):
                curr = streams[s]
                # Compute next stream's addresses if it exists
                if s + 1 < active:
                    next_s = streams[s + 1]
                    next_vec_idx = base_vec + s + 1
                    next_offset = offset_const_addrs[next_vec_idx]
                    body.append(("alu", ("+", next_s[3], self.scratch["inp_indices_p"], next_offset)))
                    body.append(("alu", ("+", next_s[4], self.scratch["inp_values_p"], next_offset)))
                # Load current stream
                body.append(("load", ("vload", curr[0], curr[3])))
                body.append(("load", ("vload", curr[1], curr[4])))

            # Process all rounds (walker-major with pipelining)
            # Pipeline structure: overlap stream N's loads with stream N-1's compute
            # But also try to overlap across round boundaries
            for rnd in range(rounds):
                s0 = streams[0]

                if active == 1:
                    # Single stream - no pipelining possible
                    body.append(("valu", ("+", s0[3], s0[0], vforest_values_p)))
                    for lane in range(VLEN):
                        body.append(("load", ("load_offset", s0[2], s0[3], lane)))
                    # Compute
                    idx_l, val_l, node_l, addr_l, h1_l, h2_l, cmp_l = s0
                    body.append(("valu", ("^", val_l, val_l, node_l)))
                    for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
                        vconst1, vconst2 = hash_consts[hi]
                        body.append(("valu", (op1, h1_l, val_l, vconst1)))
                        body.append(("valu", (op3, h2_l, val_l, vconst2)))
                        body.append(("valu", (op2, val_l, h1_l, h2_l)))
                    body.append(("valu", ("%", h1_l, val_l, vtwo)))
                    body.append(("valu", ("+", h1_l, h1_l, vone)))
                    body.append(("valu", ("multiply_add", idx_l, idx_l, vtwo, h1_l)))
                    body.append(("valu", ("<", cmp_l, idx_l, vn_nodes)))
                    body.append(("flow", ("vselect", idx_l, cmp_l, idx_l, vzero)))
                else:
                    # Multiple streams - use software pipelining
                    # Compute addresses for streams 0 and 1 in parallel
                    s1 = streams[1]
                    body.append(("valu", ("+", s0[3], s0[0], vforest_values_p)))
                    body.append(("valu", ("+", s1[3], s1[0], vforest_values_p)))

                    # Load stream 0 data
                    for lane in range(VLEN):
                        body.append(("load", ("load_offset", s0[2], s0[3], lane)))

                    # Streams 1..N-1: pipeline compute with next stream's loads
                    for s in range(1, active):
                        curr = streams[s]
                        prev = streams[s-1]
                        idx_c, val_c, node_c, addr_c, h1_c, h2_c, cmp_c = curr
                        idx_p, val_p, node_p, addr_p, h1_p, h2_p, cmp_p = prev

                        # Compute addr for next stream (s+1) if it exists
                        if s + 1 < active:
                            next_s = streams[s+1]
                            body.append(("valu", ("+", next_s[3], next_s[0], vforest_values_p)))

                        body.append(("valu", ("^", val_p, val_p, node_p)))
                        body.append(("load", ("load_offset", node_c, addr_c, 0)))
                        body.append(("load", ("load_offset", node_c, addr_c, 1)))

                        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
                            vconst1, vconst2 = hash_consts[hi]
                            body.append(("valu", (op1, h1_p, val_p, vconst1)))
                            body.append(("valu", (op3, h2_p, val_p, vconst2)))
                            body.append(("valu", (op2, val_p, h1_p, h2_p)))
                            if hi < 3:
                                body.append(("load", ("load_offset", node_c, addr_c, 2 + hi*2)))
                                body.append(("load", ("load_offset", node_c, addr_c, 3 + hi*2)))

                        # Index update with multiply_add
                        body.append(("valu", ("%", h1_p, val_p, vtwo)))
                        body.append(("valu", ("+", h1_p, h1_p, vone)))
                        body.append(("valu", ("multiply_add", idx_p, idx_p, vtwo, h1_p)))
                        body.append(("valu", ("<", cmp_p, idx_p, vn_nodes)))
                        body.append(("flow", ("vselect", idx_p, cmp_p, idx_p, vzero)))

                    # Last stream compute
                    last = streams[active-1]
                    idx_l, val_l, node_l, addr_l, h1_l, h2_l, cmp_l = last
                    body.append(("valu", ("^", val_l, val_l, node_l)))
                    for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
                        vconst1, vconst2 = hash_consts[hi]
                        body.append(("valu", (op1, h1_l, val_l, vconst1)))
                        body.append(("valu", (op3, h2_l, val_l, vconst2)))
                        body.append(("valu", (op2, val_l, h1_l, h2_l)))
                    body.append(("valu", ("%", h1_l, val_l, vtwo)))
                    body.append(("valu", ("+", h1_l, h1_l, vone)))
                    body.append(("valu", ("multiply_add", idx_l, idx_l, vtwo, h1_l)))
                    body.append(("valu", ("<", cmp_l, idx_l, vn_nodes)))
                    body.append(("flow", ("vselect", idx_l, cmp_l, idx_l, vzero)))

            # Store final idx/val - interleave stores for idx and val
            for s in range(active):
                vec_idx = base_vec + s
                offset_const = offset_const_addrs[vec_idx]
                idx, val, node_val, addr, htmp1, htmp2, vtmp_cmp = streams[s]
                body.append(("alu", ("+", addr, self.scratch["inp_indices_p"], offset_const)))
                body.append(("alu", ("+", htmp1, self.scratch["inp_values_p"], offset_const)))
            for s in range(active):
                idx, val, node_val, addr, htmp1, htmp2, vtmp_cmp = streams[s]
                body.append(("store", ("vstore", addr, idx)))
                body.append(("store", ("vstore", htmp1, val)))

        body_instrs = self.build_vliw(body)
        self.instrs.extend(body_instrs)
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


if __name__ == "__main__":
    unittest.main()
