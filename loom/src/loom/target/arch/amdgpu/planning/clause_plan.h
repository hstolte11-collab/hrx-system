// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU hardware S_CLAUSE memory-burst planner.
//
// Groups contiguous runs of homogeneous memory loads (VMEM, LDS, or SMEM)
// within a basic block into RDNA hardware S_CLAUSE bursts when no intervening
// wait/state insertion or physical-register hazard breaks the run.

#ifndef LOOM_TARGET_ARCH_AMDGPU_PLANNING_CLAUSE_PLAN_H_
#define LOOM_TARGET_ARCH_AMDGPU_PLANNING_CLAUSE_PLAN_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/target/arch/amdgpu/planning/address_state.h"
#include "loom/target/arch/amdgpu/planning/wait_packets.h"
#include "loom/target/arch/amdgpu/planning/wait_plan.h"
#include "loom/target/arch/amdgpu/planning/wait_states.h"

#ifdef __cplusplus
extern "C" {
#endif

// Maximum number of instructions grouped into a single hardware S_CLAUSE.
#define LOOM_AMDGPU_CLAUSE_MAX_INSTRUCTIONS 15u

// One planned S_CLAUSE insertion emitted immediately before the first load
// packet in a contiguous memory-load run.
typedef struct loom_amdgpu_clause_t {
  // Basic block containing the clause.
  uint16_t block_index;
  // Scheduled ordinal within |block_index| of the first load in the clause.
  uint32_t scheduled_ordinal;
  // Flat packet index of the first load in the clause.
  uint32_t first_packet_index;
  // Flat packet index of the last load in the clause (inclusive).
  uint32_t last_packet_index;
  // Encoded SIMM16 length_minus_one field (1..14, covering 2..15 loads).
  uint8_t length_minus_one;
} loom_amdgpu_clause_t;

// Planned hardware S_CLAUSE insertions in scheduled packet order.
typedef struct loom_amdgpu_clause_plan_t {
  // Schedule table this plan was built from.
  const loom_low_schedule_table_t* schedule;
  // Planned clauses in ascending scheduled packet order.
  const loom_amdgpu_clause_t* clauses;
  // Number of rows in |clauses|.
  iree_host_size_t clause_count;
} loom_amdgpu_clause_plan_t;

// Builds a hardware S_CLAUSE plan over the finalized native packet stream.
// Returns an empty plan on targets whose descriptor set has sopp.clause == 0.
iree_status_t loom_amdgpu_clause_plan_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_address_state_plan_t* address_state,
    const loom_amdgpu_wait_plan_t* wait_plan,
    const loom_amdgpu_wait_packet_plan_t* wait_packets,
    const loom_amdgpu_wait_state_plan_t* wait_states,
    iree_arena_allocator_t* arena, iree_arena_allocator_t* transient_arena,
    loom_amdgpu_clause_plan_t* out_plan);

// Consumes clause spans in packet order and returns whether a branch island
// may be inserted before |packet_index|. Islands are allowed before the first
// packet of a clause, but never inside (first_packet_index, last_packet_index].
bool loom_amdgpu_clause_plan_allows_island(
    const loom_amdgpu_clause_plan_t* plan, uint32_t packet_index,
    iree_host_size_t* span_cursor);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_PLANNING_CLAUSE_PLAN_H_
