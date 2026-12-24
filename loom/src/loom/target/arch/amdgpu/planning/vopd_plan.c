// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/vopd_plan.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/packet.h"
#include "loom/ir/ir.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amdgpu/encoding/encoding.h"
#include "loom/target/arch/amdgpu/facts.h"
#include "loom/target/arch/amdgpu/planning/descriptor_semantics.h"
#include "loom/target/arch/amdgpu/planning/matrix_coexecution.h"
#include "loom/target/arch/amdgpu/planning/structural_packet.h"
#include "loom/target/arch/amdgpu/planning/trans_result_window.h"
#include "loom/target/arch/amdgpu/planning/vopd_data.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"
#include "loom/target/arch/amdgpu/target_info.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

typedef struct loom_amdgpu_vopd_pair_analysis_t {
  // Decoded first component facts.
  loom_amdgpu_vopd_candidate_component_t first_component;
  // True if the first packet decoded as a supported VOPD component form.
  bool first_eligible;
  // Decoded second component facts.
  loom_amdgpu_vopd_candidate_component_t second_component;
  // True if the second packet decoded as a supported VOPD component form.
  bool second_eligible;
  // Candidate pair facts populated when both components can be paired.
  loom_amdgpu_vopd_candidate_pair_t candidate;
  // True if the adjacent packets satisfy VOPD pair legality.
  bool matched;
  // Stable rejection reason when |matched| is false.
  loom_amdgpu_vopd_rejection_reason_t rejection_reason;
  // Failed physical register constraints when rejected for that reason.
  loom_amdgpu_vopd_register_constraint_flags_t register_constraint_flags;
} loom_amdgpu_vopd_pair_analysis_t;

typedef struct loom_amdgpu_vopd_visible_packet_t {
  // Final scheduled packet.
  loom_low_packet_view_t packet;
  // Native facts for a structural packet. Descriptor packets leave this zero.
  loom_amdgpu_structural_packet_info_t structural;
} loom_amdgpu_vopd_visible_packet_t;

typedef enum loom_amdgpu_vopd_packet_flag_bits_e {
  // Packet has a non-hoistable address-state insertion (e.g. s_set_vgpr_msb).
  LOOM_AMDGPU_VOPD_PACKET_FLAG_ADDRESS_STATE_BLOCKED = 1u << 0,
  // Packet has a planned wait packet before it (may be hoisted if memory-only).
  LOOM_AMDGPU_VOPD_PACKET_FLAG_WAIT_PACKET_BLOCKED = 1u << 1,
  // Packet has a non-hoistable ALU depctr wait packet before it.
  LOOM_AMDGPU_VOPD_PACKET_FLAG_ALU_WAIT_BLOCKED = 1u << 2,
  // Packet has a planned ALU depctr wait before it.
  LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANS_RESULT_CLEAR = 1u << 3,
  // Packet forwards dependencies without materializing a target packet.
  LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANSPARENT = 1u << 4,
} loom_amdgpu_vopd_packet_flag_bits_t;
typedef uint8_t loom_amdgpu_vopd_packet_flags_t;

#define LOOM_AMDGPU_VOPD_PACKET_FLAG_INSERTION_BLOCKED           (LOOM_AMDGPU_VOPD_PACKET_FLAG_ADDRESS_STATE_BLOCKED |           LOOM_AMDGPU_VOPD_PACKET_FLAG_WAIT_PACKET_BLOCKED |             LOOM_AMDGPU_VOPD_PACKET_FLAG_ALU_WAIT_BLOCKED)

typedef struct loom_amdgpu_vopd_plan_builder_t {
  // Schedule table being analyzed.
  const loom_low_schedule_table_t* schedule;
  // Allocation table supplying physical register assignments.
  const loom_low_allocation_table_t* allocation;
  // Processor properties for architecture-specific packetization hazards.
  const loom_amdgpu_processor_properties_t* processor_properties;
  // Optional address-state transitions that block second-component fusion.
  const loom_amdgpu_address_state_plan_t* address_state;
  // Logical wait decisions that may elide authored packets or hoist waits.
  loom_amdgpu_wait_plan_t* wait_plan;
  // Lazily cloned mutable copy of |wait_plan->actions| when hoisting occurs.
  loom_amdgpu_wait_plan_action_t* mutable_wait_actions;
  // Optional output flag set when any wait action is hoisted across a VOPD pair.
  bool* out_wait_plan_modified;
  // Optional planned wait packets that block second-component fusion.
  const loom_amdgpu_wait_packet_plan_t* wait_packets;
  // Exact fixed-state contracts for direct callees.
  loom_amdgpu_call_state_provider_t call_states;
  // Arena owning exact-size tables retained by the completed plan.
  iree_arena_allocator_t* arena;
  // Arena owning analysis scratch discarded after packet-plan construction.
  iree_arena_allocator_t* transient_arena;
  // Optional matrix coexecution consumer of final native packetization.
  loom_amdgpu_matrix_coexecution_t* matrix_coexecution;
  // Descriptor-ordinal-indexed VOPD component rule index + 1 rows.
  const uint8_t* component_rule_lookup;
  // Number of rows in |component_rule_lookup|.
  iree_host_size_t component_rule_lookup_count;
  // Per-scheduled-packet private planner flags.
  loom_amdgpu_vopd_packet_flags_t* packet_flags;
  // True when the target requires VALU/TRANS result-window tracking.
  bool tracks_trans_result_windows;
  // Active GFX11 transcendental-result windows by physical VGPR.
  loom_amdgpu_trans_result_window_t trans_result_window;
  // Output VOPD pair records.
  loom_amdgpu_vopd_pair_t* pairs;
  // Number of populated VOPD pair records.
  iree_host_size_t pair_count;
  // Allocated VOPD pair capacity.
  iree_host_size_t pair_capacity;
  // Whether rejected-pair diagnostics were requested by the caller.
  bool captures_rejections;
  // Output rejected adjacent VOPD candidates.
  loom_amdgpu_vopd_rejection_t* rejections;
  // Number of populated VOPD rejection records.
  iree_host_size_t rejection_count;
  // Allocated VOPD rejection capacity.
  iree_host_size_t rejection_capacity;
  // Output per-packet membership records.
  loom_amdgpu_vopd_packet_t* packets;
} loom_amdgpu_vopd_plan_builder_t;

static const loom_amdgpu_vopd_component_info_t*
loom_amdgpu_vopd_component_info_for_reason(
    loom_amdgpu_vopd_pair_reason_t reason) {
  if (reason >=
      IREE_ARRAYSIZE(
          loom_amdgpu_vopd_component_info_indices_by_same_op_reason)) {
    return NULL;
  }
  const uint8_t index =
      loom_amdgpu_vopd_component_info_indices_by_same_op_reason[reason];
  return index ? &loom_amdgpu_vopd_component_infos[index - 1] : NULL;
}

iree_string_view_t loom_amdgpu_vopd_packet_role_name(
    loom_amdgpu_vopd_packet_role_t role) {
  switch (role) {
    case LOOM_AMDGPU_VOPD_PACKET_ROLE_NONE:
      return IREE_SV("none");
    case LOOM_AMDGPU_VOPD_PACKET_ROLE_FIRST:
      return IREE_SV("first");
    case LOOM_AMDGPU_VOPD_PACKET_ROLE_SECOND:
      return IREE_SV("second");
    default:
      return IREE_SV("unknown");
  }
}

iree_string_view_t loom_amdgpu_vopd_pair_reason_name(
    loom_amdgpu_vopd_pair_reason_t reason) {
  if (reason == LOOM_AMDGPU_VOPD_PAIR_REASON_MIXED_COMPONENTS) {
    return IREE_SV("mixed_components");
  }
  const loom_amdgpu_vopd_component_info_t* info =
      loom_amdgpu_vopd_component_info_for_reason(reason);
  return info != NULL ? info->same_op_reason_name : IREE_SV("unknown");
}

iree_string_view_t loom_amdgpu_vopd_rejection_reason_name(
    loom_amdgpu_vopd_rejection_reason_t reason) {
  switch (reason) {
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_COMPONENT_OPCODE_MISMATCH:
      return IREE_SV("component_opcode_mismatch");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_FIRST_RESULT_USED_BY_SECOND:
      return IREE_SV("first_result_used_by_second");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_LITERAL_MISMATCH:
      return IREE_SV("literal_mismatch");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_REGISTER_CONSTRAINTS:
      return IREE_SV("register_constraints");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_SECOND_PACKET_HAS_INSERTION:
      return IREE_SV("second_packet_has_insertion");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_TRANS_RESULT_WINDOW:
      return IREE_SV("trans_result_window");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_DELAY_ALU_UNPROFITABLE:
      return IREE_SV("delay_alu_unprofitable");
    case LOOM_AMDGPU_VOPD_REJECTION_REASON_UNKNOWN:
    default:
      return IREE_SV("unknown");
  }
}

typedef struct loom_amdgpu_vopd_register_constraint_flag_name_t {
  // Register constraint represented by this row.
  loom_amdgpu_vopd_register_constraint_flags_t flag;
  // Stable JSON spelling for flag.
  iree_string_view_t name;
} loom_amdgpu_vopd_register_constraint_flag_name_t;

static const loom_amdgpu_vopd_register_constraint_flag_name_t
    kVopdRegisterConstraintFlagNames[] = {
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_DESTINATION_PARITY,
         IREE_SVL("destination_parity")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_SRC0_BANK,
         IREE_SVL("src0_bank")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_VSRC1_BANK,
         IREE_SVL("vsrc1_bank")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_SRC2_BANK,
         IREE_SVL("src2_bank")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_X_DESTINATION_Y_SRC0,
         IREE_SVL("x_destination_y_src0_alias")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_X_DESTINATION_Y_VSRC1,
         IREE_SVL("x_destination_y_vsrc1_alias")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_Y_DESTINATION_X_SRC0,
         IREE_SVL("y_destination_x_src0_alias")},
        {LOOM_AMDGPU_VOPD_REGISTER_CONSTRAINT_FLAG_Y_DESTINATION_X_VSRC1,
         IREE_SVL("y_destination_x_vsrc1_alias")},
};

static iree_string_view_t loom_amdgpu_vopd_op_name(uint16_t op) {
  const loom_amdgpu_vopd_component_info_t* info =
      loom_amdgpu_vopd_component_info_for_op(op);
  return info != NULL ? info->op_name : IREE_SV("unknown");
}

const loom_amdgpu_vopd_packet_t* loom_amdgpu_vopd_plan_packet_at(
    const loom_amdgpu_vopd_plan_t* plan, iree_host_size_t packet_index) {
  if (plan == NULL || plan->packets == NULL ||
      packet_index >= plan->packet_count) {
    return NULL;
  }
  const loom_amdgpu_vopd_packet_t* packet = &plan->packets[packet_index];
  return packet->role == LOOM_AMDGPU_VOPD_PACKET_ROLE_NONE ? NULL : packet;
}

static const uint8_t* loom_amdgpu_vopd_component_lookup_for_descriptor_set(
    const loom_low_descriptor_set_t* descriptor_set,
    iree_host_size_t* out_lookup_count) {
  *out_lookup_count = 0;
  if (descriptor_set == NULL) {
    return NULL;
  }
  const uint16_t descriptor_set_ordinal =
      descriptor_set->descriptor_set_ordinal;
  const loom_amdgpu_vopd_component_descriptor_lookup_range_t* range =
      &loom_amdgpu_vopd_component_descriptor_lookup_ranges
          [descriptor_set_ordinal];
  if (range->descriptor_lookup_count == 0) {
    return NULL;
  }
  *out_lookup_count = range->descriptor_lookup_count;
  return &loom_amdgpu_vopd_component_descriptor_lookups
      [range->first_descriptor_lookup];
}

static const loom_amdgpu_vopd_component_rule_t*
loom_amdgpu_vopd_component_rule_for_descriptor_ordinal(
    const uint8_t* descriptor_lookup, iree_host_size_t descriptor_lookup_count,
    uint32_t descriptor_ordinal) {
  if (descriptor_lookup == NULL ||
      descriptor_ordinal >= descriptor_lookup_count) {
    return NULL;
  }
  const uint8_t rule_index_plus_one = descriptor_lookup[descriptor_ordinal];
  if (rule_index_plus_one == 0) {
    return NULL;
  }
  const uint8_t rule_index = (uint8_t)(rule_index_plus_one - 1);
  return &loom_amdgpu_vopd_component_rules[rule_index];
}

static const loom_amdgpu_vopd_pair_affinity_row_t*
loom_amdgpu_vopd_pair_affinities_for_descriptor_set(
    const loom_low_descriptor_set_t* descriptor_set,
    iree_host_size_t* out_pair_affinity_count) {
  *out_pair_affinity_count = 0;
  if (descriptor_set == NULL) {
    return NULL;
  }
  const uint16_t descriptor_set_ordinal =
      descriptor_set->descriptor_set_ordinal;
  const loom_amdgpu_vopd_pair_affinity_range_t* range =
      &loom_amdgpu_vopd_pair_affinity_ranges[descriptor_set_ordinal];
  if (range->pair_affinity_count == 0) {
    return NULL;
  }
  *out_pair_affinity_count = range->pair_affinity_count;
  return &loom_amdgpu_vopd_pair_affinities[range->first_pair_affinity];
}

static bool loom_amdgpu_vopd_descriptor_set_supports_packetization(
    const loom_low_descriptor_set_t* descriptor_set) {
  const loom_amdgpu_descriptor_set_info_t* descriptor_set_info =
      descriptor_set != NULL ? loom_amdgpu_target_info_descriptor_set_at(
                                   descriptor_set->descriptor_set_ordinal)
                             : NULL;
  return loom_amdgpu_descriptor_set_info_supports_vopd(descriptor_set_info);
}

static bool loom_amdgpu_vopd_target_supports_base_vopd(
    const loom_low_resolved_target_t* target) {
  const loom_low_descriptor_set_t* descriptor_set =
      target != NULL ? target->descriptor_set : NULL;
  if (descriptor_set == NULL ||
      descriptor_set->target_stable_id != LOOM_AMDGPU_TARGET_STABLE_ID) {
    return false;
  }
  if (loom_low_resolved_target_bundle(target)->snapshot->subgroup_size != 32) {
    return false;
  }
  return loom_amdgpu_vopd_descriptor_set_supports_packetization(descriptor_set);
}

iree_status_t loom_amdgpu_vopd_build_schedule_pair_affinities(
    const loom_low_resolved_target_t* target, iree_arena_allocator_t* arena,
    loom_low_schedule_pair_affinity_list_t* out_affinities) {
  *out_affinities = loom_low_schedule_pair_affinity_list_empty();
  if (target == NULL || target->descriptor_set == NULL || arena == NULL ||
      !loom_amdgpu_vopd_target_supports_base_vopd(target)) {
    return iree_ok_status();
  }
  const loom_low_descriptor_set_t* descriptor_set = target->descriptor_set;

  iree_host_size_t affinity_count = 0;
  const loom_amdgpu_vopd_pair_affinity_row_t* rows =
      loom_amdgpu_vopd_pair_affinities_for_descriptor_set(descriptor_set,
                                                          &affinity_count);
  if (affinity_count == 0) {
    return iree_ok_status();
  }

  loom_low_schedule_pair_affinity_t* affinities = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, affinity_count, sizeof(*affinities), (void**)&affinities));
  for (iree_host_size_t i = 0; i < affinity_count; ++i) {
    const loom_amdgpu_vopd_pair_affinity_row_t* row = &rows[i];
    const loom_low_descriptor_t* first_descriptor =
        loom_low_descriptor_set_descriptor_at(descriptor_set,
                                              row->first_descriptor_ordinal);
    const loom_low_descriptor_t* second_descriptor =
        loom_low_descriptor_set_descriptor_at(descriptor_set,
                                              row->second_descriptor_ordinal);
    IREE_ASSERT(first_descriptor != NULL);
    IREE_ASSERT(second_descriptor != NULL);
    affinities[i] = (loom_low_schedule_pair_affinity_t){
        .first_descriptor = first_descriptor,
        .second_descriptor = second_descriptor,
        .priority = row->priority,
        .placement_recipe_index = row->placement_recipe_index_plus_one,
    };
  }
  *out_affinities = (loom_low_schedule_pair_affinity_list_t){
      .values = affinities,
      .count = affinity_count,
      .placement_recipes = loom_amdgpu_vopd_pair_placement_recipes,
      .placement_recipe_count = loom_amdgpu_vopd_pair_placement_recipe_count,
  };
  return iree_ok_status();
}

static uint32_t loom_amdgpu_vopd_packet_index_for_insertion(
    const loom_low_schedule_table_t* schedule, uint32_t block_index,
    uint32_t scheduled_ordinal) {
  IREE_ASSERT_LT(block_index, schedule->block_count);
  const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
  const uint32_t packet_index = block->scheduled_node_start + scheduled_ordinal;
  IREE_ASSERT_LT(packet_index, schedule->scheduled_node_count);
  return packet_index;
}

static void loom_amdgpu_vopd_mark_address_state_insertions(
    loom_amdgpu_vopd_plan_builder_t* builder) {
  if (builder->address_state == NULL) {
    return;
  }
  for (iree_host_size_t i = 0; i < builder->address_state->transition_count;
       ++i) {
    const loom_amdgpu_address_state_transition_t* transition =
        &builder->address_state->transitions[i];
    const uint32_t packet_index = loom_amdgpu_vopd_packet_index_for_insertion(
        builder->schedule, transition->block_index,
        transition->scheduled_ordinal);
    builder->packet_flags[packet_index] |=
        LOOM_AMDGPU_VOPD_PACKET_FLAG_ADDRESS_STATE_BLOCKED;
  }
}

static void loom_amdgpu_vopd_mark_wait_packet_insertions(
    loom_amdgpu_vopd_plan_builder_t* builder) {
  if (builder->wait_packets == NULL) {
    return;
  }
  for (iree_host_size_t i = 0; i < builder->wait_packets->packet_count; ++i) {
    const loom_amdgpu_wait_packet_t* wait_packet =
        &builder->wait_packets->packets[i];
    const uint32_t packet_index = loom_amdgpu_vopd_packet_index_for_insertion(
        builder->schedule, wait_packet->block_index,
        wait_packet->scheduled_ordinal);
    builder->packet_flags[packet_index] |=
        LOOM_AMDGPU_VOPD_PACKET_FLAG_WAIT_PACKET_BLOCKED;
    if (iree_any_bit_set(wait_packet->counter_mask,
                         LOOM_AMDGPU_WAIT_COUNTER_MASK_ALU)) {
      builder->packet_flags[packet_index] |=
          LOOM_AMDGPU_VOPD_PACKET_FLAG_ALU_WAIT_BLOCKED |
          LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANS_RESULT_CLEAR;
    }
  }
}

// Attempts to hoist pure memory counter waits from |second| onto |first| so
// the two pure VALU packets can fuse into a single VOPD instruction.
// Semantically safe because |first| is a VOPD VALU instruction with zero
// memory/counter side effects, and no native instructions sit between |first|
// and |second|.
static iree_status_t loom_amdgpu_vopd_try_hoist_memory_waits(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* first, const loom_low_packet_view_t* second,
    bool* out_hoisted) {
  *out_hoisted = false;
  if (builder->wait_plan == NULL || builder->out_wait_plan_modified == NULL ||
      builder->wait_plan->action_count == 0) {
    return iree_ok_status();
  }
  const uint32_t block_index = second->node->block_index;
  const uint32_t first_ordinal = first->node->scheduled_ordinal;
  const uint32_t second_ordinal = second->node->scheduled_ordinal;
  IREE_ASSERT_EQ(first->node->block_index, block_index);
  IREE_ASSERT_LT(first_ordinal, second_ordinal);

  const loom_amdgpu_wait_plan_action_t* actions =
      builder->mutable_wait_actions != NULL ? builder->mutable_wait_actions
                                            : builder->wait_plan->actions;
  const iree_host_size_t action_count = builder->wait_plan->action_count;

  // Locate the contiguous range of actions at (block_index, second_ordinal)
  // and the insertion point right after any existing actions at first_ordinal.
  iree_host_size_t second_start = action_count;
  iree_host_size_t second_end = action_count;
  iree_host_size_t insert_pos = action_count;
  for (iree_host_size_t i = 0; i < action_count; ++i) {
    const loom_amdgpu_wait_plan_action_t* a = &actions[i];
    if (a->block_index < block_index ||
        (a->block_index == block_index &&
         a->scheduled_ordinal <= first_ordinal)) {
      insert_pos = i + 1;
    }
    if (a->block_index == block_index &&
        a->scheduled_ordinal == second_ordinal) {
      if (second_start == action_count) {
        second_start = i;
      }
      second_end = i + 1;
      if (a->kind != LOOM_AMDGPU_WAIT_PLAN_ACTION_PLANNED ||
          a->counter_id == LOOM_AMDGPU_WAIT_COUNTER_ALU) {
        return iree_ok_status();
      }
    }
  }
  if (second_start == action_count) {
    return iree_ok_status();
  }
  if (insert_pos == action_count) {
    insert_pos = 0;
  }
  // Ensure any actions strictly between first and second are non-materialized.
  for (iree_host_size_t i = insert_pos; i < second_start; ++i) {
    if (actions[i].kind == LOOM_AMDGPU_WAIT_PLAN_ACTION_PLANNED) {
      return iree_ok_status();
    }
  }
  // Cost-model gate: NEVER hoist a blocking memory wait ahead of an
  // independent ready |first| unless |first| already waits at least as tightly.
  uint16_t first_target[LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT + 1];
  for (uint32_t c = 0; c <= LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT; ++c) {
    first_target[c] = UINT16_MAX;
  }
  for (iree_host_size_t i = 0; i < insert_pos; ++i) {
    const loom_amdgpu_wait_plan_action_t* a = &actions[i];
    if (a->block_index != block_index ||
        a->scheduled_ordinal != first_ordinal ||
        a->kind != LOOM_AMDGPU_WAIT_PLAN_ACTION_PLANNED ||
        a->counter_id > LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT) {
      continue;
    }
    if (a->target_count < first_target[a->counter_id]) {
      first_target[a->counter_id] = a->target_count;
    }
  }
  for (iree_host_size_t i = second_start; i < second_end; ++i) {
    const loom_amdgpu_wait_plan_action_t* a = &actions[i];
    if (a->counter_id > LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT ||
        first_target[a->counter_id] == UINT16_MAX ||
        a->target_count < first_target[a->counter_id]) {
      return iree_ok_status();
    }
  }

  // Lazily clone actions array into builder->arena on first hoist.
  if (builder->mutable_wait_actions == NULL) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->arena, action_count, sizeof(*builder->mutable_wait_actions),
        (void**)&builder->mutable_wait_actions));
    memcpy(builder->mutable_wait_actions, builder->wait_plan->actions,
           action_count * sizeof(*builder->mutable_wait_actions));
    builder->wait_plan->actions = builder->mutable_wait_actions;
  }

  const iree_host_size_t hoist_count = second_end - second_start;
  for (iree_host_size_t i = second_start; i < second_end; ++i) {
    builder->mutable_wait_actions[i].block_index = block_index;
    builder->mutable_wait_actions[i].node_index = first->node_index;
    builder->mutable_wait_actions[i].scheduled_ordinal = first_ordinal;
  }
  if (insert_pos < second_start) {
    // Rotate [second_start..second_end) before [insert_pos..second_start)
    // to keep wait_plan->actions strictly sorted by (block, ordinal).
    loom_amdgpu_wait_plan_action_t* temp = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->transient_arena, hoist_count, sizeof(*temp), (void**)&temp));
    memcpy(temp, &builder->mutable_wait_actions[second_start],
           hoist_count * sizeof(*temp));
    memmove(&builder->mutable_wait_actions[insert_pos + hoist_count],
            &builder->mutable_wait_actions[insert_pos],
            (second_start - insert_pos) * sizeof(*temp));
    memcpy(&builder->mutable_wait_actions[insert_pos], temp,
           hoist_count * sizeof(*temp));
  }
  *builder->out_wait_plan_modified = true;
  *out_hoisted = true;
  return iree_ok_status();
}

static loom_amdgpu_vopd_visible_packet_t loom_amdgpu_vopd_classify_packet(
    loom_amdgpu_vopd_plan_builder_t* builder, iree_host_size_t packet_index) {
  loom_amdgpu_vopd_visible_packet_t visible = {
      .packet = loom_low_packet_at(builder->schedule, packet_index),
  };
  loom_amdgpu_vopd_packet_flags_t* packet_flags =
      &builder->packet_flags[packet_index];
  if (loom_amdgpu_wait_plan_elides_node(builder->wait_plan,
                                        visible.packet.node_index)) {
    if (!iree_any_bit_set(*packet_flags,
                          LOOM_AMDGPU_VOPD_PACKET_FLAG_INSERTION_BLOCKED)) {
      *packet_flags |= LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANSPARENT;
    }
    return visible;
  }
  if (visible.packet.descriptor == NULL) {
    visible.structural = loom_amdgpu_structural_packet_analyze(
        builder->schedule, builder->allocation, visible.packet.node_index, 0);
    if (!iree_any_bit_set(*packet_flags,
                          LOOM_AMDGPU_VOPD_PACKET_FLAG_INSERTION_BLOCKED) &&
        iree_any_bit_set(
            visible.structural.flags,
            LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES) &&
        !iree_any_bit_set(visible.structural.flags,
                          LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES)) {
      *packet_flags |= LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANSPARENT;
    }
  }
  return visible;
}

static iree_status_t loom_amdgpu_vopd_plan_initialize_trans_result_guard(
    loom_amdgpu_vopd_plan_builder_t* builder) {
  if (loom_amdgpu_trans_result_window_is_initialized(
          &builder->trans_result_window)) {
    return iree_ok_status();
  }
  const iree_host_size_t vgpr_count =
      builder->allocation->physical_extents
          .ends_by_reg_class[LOOM_AMDGPU_REG_CLASS_ID_VGPR];
  return loom_amdgpu_trans_result_window_initialize(
      vgpr_count, /*flags=*/0, builder->transient_arena,
      &builder->trans_result_window);
}

static iree_status_t loom_amdgpu_vopd_plan_allocate(
    loom_amdgpu_vopd_plan_builder_t* builder) {
  const iree_host_size_t packet_count = builder->schedule->scheduled_node_count;
  builder->pair_capacity = packet_count / 2;
  builder->rejection_capacity =
      builder->captures_rejections && packet_count != 0 ? packet_count - 1 : 0;
  if (builder->pair_capacity > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AMDGPU VOPD pair capacity exceeds 32-bit index "
                            "range");
  }
  if (packet_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->transient_arena, packet_count, sizeof(*builder->packets),
        (void**)&builder->packets));
    for (iree_host_size_t i = 0; i < packet_count; ++i) {
      builder->packets[i] = (loom_amdgpu_vopd_packet_t){
          .role = LOOM_AMDGPU_VOPD_PACKET_ROLE_NONE,
          .pair_index = LOOM_AMDGPU_VOPD_PAIR_NONE,
      };
    }
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->transient_arena, packet_count, sizeof(*builder->packet_flags),
        (void**)&builder->packet_flags));
    memset(builder->packet_flags, 0,
           packet_count * sizeof(*builder->packet_flags));
  }
  if (builder->pair_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->transient_arena, builder->pair_capacity,
        sizeof(*builder->pairs), (void**)&builder->pairs));
  }
  if (builder->rejection_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->arena, builder->rejection_capacity,
        sizeof(*builder->rejections), (void**)&builder->rejections));
  }
  loom_amdgpu_vopd_mark_address_state_insertions(builder);
  loom_amdgpu_vopd_mark_wait_packet_insertions(builder);
  return iree_ok_status();
}

static bool loom_amdgpu_vopd_assignment_single_physical_vgpr(
    const loom_low_allocation_assignment_t* assignment,
    uint16_t* out_register) {
  *out_register = 0;
  if (assignment == NULL ||
      assignment->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      assignment->descriptor_reg_class_id != LOOM_AMDGPU_REG_CLASS_ID_VGPR ||
      assignment->location_count != 1 || assignment->location_base > 255) {
    return false;
  }
  *out_register = (uint16_t)assignment->location_base;
  return true;
}

static bool loom_amdgpu_vopd_assignments_match(
    const loom_low_allocation_assignment_t* lhs,
    const loom_low_allocation_assignment_t* rhs) {
  return lhs != NULL && rhs != NULL &&
         lhs->location_kind == rhs->location_kind &&
         lhs->descriptor_reg_class_id == rhs->descriptor_reg_class_id &&
         lhs->location_base == rhs->location_base &&
         lhs->location_count == rhs->location_count;
}

static bool loom_amdgpu_vopd_has_trans_result_guard(
    const loom_amdgpu_vopd_plan_builder_t* builder) {
  return loom_amdgpu_trans_result_window_is_initialized(
      &builder->trans_result_window);
}

static bool loom_amdgpu_vopd_has_active_trans_result_window(
    const loom_amdgpu_vopd_plan_builder_t* builder) {
  return loom_amdgpu_trans_result_window_has_active(
      &builder->trans_result_window);
}

static void loom_amdgpu_vopd_clear_trans_result_packet_results(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet) {
  if (!loom_amdgpu_vopd_has_trans_result_guard(builder) ||
      packet->node->op == NULL) {
    return;
  }
  const loom_op_t* op = packet->node->op;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_packet_result_assignment(builder->allocation, packet, i);
    loom_amdgpu_trans_result_window_clear_assignment(
        &builder->trans_result_window, assignment);
  }
}

static void loom_amdgpu_vopd_record_trans_result_packet_results(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet) {
  if (!loom_amdgpu_vopd_has_trans_result_guard(builder) ||
      packet->node->op == NULL) {
    return;
  }
  const loom_op_t* op = packet->node->op;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_packet_result_assignment(builder->allocation, packet, i);
    loom_amdgpu_trans_result_window_record_assignment(
        &builder->trans_result_window, assignment, /*origin=*/0);
  }
}

static void loom_amdgpu_vopd_apply_trans_result_insertion(
    loom_amdgpu_vopd_plan_builder_t* builder, iree_host_size_t packet_index) {
  if (!loom_amdgpu_vopd_has_trans_result_guard(builder) ||
      builder->packet_flags == NULL ||
      !iree_any_bit_set(builder->packet_flags[packet_index],
                        LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANS_RESULT_CLEAR)) {
    return;
  }
  loom_amdgpu_trans_result_window_clear(&builder->trans_result_window);
}

static loom_amdgpu_trans_result_packet_flags_t
loom_amdgpu_vopd_trans_result_packet_flags(
    loom_amdgpu_descriptor_traits_t descriptor_traits) {
  loom_amdgpu_trans_result_packet_flags_t packet_flags = 0;
  if (iree_any_bit_set(descriptor_traits,
                       LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_ALU)) {
    packet_flags |= LOOM_AMDGPU_TRANS_RESULT_PACKET_FLAG_VECTOR_ALU;
  }
  if (iree_any_bit_set(descriptor_traits,
                       LOOM_AMDGPU_DESCRIPTOR_TRAIT_TRANSCENDENTAL)) {
    packet_flags |= LOOM_AMDGPU_TRANS_RESULT_PACKET_FLAG_TRANSCENDENTAL;
  }
  return packet_flags;
}

static iree_status_t loom_amdgpu_vopd_advance_trans_result_packet(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet) {
  if (!builder->tracks_trans_result_windows) {
    return iree_ok_status();
  }
  const loom_low_descriptor_set_t* descriptor_set =
      builder->schedule->target.descriptor_set;
  const loom_amdgpu_descriptor_traits_t descriptor_traits =
      loom_amdgpu_descriptor_traits(descriptor_set, packet->descriptor);
  const bool is_transcendental = iree_any_bit_set(
      descriptor_traits, LOOM_AMDGPU_DESCRIPTOR_TRAIT_TRANSCENDENTAL);
  if (is_transcendental && !loom_amdgpu_vopd_has_trans_result_guard(builder)) {
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_vopd_plan_initialize_trans_result_guard(builder));
  }
  if (!loom_amdgpu_vopd_has_trans_result_guard(builder)) {
    return iree_ok_status();
  }
  if (iree_any_bit_set(descriptor_traits,
                       LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_MEMORY)) {
    loom_amdgpu_trans_result_window_clear(&builder->trans_result_window);
  }
  loom_amdgpu_trans_result_window_advance(
      &builder->trans_result_window,
      loom_amdgpu_vopd_trans_result_packet_flags(descriptor_traits));
  loom_amdgpu_vopd_clear_trans_result_packet_results(builder, packet);
  if (is_transcendental) {
    loom_amdgpu_vopd_record_trans_result_packet_results(builder, packet);
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_vopd_advance_trans_result_pair(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* first, const loom_low_packet_view_t* second) {
  if (!builder->tracks_trans_result_windows) {
    return iree_ok_status();
  }
  const loom_low_descriptor_set_t* descriptor_set =
      builder->schedule->target.descriptor_set;
  const loom_amdgpu_descriptor_traits_t first_traits =
      loom_amdgpu_descriptor_traits(descriptor_set, first->descriptor);
  const loom_amdgpu_descriptor_traits_t second_traits =
      loom_amdgpu_descriptor_traits(descriptor_set, second->descriptor);
  const bool first_trans = iree_any_bit_set(
      first_traits, LOOM_AMDGPU_DESCRIPTOR_TRAIT_TRANSCENDENTAL);
  const bool second_trans = iree_any_bit_set(
      second_traits, LOOM_AMDGPU_DESCRIPTOR_TRAIT_TRANSCENDENTAL);
  if ((first_trans || second_trans) &&
      !loom_amdgpu_vopd_has_trans_result_guard(builder)) {
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_vopd_plan_initialize_trans_result_guard(builder));
  }
  if (!loom_amdgpu_vopd_has_trans_result_guard(builder)) {
    return iree_ok_status();
  }
  loom_amdgpu_trans_result_window_advance(
      &builder->trans_result_window,
      loom_amdgpu_vopd_trans_result_packet_flags(first_traits | second_traits));
  loom_amdgpu_vopd_clear_trans_result_packet_results(builder, first);
  loom_amdgpu_vopd_clear_trans_result_packet_results(builder, second);
  if (first_trans) {
    loom_amdgpu_vopd_record_trans_result_packet_results(builder, first);
  }
  if (second_trans) {
    loom_amdgpu_vopd_record_trans_result_packet_results(builder, second);
  }
  return iree_ok_status();
}

static bool loom_amdgpu_vopd_component_result_is_used_by(
    const loom_low_packet_view_t* producer,
    const loom_low_packet_view_t* consumer) {
  const loom_op_t* producer_op = producer->node->op;
  const loom_op_t* consumer_op = consumer->node->op;
  const loom_value_id_t* results = loom_op_const_results(producer_op);
  const loom_value_id_t* operands = loom_op_const_operands(consumer_op);
  for (iree_host_size_t result_index = 0;
       result_index < producer_op->result_count; ++result_index) {
    for (iree_host_size_t operand_index = 0;
         operand_index < consumer_op->operand_count; ++operand_index) {
      if (results[result_index] == operands[operand_index]) {
        return true;
      }
    }
  }
  return false;
}

static uint32_t loom_amdgpu_vopd_read_immediate_u32(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet, uint16_t descriptor_immediate_index) {
  const loom_low_descriptor_set_t* descriptor_set =
      builder->schedule->target.descriptor_set;
  const loom_low_immediate_t* immediate =
      &descriptor_set->immediates[loom_low_descriptor_layout(descriptor_set,
                                                             packet->descriptor)
                                      ->immediate_start +
                                  descriptor_immediate_index];
  return (uint32_t)loom_low_packet_immediate_attr(packet, immediate).i64;
}

static bool loom_amdgpu_vopd_inline_u32_source(
    const loom_amdgpu_vopd_plan_builder_t* builder, uint32_t value,
    uint16_t* out_source_selector) {
  const loom_low_descriptor_set_t* descriptor_set =
      builder->schedule->target.descriptor_set;
  const loom_amdgpu_encoding_table_t* encoding_table =
      loom_amdgpu_encoding_table_for_descriptor_set_ordinal(
          descriptor_set->descriptor_set_ordinal);
  return loom_amdgpu_encoding_inline_u32_source(encoding_table, value,
                                                out_source_selector);
}

static bool loom_amdgpu_vopd_literal_immediate_index(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet, uint16_t* out_immediate_index) {
  const loom_amdgpu_descriptor_immediate_slots_t immediate_slots =
      loom_amdgpu_descriptor_immediate_slots(
          builder->schedule->target.descriptor_set, packet->descriptor);
  if (immediate_slots.literal == LOOM_AMDGPU_DESCRIPTOR_IMMEDIATE_SLOT_NONE) {
    return false;
  }
  *out_immediate_index = immediate_slots.literal;
  return true;
}

static bool loom_amdgpu_vopd_read_tied_accumulate_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    const loom_amdgpu_vopd_component_rule_t* rule,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  *out_component = (loom_amdgpu_vopd_candidate_component_t){0};

  const loom_op_t* op = packet->node->op;
  if (op->result_count != 1 ||
      loom_low_descriptor_layout(builder->schedule->target.descriptor_set,
                                 packet->descriptor)
              ->immediate_count != 0 ||
      rule->operands.accumulator_index >= op->operand_count ||
      rule->operands.src0_index >= op->operand_count ||
      rule->operands.vsrc1_index >= op->operand_count) {
    return false;
  }
  const loom_low_allocation_assignment_t* result_assignment =
      loom_low_packet_result_assignment(builder->allocation, packet, 0);
  const loom_low_allocation_assignment_t* accumulator_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet,
                                         rule->operands.accumulator_index);
  const loom_low_allocation_assignment_t* src0_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet,
                                         rule->operands.src0_index);
  const loom_low_allocation_assignment_t* vsrc1_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet,
                                         rule->operands.vsrc1_index);
  if (!loom_amdgpu_vopd_assignments_match(result_assignment,
                                          accumulator_assignment)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(result_assignment,
                                                        &out_component->vdst)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(src0_assignment,
                                                        &out_component->src0)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(
          vsrc1_assignment, &out_component->vsrc1)) {
    return false;
  }
  return true;
}

static bool loom_amdgpu_vopd_read_literal_fma_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  *out_component = (loom_amdgpu_vopd_candidate_component_t){
      .flags = LOOM_AMDGPU_VOPD_PAIR_FLAG_LITERAL,
  };

  const loom_op_t* op = packet->node->op;
  uint16_t literal_immediate_index = LOOM_LOW_ID_NONE;
  if (op->result_count != 1 || op->operand_count != 2 ||
      !loom_amdgpu_vopd_literal_immediate_index(builder, packet,
                                                &literal_immediate_index)) {
    return false;
  }
  const loom_low_allocation_assignment_t* result_assignment =
      loom_low_packet_result_assignment(builder->allocation, packet, 0);
  const loom_low_allocation_assignment_t* src0_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet, 0);
  const loom_low_allocation_assignment_t* vsrc1_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet, 1);
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(result_assignment,
                                                        &out_component->vdst)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(src0_assignment,
                                                        &out_component->src0)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(
          vsrc1_assignment, &out_component->vsrc1)) {
    return false;
  }
  out_component->literal_u32 = loom_amdgpu_vopd_read_immediate_u32(
      builder, packet, literal_immediate_index);
  return true;
}

static bool loom_amdgpu_vopd_read_binary_vgpr_component_with_operand_count(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    iree_host_size_t expected_operand_count,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  *out_component = (loom_amdgpu_vopd_candidate_component_t){0};

  const loom_op_t* op = packet->node->op;
  if (op->result_count != 1 || op->operand_count != expected_operand_count ||
      loom_low_descriptor_layout(builder->schedule->target.descriptor_set,
                                 packet->descriptor)
              ->immediate_count != 0) {
    return false;
  }
  const loom_low_allocation_assignment_t* result_assignment =
      loom_low_packet_result_assignment(builder->allocation, packet, 0);
  const loom_low_allocation_assignment_t* src0_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet, 0);
  const loom_low_allocation_assignment_t* vsrc1_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet, 1);
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(result_assignment,
                                                        &out_component->vdst)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(src0_assignment,
                                                        &out_component->src0)) {
    return false;
  }
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(
          vsrc1_assignment, &out_component->vsrc1)) {
    return false;
  }
  return true;
}

static bool loom_amdgpu_vopd_read_binary_vgpr_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  return loom_amdgpu_vopd_read_binary_vgpr_component_with_operand_count(
      builder, packet, 2, out_component);
}

static bool loom_amdgpu_vopd_read_cndmask_vcc_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  return loom_amdgpu_vopd_read_binary_vgpr_component_with_operand_count(
      builder, packet, 3, out_component);
}

static bool loom_amdgpu_vopd_read_inline_mov_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  *out_component = (loom_amdgpu_vopd_candidate_component_t){0};

  const loom_op_t* op = packet->node->op;
  uint16_t literal_immediate_index = LOOM_LOW_ID_NONE;
  if (op->result_count != 1 || op->operand_count != 0 ||
      !loom_amdgpu_vopd_literal_immediate_index(builder, packet,
                                                &literal_immediate_index)) {
    return false;
  }
  const loom_low_allocation_assignment_t* result_assignment =
      loom_low_packet_result_assignment(builder->allocation, packet, 0);
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(result_assignment,
                                                        &out_component->vdst)) {
    return false;
  }
  out_component->literal_u32 = loom_amdgpu_vopd_read_immediate_u32(
      builder, packet, literal_immediate_index);
  if (!loom_amdgpu_vopd_inline_u32_source(builder, out_component->literal_u32,
                                          &out_component->src0_selector)) {
    return false;
  }
  return true;
}

static bool loom_amdgpu_vopd_read_register_mov_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  *out_component = (loom_amdgpu_vopd_candidate_component_t){0};

  const loom_op_t* op = packet->node->op;
  if (op->result_count != 1 || op->operand_count != 1 ||
      loom_low_descriptor_layout(builder->schedule->target.descriptor_set,
                                 packet->descriptor)
              ->immediate_count != 0) {
    return false;
  }
  const loom_low_allocation_assignment_t* result_assignment =
      loom_low_packet_result_assignment(builder->allocation, packet, 0);
  const loom_low_allocation_assignment_t* source_assignment =
      loom_low_packet_operand_assignment(builder->allocation, packet, 0);
  if (!loom_amdgpu_vopd_assignment_single_physical_vgpr(result_assignment,
                                                        &out_component->vdst)) {
    return false;
  }
  return loom_amdgpu_vopd_assignment_single_physical_vgpr(source_assignment,
                                                          &out_component->src0);
}

static bool loom_amdgpu_vopd_read_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* packet,
    loom_amdgpu_vopd_candidate_component_t* out_component) {
  *out_component = (loom_amdgpu_vopd_candidate_component_t){0};

  // A source-order boundary owns its position even when adjacent packets
  // could otherwise share one issue slot.
  if (iree_any_bit_set(packet->node->flags,
                       LOOM_LOW_SCHEDULE_NODE_FLAG_SOURCE_ORDER_BOUNDARY)) {
    return false;
  }

  const loom_low_descriptor_set_t* descriptor_set =
      builder->schedule->target.descriptor_set;
  const uint32_t descriptor_ordinal =
      loom_low_descriptor_set_descriptor_ordinal(descriptor_set,
                                                 packet->descriptor);
  if (descriptor_ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
    return false;
  }
  const loom_amdgpu_vopd_component_rule_t* rule =
      loom_amdgpu_vopd_component_rule_for_descriptor_ordinal(
          builder->component_rule_lookup, builder->component_rule_lookup_count,
          descriptor_ordinal);
  if (rule == NULL) {
    return false;
  }
  bool eligible = false;
  switch (rule->form) {
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_TIED_ACCUMULATE:
      eligible = loom_amdgpu_vopd_read_tied_accumulate_component(
          builder, packet, rule, out_component);
      break;
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_FMAAK_LITERAL:
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_FMAMK_LITERAL:
      eligible = loom_amdgpu_vopd_read_literal_fma_component(builder, packet,
                                                             out_component);
      break;
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_BINARY_VGPR:
      eligible = loom_amdgpu_vopd_read_binary_vgpr_component(builder, packet,
                                                             out_component);
      break;
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_INLINE_MOV:
      eligible = loom_amdgpu_vopd_read_inline_mov_component(builder, packet,
                                                            out_component);
      break;
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_REGISTER_MOV:
      eligible = loom_amdgpu_vopd_read_register_mov_component(builder, packet,
                                                              out_component);
      break;
    case LOOM_AMDGPU_VOPD_COMPONENT_FORM_CNDMASK_VCC:
      eligible = loom_amdgpu_vopd_read_cndmask_vcc_component(builder, packet,
                                                             out_component);
      break;
    default:
      IREE_ASSERT_UNREACHABLE("AMDGPU VOPD component rule has unknown form");
      return false;
  }
  if (!eligible) {
    return false;
  }
  out_component->rule = rule;
  return true;
}

static bool loom_amdgpu_vopd_pair_reason_for_components(
    const loom_amdgpu_vopd_candidate_component_t* first,
    const loom_amdgpu_vopd_candidate_component_t* second,
    loom_amdgpu_vopd_pair_reason_t* out_reason) {
  return loom_amdgpu_vopd_component_infos_pair_reason(
      first->rule->info, second->rule->info, out_reason);
}

static void loom_amdgpu_vopd_analyze_pair(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* first, const loom_low_packet_view_t* second,
    loom_amdgpu_vopd_pair_analysis_t* out_analysis) {
  *out_analysis = (loom_amdgpu_vopd_pair_analysis_t){
      .rejection_reason = LOOM_AMDGPU_VOPD_REJECTION_REASON_UNKNOWN,
  };

  out_analysis->first_eligible = loom_amdgpu_vopd_read_component(
      builder, first, &out_analysis->first_component);
  if (!out_analysis->first_eligible) {
    return;
  }

  out_analysis->second_eligible = loom_amdgpu_vopd_read_component(
      builder, second, &out_analysis->second_component);
  if (!out_analysis->second_eligible) {
    return;
  }

  out_analysis->rejection_reason =
      LOOM_AMDGPU_VOPD_REJECTION_REASON_FIRST_RESULT_USED_BY_SECOND;
  if (loom_amdgpu_vopd_component_result_is_used_by(first, second)) {
    return;
  }
  // Try (first=X, second=Y) first; if opcode/lane mismatch or bank conflict,
  // also try (second=X, first=Y) when strictly independent (e.g. and ; dot2 ->
  // v_dual_dot2acc_f32_f16 :: v_dual_and_b32 since and/add_nc/lshlrev are Y-only).
  const bool can_swap_xy =
      !loom_amdgpu_vopd_component_result_is_used_by(second, first);
  for (int swap = 0; swap < (can_swap_xy ? 2 : 1); ++swap) {
    loom_amdgpu_vopd_candidate_pair_t candidate = {
        .x = swap ? out_analysis->second_component : out_analysis->first_component,
        .y = swap ? out_analysis->first_component : out_analysis->second_component,
    };
    loom_amdgpu_vopd_pair_reason_t reason = LOOM_AMDGPU_VOPD_PAIR_REASON_UNKNOWN;
    if (!loom_amdgpu_vopd_pair_reason_for_components(
            &candidate.x, &candidate.y, &reason)) {
      if (swap == 0) {
        out_analysis->rejection_reason =
            LOOM_AMDGPU_VOPD_REJECTION_REASON_COMPONENT_OPCODE_MISMATCH;
      }
      continue;
    }
    candidate.reason = reason;
    loom_amdgpu_vopd_register_constraint_flags_t cflags = 0;
    loom_amdgpu_vopd_rejection_reason_t rj =
        loom_amdgpu_vopd_candidate_pair_resolve(&candidate, &cflags);
    if (rj == LOOM_AMDGPU_VOPD_REJECTION_REASON_UNKNOWN) {
      out_analysis->candidate = candidate;
      out_analysis->register_constraint_flags = 0;
      out_analysis->matched = true;
      out_analysis->rejection_reason = LOOM_AMDGPU_VOPD_REJECTION_REASON_UNKNOWN;
      return;
    }
    if (swap == 0) {
      out_analysis->rejection_reason = rj;
      out_analysis->register_constraint_flags = cflags;
    }
  }
}

static loom_amdgpu_vopd_component_t loom_amdgpu_vopd_final_component(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_amdgpu_vopd_candidate_component_t* candidate) {
  uint16_t src0_selector = 0;
  if (candidate->rule->form == LOOM_AMDGPU_VOPD_COMPONENT_FORM_INLINE_MOV) {
    src0_selector = candidate->src0_selector;
  } else {
    IREE_ASSERT(iree_any_bit_set(candidate->rule->source_register_mask,
                                 LOOM_AMDGPU_VOPD_COMPONENT_SOURCE_SRC0));
    const loom_low_descriptor_set_t* descriptor_set =
        builder->schedule->target.descriptor_set;
    const loom_amdgpu_encoding_table_t* encoding_table =
        loom_amdgpu_encoding_table_for_descriptor_set_ordinal(
            descriptor_set->descriptor_set_ordinal);
    IREE_ASSERT(encoding_table != NULL);
    IREE_ASSERT_LE(encoding_table->vector_source_vgpr0,
                   UINT16_MAX - candidate->src0);
    src0_selector =
        (uint16_t)(encoding_table->vector_source_vgpr0 + candidate->src0);
  }
  return (loom_amdgpu_vopd_component_t){
      .op = candidate->rule->info->op,
      .form = candidate->rule->form,
      .vdst = candidate->vdst,
      .src0 = candidate->src0,
      .vsrc1 = candidate->vsrc1,
      .src0_selector = src0_selector,
      .immediate_u32 = candidate->literal_u32,
  };
}

static void loom_amdgpu_vopd_append_pair(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* first, const loom_low_packet_view_t* second,
    const loom_amdgpu_vopd_candidate_pair_t* candidate) {
  IREE_ASSERT_LT(builder->pair_count, builder->pair_capacity);
  IREE_ASSERT_LT(builder->pair_count, UINT32_MAX);
  const uint32_t pair_index = (uint32_t)builder->pair_count;
  builder->pairs[builder->pair_count++] = (loom_amdgpu_vopd_pair_t){
      .reason = candidate->reason,
      .block_index = first->node->block_index,
      .first_packet_index = (uint32_t)first->packet_index,
      .second_packet_index = (uint32_t)second->packet_index,
      .first_node_index = first->node_index,
      .second_node_index = second->node_index,
      .x = loom_amdgpu_vopd_final_component(builder, &candidate->x),
      .y = loom_amdgpu_vopd_final_component(builder, &candidate->y),
      .flags = candidate->flags,
      .literal_u32 = candidate->literal_u32,
  };
  builder->packets[first->packet_index] = (loom_amdgpu_vopd_packet_t){
      .role = LOOM_AMDGPU_VOPD_PACKET_ROLE_FIRST,
      .pair_index = pair_index,
  };
  builder->packets[second->packet_index] = (loom_amdgpu_vopd_packet_t){
      .role = LOOM_AMDGPU_VOPD_PACKET_ROLE_SECOND,
      .pair_index = pair_index,
  };
}

static loom_amdgpu_vopd_rejection_component_t
loom_amdgpu_vopd_rejection_component_from_candidate(
    const loom_amdgpu_vopd_candidate_component_t* component) {
  return (loom_amdgpu_vopd_rejection_component_t){
      .op = component->rule->info->op,
      .vdst = component->vdst,
      .src0 = component->src0,
      .vsrc1 = component->vsrc1,
      .flags = component->flags,
      .literal_u32 = component->literal_u32,
  };
}

static void loom_amdgpu_vopd_append_rejection(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_packet_view_t* first, const loom_low_packet_view_t* second,
    const loom_amdgpu_vopd_pair_analysis_t* analysis,
    loom_amdgpu_vopd_rejection_reason_t reason) {
  if (builder->rejections == NULL || !analysis->first_eligible ||
      !analysis->second_eligible) {
    return;
  }
  IREE_ASSERT_LT(builder->rejection_count, builder->rejection_capacity);
  builder->rejections[builder->rejection_count++] =
      (loom_amdgpu_vopd_rejection_t){
          .reason = reason,
          .register_constraint_flags = analysis->register_constraint_flags,
          .block_index = first->node->block_index,
          .first_packet_index = (uint32_t)first->packet_index,
          .second_packet_index = (uint32_t)second->packet_index,
          .first_node_index = first->node_index,
          .second_node_index = second->node_index,
          .first = loom_amdgpu_vopd_rejection_component_from_candidate(
              &analysis->first_component),
          .second = loom_amdgpu_vopd_rejection_component_from_candidate(
              &analysis->second_component),
      };
}

static bool loom_amdgpu_vopd_find_visible_packet(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_schedule_block_t* block,
    iree_host_size_t* inout_search_packet_index,
    loom_amdgpu_vopd_visible_packet_t* out_visible) {
  const iree_host_size_t block_end =
      block->scheduled_node_start + block->scheduled_node_count;
  for (iree_host_size_t packet_index = *inout_search_packet_index;
       packet_index < block_end; ++packet_index) {
    const loom_amdgpu_vopd_visible_packet_t visible =
        loom_amdgpu_vopd_classify_packet(builder, packet_index);
    *inout_search_packet_index = packet_index + 1;
    if (iree_any_bit_set(builder->packet_flags[packet_index],
                         LOOM_AMDGPU_VOPD_PACKET_FLAG_TRANSPARENT)) {
      continue;
    }
    *out_visible = visible;
    return true;
  }
  return false;
}

static void loom_amdgpu_vopd_commit_static_packet(
    loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_amdgpu_vopd_visible_packet_t* visible) {
  if (builder->matrix_coexecution == NULL) {
    return;
  }
  const loom_amdgpu_structural_packet_info_t* structural_info =
      visible->packet.descriptor == NULL ? &visible->structural : NULL;
  bool quiescent_boundary = false;
  if (structural_info != NULL &&
      iree_any_bit_set(structural_info->flags,
                       LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CALL)) {
    const loom_amdgpu_call_state_t call_state = loom_amdgpu_call_state_resolve(
        builder->call_states,
        loom_low_func_call_callee(visible->packet.node->op));
    quiescent_boundary =
        iree_any_bit_set(call_state.fixed_state_mask,
                         LOOM_AMDGPU_CALL_FIXED_STATE_MATRIX_COEXECUTION);
  }
  loom_amdgpu_matrix_coexecution_commit_static_packet(
      builder->matrix_coexecution, &visible->packet, structural_info,
      quiescent_boundary);
}

// The delay cost model is measured on gfx1151 only, so other processors keep
// pairing whenever it is legal. LOOM_VOPD_DELAY_GATE=0/1 overrides the default.
static bool loom_amdgpu_vopd_delay_gate_enabled(
    const loom_low_resolved_target_t* target) {
  const char* env = getenv("LOOM_VOPD_DELAY_GATE");
  if (env != NULL && env[0] != '\0') {
    return atoi(env) != 0;
  }
  const loom_amdgpu_processor_info_t* processor =
      loom_amdgpu_target_processor_from_resolved_target(target);
  return processor != NULL &&
         iree_string_view_equal(processor->name, IREE_SV("gfx1151"));
}

static bool loom_amdgpu_vopd_vgpr_overlaps(
    const loom_low_allocation_table_t* allocation,
    const loom_low_packet_view_t* producer,
    const loom_low_packet_view_t* consumer) {
  for (uint16_t ri = 0; ri < producer->node->result_count; ++ri) {
    const loom_low_allocation_assignment_t* def =
        loom_low_packet_result_assignment(allocation, producer, ri);
    if (def == NULL ||
        def->location_kind != LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
        def->descriptor_reg_class_id != LOOM_AMDGPU_REG_CLASS_ID_VGPR) {
      continue;
    }
    const uint32_t d0 = def->location_base;
    const uint32_t d1 = d0 + def->location_count;
    for (uint16_t oi = 0; oi < consumer->node->operand_count; ++oi) {
      const loom_low_allocation_assignment_t* use =
          loom_low_packet_operand_assignment(allocation, consumer, oi);
      if (use == NULL ||
          use->location_kind != LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
          use->descriptor_reg_class_id != LOOM_AMDGPU_REG_CLASS_ID_VGPR) {
        continue;
      }
      const uint32_t u0 = use->location_base;
      const uint32_t u1 = u0 + use->location_count;
      if (d0 < u1 && u0 < d1) return true;
    }
  }
  return false;
}

static bool loom_amdgpu_vopd_pair_is_delay_alu_profitable(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    const loom_low_schedule_block_t* block,
    const loom_low_packet_view_t* first,
    const loom_low_packet_view_t* second,
    const loom_amdgpu_vopd_candidate_pair_t* candidate) {
  if (!loom_amdgpu_vopd_delay_gate_enabled(&builder->schedule->target)) {
    return true;
  }
  if (iree_any_bit_set(candidate->flags, LOOM_AMDGPU_VOPD_PAIR_FLAG_LITERAL)) {
    return false;
  }
  const uint32_t block_end =
      (uint32_t)(block->scheduled_node_start + block->scheduled_node_count);
  const loom_low_descriptor_set_t* descriptor_set =
      builder->schedule->target.descriptor_set;
  const uint32_t valu_mask =
      LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_ALU |
      LOOM_AMDGPU_DESCRIPTOR_TRAIT_MATRIX;
  uint32_t saved_issue_q = 2u;
  uint32_t extra_delay_insns = 0;
  uint32_t extra_stall_q = 0;
  uint32_t valu_after = 0;
  for (uint32_t ci = second->packet_index + 1u;
       ci < block_end && valu_after < 5u; ++ci) {
    const loom_low_packet_view_t cons =
        loom_low_packet_at(builder->schedule, ci);
    if (cons.descriptor == NULL) continue;
    const loom_amdgpu_descriptor_traits_t ctraits =
        loom_amdgpu_descriptor_traits(descriptor_set, cons.descriptor);
    if (!iree_any_bit_set(ctraits, valu_mask)) {
      if (iree_any_bit_set(ctraits, LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_MEMORY)) {
        break;
      }
      continue;
    }
    ++valu_after;
    uint32_t valu_before = 0;
    uint32_t distinct_hits_after = 0;
    if (valu_after <= 4u) {
      if (loom_amdgpu_vopd_vgpr_overlaps(builder->allocation, first, &cons)) {
        ++distinct_hits_after;
      }
      if (loom_amdgpu_vopd_vgpr_overlaps(builder->allocation, second, &cons)) {
        ++distinct_hits_after;
      }
    }
    for (int32_t pi = (int32_t)first->packet_index - 1;
         pi >= (int32_t)block->scheduled_node_start && valu_before < 5u; --pi) {
      const loom_low_packet_view_t prod =
          loom_low_packet_at(builder->schedule, (uint32_t)pi);
      if (prod.descriptor == NULL) continue;
      const loom_amdgpu_descriptor_traits_t ptraits =
          loom_amdgpu_descriptor_traits(descriptor_set, prod.descriptor);
      if (!iree_any_bit_set(ptraits, valu_mask)) {
        if (iree_any_bit_set(ptraits, LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_MEMORY)) {
          break;
        }
        continue;
      }
      ++valu_before;
      if (!loom_amdgpu_vopd_vgpr_overlaps(builder->allocation, &prod, &cons)) {
        continue;
      }
      const uint32_t d_old = valu_before + 1u + valu_after;
      const uint32_t d_new = valu_before + valu_after;
      if (d_new <= 4u) ++distinct_hits_after;
      if (d_old >= 5u && d_new == 4u) {
        ++extra_delay_insns;
        extra_stall_q += 3u;
      } else if (d_old <= 4u && d_new < d_old) {
        extra_stall_q += 1u;
      }
    }
    if (distinct_hits_after >= 3u) return false;
  }
  if (extra_delay_insns != 0) return false;
  return saved_issue_q > extra_stall_q;
}

static iree_status_t loom_amdgpu_vopd_plan_block(
    loom_amdgpu_vopd_plan_builder_t* builder, uint16_t block_index,
    const loom_low_schedule_block_t* block) {
  loom_amdgpu_trans_result_window_clear(&builder->trans_result_window);
  if (builder->matrix_coexecution != NULL) {
    loom_amdgpu_matrix_coexecution_begin_static_block(
        builder->matrix_coexecution, block_index);
  }
  iree_host_size_t search_packet_index = block->scheduled_node_start;
  loom_amdgpu_vopd_visible_packet_t first = {0};
  bool has_first = loom_amdgpu_vopd_find_visible_packet(
      builder, block, &search_packet_index, &first);
  while (has_first) {
    loom_amdgpu_vopd_apply_trans_result_insertion(builder,
                                                  first.packet.packet_index);
    loom_amdgpu_vopd_visible_packet_t second = {0};
    if (!loom_amdgpu_vopd_find_visible_packet(builder, block,
                                              &search_packet_index, &second)) {
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_vopd_advance_trans_result_packet(builder, &first.packet));
      loom_amdgpu_vopd_commit_static_packet(builder, &first);
      break;
    }
    loom_amdgpu_vopd_pair_analysis_t analysis = {0};
    loom_amdgpu_vopd_analyze_pair(builder, &first.packet, &second.packet,
                                  &analysis);
    if (!analysis.matched) {
      loom_amdgpu_vopd_append_rejection(builder, &first.packet, &second.packet,
                                        &analysis, analysis.rejection_reason);
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_vopd_advance_trans_result_packet(builder, &first.packet));
      loom_amdgpu_vopd_commit_static_packet(builder, &first);
      first = second;
      continue;
    }
    if (loom_amdgpu_vopd_has_active_trans_result_window(builder)) {
      loom_amdgpu_vopd_append_rejection(
          builder, &first.packet, &second.packet, &analysis,
          LOOM_AMDGPU_VOPD_REJECTION_REASON_TRANS_RESULT_WINDOW);
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_vopd_advance_trans_result_packet(builder, &first.packet));
      loom_amdgpu_vopd_commit_static_packet(builder, &first);
      first = second;
      continue;
    }
    const loom_amdgpu_vopd_packet_flags_t second_flags =
        builder->packet_flags[second.packet.packet_index];
    if (iree_any_bit_set(second_flags,
                         LOOM_AMDGPU_VOPD_PACKET_FLAG_INSERTION_BLOCKED)) {
      bool hoisted = false;
      if (!iree_any_bit_set(
              second_flags,
              LOOM_AMDGPU_VOPD_PACKET_FLAG_ADDRESS_STATE_BLOCKED |
                  LOOM_AMDGPU_VOPD_PACKET_FLAG_ALU_WAIT_BLOCKED)) {
        IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_try_hoist_memory_waits(
            builder, &first.packet, &second.packet, &hoisted));
      }
      if (!hoisted) {
        loom_amdgpu_vopd_append_rejection(
            builder, &first.packet, &second.packet, &analysis,
            LOOM_AMDGPU_VOPD_REJECTION_REASON_SECOND_PACKET_HAS_INSERTION);
        IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_advance_trans_result_packet(
            builder, &first.packet));
        loom_amdgpu_vopd_commit_static_packet(builder, &first);
        first = second;
        continue;
      }
    }
    if (!loom_amdgpu_vopd_pair_is_delay_alu_profitable(
            builder, block, &first.packet, &second.packet,
            &analysis.candidate)) {
      loom_amdgpu_vopd_append_rejection(
          builder, &first.packet, &second.packet, &analysis,
          LOOM_AMDGPU_VOPD_REJECTION_REASON_DELAY_ALU_UNPROFITABLE);
      IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_advance_trans_result_packet(
          builder, &first.packet));
      loom_amdgpu_vopd_commit_static_packet(builder, &first);
      first = second;
      continue;
    }
    loom_amdgpu_vopd_append_pair(builder, &first.packet, &second.packet,
                                 &analysis.candidate);
    IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_advance_trans_result_pair(
        builder, &first.packet, &second.packet));
    if (builder->matrix_coexecution != NULL) {
      loom_amdgpu_matrix_coexecution_commit_static_vopd_pair(
          builder->matrix_coexecution, &first.packet, &second.packet);
    }
    has_first = loom_amdgpu_vopd_find_visible_packet(
        builder, block, &search_packet_index, &first);
  }
  if (builder->matrix_coexecution != NULL) {
    return loom_amdgpu_matrix_coexecution_end_static_block(
        builder->matrix_coexecution);
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_vopd_plan_build_pairs(
    loom_amdgpu_vopd_plan_builder_t* builder) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < builder->schedule->block_count && iree_status_is_ok(status); ++i) {
    status = loom_amdgpu_vopd_plan_block(builder, (uint16_t)i,
                                         &builder->schedule->blocks[i]);
  }
  return status;
}

static iree_status_t loom_amdgpu_vopd_plan_publish(
    const loom_amdgpu_vopd_plan_builder_t* builder,
    loom_amdgpu_vopd_plan_t* out_plan) {
  loom_amdgpu_vopd_pair_t* pairs = NULL;
  if (builder->pair_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->arena, builder->pair_count, sizeof(*pairs), (void**)&pairs));
    memcpy(pairs, builder->pairs, builder->pair_count * sizeof(*pairs));
  }

  loom_amdgpu_vopd_packet_t* packets = NULL;
  const iree_host_size_t packet_count = builder->schedule->scheduled_node_count;
  if (builder->pair_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->arena, packet_count, sizeof(*packets), (void**)&packets));
    memcpy(packets, builder->packets, packet_count * sizeof(*packets));
  }

  *out_plan = (loom_amdgpu_vopd_plan_t){
      .schedule = builder->schedule,
      .allocation = builder->allocation,
      .pairs = pairs,
      .pair_count = builder->pair_count,
      .packets = packets,
      .packet_count = packet_count,
  };
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_vopd_plan_unpaired_matrix_stream(
    loom_amdgpu_vopd_plan_builder_t* builder) {
  IREE_ASSERT(builder->matrix_coexecution != NULL);
  for (iree_host_size_t block_index = 0;
       block_index < builder->schedule->block_count; ++block_index) {
    loom_amdgpu_matrix_coexecution_begin_static_block(
        builder->matrix_coexecution, (uint16_t)block_index);
    const loom_low_schedule_block_t* block =
        &builder->schedule->blocks[block_index];
    const iree_host_size_t packet_end =
        block->scheduled_node_start + block->scheduled_node_count;
    for (iree_host_size_t packet_index = block->scheduled_node_start;
         packet_index < packet_end; ++packet_index) {
      const loom_low_packet_view_t packet =
          loom_low_packet_at(builder->schedule, packet_index);
      if (loom_amdgpu_wait_plan_elides_node(builder->wait_plan,
                                            packet.node_index)) {
        continue;
      }
      loom_amdgpu_structural_packet_info_t structural = {0};
      if (packet.descriptor == NULL) {
        structural = loom_amdgpu_structural_packet_analyze(
            builder->schedule, builder->allocation, packet.node_index, 0);
      }
      const loom_amdgpu_vopd_visible_packet_t visible = {
          .packet = packet,
          .structural = structural,
      };
      loom_amdgpu_vopd_commit_static_packet(builder, &visible);
    }
    IREE_RETURN_IF_ERROR(loom_amdgpu_matrix_coexecution_end_static_block(
        builder->matrix_coexecution));
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_vopd_plan_write_packet_descriptor_json(
    const loom_amdgpu_vopd_plan_t* plan, uint32_t packet_index,
    loom_output_stream_t* stream) {
  if (packet_index >= plan->packet_count) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AMDGPU VOPD packet index %" PRIu32 " is out of range", packet_index);
  }
  const loom_low_packet_view_t packet =
      loom_low_packet_at(plan->schedule, packet_index);
  if (packet.descriptor == NULL) {
    return loom_output_stream_write_cstring(stream, "null");
  }
  const uint32_t descriptor_ordinal =
      loom_low_descriptor_set_descriptor_ordinal(
          plan->schedule->target.descriptor_set, packet.descriptor);
  if (descriptor_ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AMDGPU VOPD packet descriptor row does not belong to the selected "
        "descriptor set");
  }
  iree_string_view_t descriptor_key = loom_low_descriptor_set_string(
      plan->schedule->target.descriptor_set,
      loom_low_descriptor_key_string_ref(plan->schedule->target.descriptor_set,
                                         packet.descriptor));
  return loom_json_write_escaped_string(stream, descriptor_key);
}

static iree_status_t loom_amdgpu_vopd_plan_write_component_json(
    const loom_amdgpu_vopd_plan_t* plan, uint32_t packet_index,
    uint32_t node_index, uint16_t op, uint16_t vdst, uint16_t src0,
    uint16_t vsrc1, bool sources_swapped, loom_output_stream_t* stream) {
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("packet"), packet_index));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("node"), node_index));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&object, IREE_SV("descriptor")));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_packet_descriptor_json(
      plan, packet_index, stream));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_uint32_field(&object, IREE_SV("op_id"), op));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("op"), loom_amdgpu_vopd_op_name(op)));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_uint32_field(&object, IREE_SV("vdst"), vdst));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_uint32_field(&object, IREE_SV("src0"), src0));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_uint32_field(&object, IREE_SV("vsrc1"), vsrc1));
  if (sources_swapped) {
    IREE_RETURN_IF_ERROR(loom_json_object_write_bool_field(
        &object, IREE_SV("sources_swapped"), true));
  }
  return loom_json_object_end(&object);
}

static iree_status_t loom_amdgpu_vopd_plan_write_pair_json(
    const loom_amdgpu_vopd_plan_t* plan, iree_host_size_t pair_index,
    loom_output_stream_t* stream) {
  const loom_amdgpu_vopd_pair_t* pair = &plan->pairs[pair_index];
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
      &object, IREE_SV("index"), pair_index));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("reason"),
      loom_amdgpu_vopd_pair_reason_name(pair->reason)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("block"), pair->block_index));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("flags"), pair->flags));
  if (iree_any_bit_set(pair->flags, LOOM_AMDGPU_VOPD_PAIR_FLAG_LITERAL)) {
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
        &object, IREE_SV("literal_u32"), pair->literal_u32));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_json_object_write_null_field(&object, IREE_SV("literal_u32")));
  }
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(&object, IREE_SV("x")));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_component_json(
      plan, pair->first_packet_index, pair->first_node_index, pair->x.op,
      pair->x.vdst, pair->x.src0, pair->x.vsrc1,
      iree_any_bit_set(pair->flags,
                       LOOM_AMDGPU_VOPD_PAIR_FLAG_X_SOURCES_SWAPPED),
      stream));
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(&object, IREE_SV("y")));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_component_json(
      plan, pair->second_packet_index, pair->second_node_index, pair->y.op,
      pair->y.vdst, pair->y.src0, pair->y.vsrc1,
      iree_any_bit_set(pair->flags,
                       LOOM_AMDGPU_VOPD_PAIR_FLAG_Y_SOURCES_SWAPPED),
      stream));
  return loom_json_object_end(&object);
}

static iree_status_t loom_amdgpu_vopd_plan_write_rejection_component_json(
    const loom_amdgpu_vopd_plan_t* plan, uint32_t packet_index,
    uint32_t node_index,
    const loom_amdgpu_vopd_rejection_component_t* component,
    loom_output_stream_t* stream) {
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("packet"), packet_index));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("node"), node_index));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&object, IREE_SV("descriptor")));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_packet_descriptor_json(
      plan, packet_index, stream));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("op_id"), component->op));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("op"), loom_amdgpu_vopd_op_name(component->op)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("vdst"), component->vdst));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("src0"), component->src0));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("vsrc1"), component->vsrc1));
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("flags"), component->flags));
  if (iree_any_bit_set(component->flags, LOOM_AMDGPU_VOPD_PAIR_FLAG_LITERAL)) {
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
        &object, IREE_SV("literal_u32"), component->literal_u32));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_json_object_write_null_field(&object, IREE_SV("literal_u32")));
  }
  return loom_json_object_end(&object);
}

static iree_status_t loom_amdgpu_vopd_plan_write_register_constraints_json(
    loom_amdgpu_vopd_register_constraint_flags_t flags,
    loom_output_stream_t* stream) {
  loom_json_array_writer_t constraints;
  IREE_RETURN_IF_ERROR(loom_json_array_begin(stream, &constraints));
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(kVopdRegisterConstraintFlagNames); ++i) {
    const loom_amdgpu_vopd_register_constraint_flag_name_t* row =
        &kVopdRegisterConstraintFlagNames[i];
    if (!iree_any_bit_set(flags, row->flag)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_json_array_write_string_element(&constraints, row->name));
  }
  return loom_json_array_end(&constraints);
}

static iree_status_t loom_amdgpu_vopd_plan_write_rejection_json(
    const loom_amdgpu_vopd_plan_t* plan,
    const loom_amdgpu_vopd_rejection_table_t* rejections,
    iree_host_size_t rejection_index, loom_output_stream_t* stream) {
  const loom_amdgpu_vopd_rejection_t* rejection =
      &rejections->values[rejection_index];
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
      &object, IREE_SV("index"), rejection_index));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("reason"),
      loom_amdgpu_vopd_rejection_reason_name(rejection->reason)));
  if (rejection->reason ==
      LOOM_AMDGPU_VOPD_REJECTION_REASON_REGISTER_CONSTRAINTS) {
    IREE_RETURN_IF_ERROR(
        loom_json_object_begin_field(&object, IREE_SV("register_constraints")));
    IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_register_constraints_json(
        rejection->register_constraint_flags, stream));
  }
  IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
      &object, IREE_SV("block"), rejection->block_index));
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(&object, IREE_SV("first")));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_rejection_component_json(
      plan, rejection->first_packet_index, rejection->first_node_index,
      &rejection->first, stream));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&object, IREE_SV("second")));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_rejection_component_json(
      plan, rejection->second_packet_index, rejection->second_node_index,
      &rejection->second, stream));
  return loom_json_object_end(&object);
}

static iree_status_t loom_amdgpu_vopd_plan_write_packet_json(
    const loom_amdgpu_vopd_plan_t* plan, iree_host_size_t packet_index,
    loom_output_stream_t* stream) {
  const loom_amdgpu_vopd_packet_t empty_packet = {
      .role = LOOM_AMDGPU_VOPD_PACKET_ROLE_NONE,
      .pair_index = LOOM_AMDGPU_VOPD_PAIR_NONE,
  };
  const loom_amdgpu_vopd_packet_t* packet =
      plan->packets == NULL ? &empty_packet : &plan->packets[packet_index];
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
      &object, IREE_SV("index"), packet_index));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("role"),
      loom_amdgpu_vopd_packet_role_name(packet->role)));
  if (packet->pair_index == LOOM_AMDGPU_VOPD_PAIR_NONE) {
    IREE_RETURN_IF_ERROR(
        loom_json_object_write_null_field(&object, IREE_SV("pair")));
  } else {
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
        &object, IREE_SV("pair"), packet->pair_index));
  }
  return loom_json_object_end(&object);
}

iree_status_t loom_amdgpu_vopd_plan_format_json(
    const loom_amdgpu_vopd_plan_t* plan,
    const loom_amdgpu_vopd_rejection_table_t* rejections,
    iree_string_builder_t* builder) {
  if (plan == NULL || rejections == NULL || builder == NULL ||
      plan->schedule == NULL || plan->allocation == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AMDGPU VOPD plan, rejections, and builder are "
                            "required");
  }
  loom_output_stream_t stream;
  loom_output_stream_for_builder(builder, &stream);
  loom_json_object_writer_t object;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &object));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("format"), IREE_SV("loom.amdgpu.vopd_plan.v0")));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("function"),
      loom_low_diagnostic_function_name(plan->schedule->module,
                                        plan->schedule->function_op)));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("target"), plan->schedule->target.target_name));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &object, IREE_SV("descriptor_set"),
      plan->schedule->target.descriptor_set_key));
  IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
      &object, IREE_SV("pair_count"), plan->pair_count));
  IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
      &object, IREE_SV("rejection_count"), rejections->count));
  IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
      &object, IREE_SV("packet_count"), plan->packet_count));
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(&object, IREE_SV("pairs")));
  loom_json_array_writer_t pairs;
  IREE_RETURN_IF_ERROR(loom_json_array_begin(&stream, &pairs));
  for (iree_host_size_t i = 0; i < plan->pair_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_json_array_begin_element(&pairs));
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_vopd_plan_write_pair_json(plan, i, &stream));
  }
  IREE_RETURN_IF_ERROR(loom_json_array_end(&pairs));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&object, IREE_SV("rejections")));
  loom_json_array_writer_t rejection_array;
  IREE_RETURN_IF_ERROR(loom_json_array_begin(&stream, &rejection_array));
  for (iree_host_size_t i = 0; i < rejections->count; ++i) {
    IREE_RETURN_IF_ERROR(loom_json_array_begin_element(&rejection_array));
    IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_write_rejection_json(
        plan, rejections, i, &stream));
  }
  IREE_RETURN_IF_ERROR(loom_json_array_end(&rejection_array));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&object, IREE_SV("packets")));
  loom_json_array_writer_t packets;
  IREE_RETURN_IF_ERROR(loom_json_array_begin(&stream, &packets));
  for (iree_host_size_t i = 0; i < plan->packet_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_json_array_begin_element(&packets));
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_vopd_plan_write_packet_json(plan, i, &stream));
  }
  IREE_RETURN_IF_ERROR(loom_json_array_end(&packets));
  return loom_json_object_end(&object);
}

iree_status_t loom_amdgpu_vopd_plan_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_processor_properties_t* processor_properties,
    const loom_amdgpu_address_state_plan_t* address_state,
    loom_amdgpu_wait_plan_t* wait_plan,
    const loom_amdgpu_wait_packet_plan_t* wait_packets,
    loom_amdgpu_call_state_provider_t call_states,
    loom_amdgpu_matrix_coexecution_t* matrix_coexecution,
    iree_arena_allocator_t* arena, iree_arena_allocator_t* transient_arena,
    loom_amdgpu_vopd_rejection_table_t* out_rejections,
    bool* out_wait_plan_modified, loom_amdgpu_vopd_plan_t* out_plan) {
  if (out_rejections != NULL) {
    *out_rejections = (loom_amdgpu_vopd_rejection_table_t){0};
  }
  if (out_wait_plan_modified != NULL) {
    *out_wait_plan_modified = false;
  }
  *out_plan = (loom_amdgpu_vopd_plan_t){0};
  if (!loom_amdgpu_vopd_target_supports_base_vopd(&schedule->target)) {
    if (matrix_coexecution != NULL) {
      loom_amdgpu_vopd_plan_builder_t builder = {
          .schedule = schedule,
          .allocation = allocation,
          .processor_properties = processor_properties,
          .address_state = address_state,
          .wait_plan = wait_plan,
          .wait_packets = wait_packets,
          .call_states = call_states,
          .arena = arena,
          .transient_arena = transient_arena,
          .matrix_coexecution = matrix_coexecution,
      };
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_vopd_plan_unpaired_matrix_stream(&builder));
    }
    *out_plan = (loom_amdgpu_vopd_plan_t){
        .schedule = schedule,
        .allocation = allocation,
    };
    return iree_ok_status();
  }

  iree_host_size_t component_rule_lookup_count = 0;
  const uint8_t* component_rule_lookup =
      loom_amdgpu_vopd_component_lookup_for_descriptor_set(
          schedule->target.descriptor_set, &component_rule_lookup_count);
  IREE_ASSERT(component_rule_lookup != NULL);

  loom_amdgpu_vopd_plan_builder_t builder = {
      .schedule = schedule,
      .allocation = allocation,
      .processor_properties = processor_properties,
      .address_state = address_state,
      .wait_plan = wait_plan,
      .out_wait_plan_modified = out_wait_plan_modified,
      .wait_packets = wait_packets,
      .call_states = call_states,
      .arena = arena,
      .transient_arena = transient_arena,
      .matrix_coexecution = matrix_coexecution,
      .component_rule_lookup = component_rule_lookup,
      .component_rule_lookup_count = component_rule_lookup_count,
      .captures_rejections = out_rejections != NULL,
      .tracks_trans_result_windows =
          loom_amdgpu_processor_properties_have_scheduling(
              processor_properties,
              LOOM_AMDGPU_PROCESSOR_SCHEDULING_VALU_TRANS_USE_DEPCTR),
  };
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_allocate(&builder));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_build_pairs(&builder));
  IREE_RETURN_IF_ERROR(loom_amdgpu_vopd_plan_publish(&builder, out_plan));
  if (out_rejections != NULL) {
    *out_rejections = (loom_amdgpu_vopd_rejection_table_t){
        .values = builder.rejections,
        .count = builder.rejection_count,
    };
  }
  return iree_ok_status();
}
