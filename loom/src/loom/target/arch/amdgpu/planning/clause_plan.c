// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/clause_plan.h"

#include <string.h>

#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/packet.h"
#include "loom/target/arch/amdgpu/planning/descriptor_semantics.h"
#include "loom/target/arch/amdgpu/target_info.h"

typedef enum loom_amdgpu_clause_class_e {
  LOOM_AMDGPU_CLAUSE_CLASS_NONE = 0,
  LOOM_AMDGPU_CLAUSE_CLASS_VMEM_LOAD = 1,
  LOOM_AMDGPU_CLAUSE_CLASS_LDS_LOAD = 2,
  LOOM_AMDGPU_CLAUSE_CLASS_SMEM_LOAD = 3,
  LOOM_AMDGPU_CLAUSE_CLASS_VMEM_STORE = 4,
  LOOM_AMDGPU_CLAUSE_CLASS_LDS_STORE = 5,
} loom_amdgpu_clause_class_t;

typedef enum loom_amdgpu_clause_packet_flag_bits_e {
  LOOM_AMDGPU_CLAUSE_PACKET_FLAG_PRE_INSERTION = 1u << 0,
  LOOM_AMDGPU_CLAUSE_PACKET_FLAG_POST_INSERTION = 1u << 1,
} loom_amdgpu_clause_packet_flag_bits_t;
typedef uint8_t loom_amdgpu_clause_packet_flags_t;

static uint32_t loom_amdgpu_clause_packet_index(
    const loom_low_schedule_table_t* schedule, uint16_t block_index,
    uint32_t scheduled_ordinal) {
  IREE_ASSERT_LT(block_index, schedule->block_count);
  const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
  const uint32_t packet_index = block->scheduled_node_start + scheduled_ordinal;
  IREE_ASSERT_LT(packet_index, schedule->scheduled_node_count);
  return packet_index;
}

static bool loom_amdgpu_clause_descriptor_has_write_effect(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  for (uint8_t i = 0; i < layout->effect_count; ++i) {
    const loom_low_effect_t* effect =
        &descriptor_set->effects[layout->effect_start + i];
    if (effect->kind == LOOM_LOW_EFFECT_KIND_WRITE) {
      return true;
    }
  }
  return false;
}

static bool loom_amdgpu_clause_is_explicit_s_clause(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_packet_view_t* packet) {
  if (packet->descriptor == NULL) {
    return false;
  }
  const iree_string_view_t key =
      loom_low_descriptor_set_string(descriptor_set, loom_low_descriptor_key_string_ref(descriptor_set, packet->descriptor));
  return iree_string_view_equal(key, IREE_SV("amdgpu.s_clause"));
}

static loom_amdgpu_clause_class_t loom_amdgpu_clause_classify_packet(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_packet_view_t* packet) {
  if (packet->descriptor == NULL || packet->node->op == NULL) {
    return LOOM_AMDGPU_CLAUSE_CLASS_NONE;
  }
  if (loom_amdgpu_descriptor_instruction_count(descriptor_set,
                                               packet->descriptor) != 1) {
    return LOOM_AMDGPU_CLAUSE_CLASS_NONE;
  }
  const loom_low_descriptor_view_t* view =
      loom_low_descriptor_set_descriptor_view_at(descriptor_set,
                                                 packet->descriptor_ordinal);
  const loom_low_instruction_class_flags_t flags = view->instruction_class_flags;
  const loom_low_instruction_class_flags_t forbidden =
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_FLAT_MEMORY |
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_ATOMIC |
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_CACHE |
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_LDSDMA |
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_CONTROL |
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_EXECUTION_BARRIER |
      LOOM_LOW_INSTRUCTION_CLASS_FLAG_BRANCH;
  if (iree_any_bit_set(flags, forbidden)) {
    return LOOM_AMDGPU_CLAUSE_CLASS_NONE;
  }
  const bool has_write = loom_amdgpu_clause_descriptor_has_write_effect(
      descriptor_set, packet->descriptor);
  if (packet->node->op->result_count == 0) {
    if (iree_any_bit_set(flags, LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_STORE |
                                    LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_STORE)) {
      return LOOM_AMDGPU_CLAUSE_CLASS_VMEM_STORE;
    }
    if (has_write &&
        iree_any_bit_set(flags, LOOM_LOW_INSTRUCTION_CLASS_FLAG_LOCAL_MEMORY)) {
      return LOOM_AMDGPU_CLAUSE_CLASS_LDS_STORE;
    }
    return LOOM_AMDGPU_CLAUSE_CLASS_NONE;
  }
  if (has_write ||
      iree_any_bit_set(flags, LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_STORE |
                                  LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_STORE)) {
    return LOOM_AMDGPU_CLAUSE_CLASS_NONE;
  }
  if (iree_any_bit_set(flags, LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_LOAD |
                                  LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_LOAD)) {
    return LOOM_AMDGPU_CLAUSE_CLASS_VMEM_LOAD;
  }
  if (iree_any_bit_set(flags, LOOM_LOW_INSTRUCTION_CLASS_FLAG_LOCAL_MEMORY)) {
    return LOOM_AMDGPU_CLAUSE_CLASS_LDS_LOAD;
  }
  if (iree_any_bit_set(flags, LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_MEMORY)) {
    return LOOM_AMDGPU_CLAUSE_CLASS_SMEM_LOAD;
  }
  return LOOM_AMDGPU_CLAUSE_CLASS_NONE;
}

typedef struct loom_amdgpu_clause_reg_tracker_t {
  const loom_low_allocation_table_t* allocation;
  const uint32_t* bank_offsets;
  uint32_t reg_class_count;
  uint32_t total_registers;
  uint64_t* read_bits;
  uint64_t* write_bits;
  iree_host_size_t word_count;
} loom_amdgpu_clause_reg_tracker_t;

static void loom_amdgpu_clause_reg_tracker_clear(
    loom_amdgpu_clause_reg_tracker_t* tracker) {
  if (tracker->word_count != 0) {
    memset(tracker->read_bits, 0, tracker->word_count * sizeof(uint64_t));
    memset(tracker->write_bits, 0, tracker->word_count * sizeof(uint64_t));
  }
}

static bool loom_amdgpu_clause_assignment_overlaps(
    const loom_amdgpu_clause_reg_tracker_t* tracker, const uint64_t* bits,
    const loom_low_allocation_assignment_t* assignment) {
  if (assignment == NULL ||
      assignment->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      assignment->descriptor_reg_class_id >= tracker->reg_class_count) {
    return false;
  }
  const uint32_t base =
      tracker->bank_offsets[assignment->descriptor_reg_class_id] +
      assignment->location_base;
  for (uint32_t i = 0; i < assignment->location_count; ++i) {
    const uint32_t bit = base + i;
    if (bit < tracker->total_registers &&
        (bits[bit / 64] & (UINT64_C(1) << (bit % 64))) != 0) {
      return true;
    }
  }
  return false;
}

static void loom_amdgpu_clause_assignment_mark(
    const loom_amdgpu_clause_reg_tracker_t* tracker, uint64_t* bits,
    const loom_low_allocation_assignment_t* assignment) {
  if (assignment == NULL ||
      assignment->location_kind !=
          LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER ||
      assignment->descriptor_reg_class_id >= tracker->reg_class_count) {
    return;
  }
  const uint32_t base =
      tracker->bank_offsets[assignment->descriptor_reg_class_id] +
      assignment->location_base;
  for (uint32_t i = 0; i < assignment->location_count; ++i) {
    const uint32_t bit = base + i;
    if (bit < tracker->total_registers) {
      bits[bit / 64] |= UINT64_C(1) << (bit % 64);
    }
  }
}

// Returns true if adding |packet| to the active clause causes any RAW, WAW,
// or WAR physical-register overlap with earlier loads in the clause.
static bool loom_amdgpu_clause_packet_has_reg_hazard(
    const loom_amdgpu_clause_reg_tracker_t* tracker,
    const loom_low_packet_view_t* packet) {
  const loom_op_t* op = packet->node->op;
  if (op == NULL) {
    return true;
  }
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_packet_operand_assignment(tracker->allocation, packet, i);
    // RAW: current load reads a register written by an earlier load in clause.
    if (loom_amdgpu_clause_assignment_overlaps(tracker, tracker->write_bits,
                                               assignment)) {
      return true;
    }
  }
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_low_allocation_assignment_t* assignment =
        loom_low_packet_result_assignment(tracker->allocation, packet, i);
    // WAW or WAR: current load writes a register written or read earlier.
    if (loom_amdgpu_clause_assignment_overlaps(tracker, tracker->write_bits,
                                               assignment) ||
        loom_amdgpu_clause_assignment_overlaps(tracker, tracker->read_bits,
                                               assignment)) {
      return true;
    }
  }
  return false;
}

static void loom_amdgpu_clause_packet_record_regs(
    loom_amdgpu_clause_reg_tracker_t* tracker,
    const loom_low_packet_view_t* packet) {
  const loom_op_t* op = packet->node->op;
  if (op == NULL) {
    return;
  }
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    loom_amdgpu_clause_assignment_mark(
        tracker, tracker->read_bits,
        loom_low_packet_operand_assignment(tracker->allocation, packet, i));
  }
  for (uint16_t i = 0; i < op->result_count; ++i) {
    loom_amdgpu_clause_assignment_mark(
        tracker, tracker->write_bits,
        loom_low_packet_result_assignment(tracker->allocation, packet, i));
  }
}

iree_status_t loom_amdgpu_clause_plan_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_address_state_plan_t* address_state,
    const loom_amdgpu_wait_plan_t* wait_plan,
    const loom_amdgpu_wait_packet_plan_t* wait_packets,
    const loom_amdgpu_wait_state_plan_t* wait_states,
    iree_arena_allocator_t* arena, iree_arena_allocator_t* transient_arena,
    loom_amdgpu_clause_plan_t* out_plan) {
  *out_plan = (loom_amdgpu_clause_plan_t){
      .schedule = schedule,
  };
  if (schedule == NULL || schedule->scheduled_node_count == 0 ||
      schedule->target.descriptor_set == NULL) {
    return iree_ok_status();
  }
  const loom_amdgpu_descriptor_set_info_t* target_info =
      loom_amdgpu_target_info_descriptor_set_at(
          schedule->target.descriptor_set->descriptor_set_ordinal);
  if (target_info == NULL || target_info->sopp.clause == 0) {
    return iree_ok_status();
  }

  // Mark pre/post native insertions per scheduled packet index.
  loom_amdgpu_clause_packet_flags_t* packet_flags = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      transient_arena, schedule->scheduled_node_count, sizeof(*packet_flags),
      (void**)&packet_flags));
  memset(packet_flags, 0,
         schedule->scheduled_node_count * sizeof(*packet_flags));

  if (address_state != NULL) {
    for (iree_host_size_t i = 0; i < address_state->transition_count; ++i) {
      const loom_amdgpu_address_state_transition_t* tr =
          &address_state->transitions[i];
      const uint32_t idx = loom_amdgpu_clause_packet_index(
          schedule, tr->block_index, tr->scheduled_ordinal);
      packet_flags[idx] |= LOOM_AMDGPU_CLAUSE_PACKET_FLAG_PRE_INSERTION;
    }
  }
  if (wait_packets != NULL) {
    for (iree_host_size_t i = 0; i < wait_packets->packet_count; ++i) {
      const loom_amdgpu_wait_packet_t* wp = &wait_packets->packets[i];
      const uint32_t idx = loom_amdgpu_clause_packet_index(
          schedule, wp->block_index, wp->scheduled_ordinal);
      packet_flags[idx] |= LOOM_AMDGPU_CLAUSE_PACKET_FLAG_PRE_INSERTION;
    }
  }
  if (wait_states != NULL) {
    for (iree_host_size_t i = wait_states->entry_state_count;
         i < wait_states->state_count; ++i) {
      const loom_amdgpu_wait_state_t* ws = &wait_states->states[i];
      const uint32_t idx = loom_amdgpu_clause_packet_index(
          schedule, ws->block_index, ws->scheduled_ordinal);
      if (ws->instruction_offset == 0) {
        packet_flags[idx] |= LOOM_AMDGPU_CLAUSE_PACKET_FLAG_PRE_INSERTION;
      } else {
        packet_flags[idx] |= LOOM_AMDGPU_CLAUSE_PACKET_FLAG_POST_INSERTION;
      }
    }
  }

  // Build physical-register bitset tracker across all register classes.
  const uint32_t reg_class_count =
      (uint32_t)allocation->physical_extents.count;
  uint32_t* bank_offsets = NULL;
  if (reg_class_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        transient_arena, reg_class_count, sizeof(*bank_offsets),
        (void**)&bank_offsets));
  }
  uint32_t total_registers = 0;
  for (uint32_t i = 0; i < reg_class_count; ++i) {
    bank_offsets[i] = total_registers;
    total_registers +=
        iree_max(allocation->physical_extents.ends_by_reg_class[i],
                 allocation->physical_extents.fixed_ends_by_reg_class[i]);
  }
  const iree_host_size_t word_count =
      iree_host_size_ceil_div(total_registers, 64);
  uint64_t* read_bits = NULL;
  uint64_t* write_bits = NULL;
  if (word_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        transient_arena, word_count, sizeof(*read_bits), (void**)&read_bits));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        transient_arena, word_count, sizeof(*write_bits), (void**)&write_bits));
  }
  loom_amdgpu_clause_reg_tracker_t tracker = {
      .allocation = allocation,
      .bank_offsets = bank_offsets,
      .reg_class_count = reg_class_count,
      .total_registers = total_registers,
      .read_bits = read_bits,
      .write_bits = write_bits,
      .word_count = word_count,
  };

  // At most floor(N / 2) clauses can exist across N scheduled packets.
  const iree_host_size_t max_clauses = schedule->scheduled_node_count / 2;
  if (max_clauses == 0) {
    return iree_ok_status();
  }
  loom_amdgpu_clause_t* scratch_clauses = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      transient_arena, max_clauses, sizeof(*scratch_clauses),
      (void**)&scratch_clauses));
  iree_host_size_t clause_count = 0;

  const loom_low_descriptor_set_t* descriptor_set =
      schedule->target.descriptor_set;

  for (uint16_t block_index = 0; block_index < schedule->block_count;
       ++block_index) {
    const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
    loom_amdgpu_clause_class_t run_class = LOOM_AMDGPU_CLAUSE_CLASS_NONE;
    uint32_t run_first_ordinal = 0;
    uint32_t run_first_packet_index = 0;
    uint32_t run_last_packet_index = 0;
    uint32_t run_count = 0;
    bool run_last_has_post_insertion = false;
    bool suppress_after_explicit_clause = false;
    loom_amdgpu_clause_reg_tracker_clear(&tracker);

#define FLUSH_CLAUSE()                                                         do {                                                                           if (run_count >= 2) {                                                          IREE_ASSERT_LT(clause_count, max_clauses);                                   scratch_clauses[clause_count++] = (loom_amdgpu_clause_t){                        .block_index = block_index,                                                  .scheduled_ordinal = run_first_ordinal,                                      .first_packet_index = run_first_packet_index,                                .last_packet_index = run_last_packet_index,                                  .length_minus_one = (uint8_t)(run_count - 1u),                           };                                                                         }                                                                            run_class = LOOM_AMDGPU_CLAUSE_CLASS_NONE;                                   run_count = 0;                                                               run_last_has_post_insertion = false;                                         loom_amdgpu_clause_reg_tracker_clear(&tracker);                            } while (0)

    for (uint32_t ordinal = 0; ordinal < block->scheduled_node_count;
         ++ordinal) {
      const uint32_t packet_index = block->scheduled_node_start + ordinal;
      const loom_low_packet_view_t packet =
          loom_low_packet_at(schedule, packet_index);
      const loom_amdgpu_clause_packet_flags_t pflags =
          packet_flags[packet_index];

      // Skip zero-instruction packets that carry no native insertions.
      if ((loom_low_packet_is_compile_time_only(&packet) ||
           loom_amdgpu_wait_plan_elides_node(wait_plan, packet.node_index)) &&
          pflags == 0) {
        continue;
      }

      if (loom_amdgpu_clause_is_explicit_s_clause(descriptor_set, &packet)) {
        FLUSH_CLAUSE();
        suppress_after_explicit_clause = true;
        continue;
      }

      const loom_amdgpu_clause_class_t cls =
          (loom_low_packet_is_compile_time_only(&packet) ||
           loom_amdgpu_wait_plan_elides_node(wait_plan, packet.node_index))
              ? LOOM_AMDGPU_CLAUSE_CLASS_NONE
              : loom_amdgpu_clause_classify_packet(descriptor_set, &packet);

      if (cls == LOOM_AMDGPU_CLAUSE_CLASS_NONE) {
        FLUSH_CLAUSE();
        suppress_after_explicit_clause = false;
        continue;
      }

      if (suppress_after_explicit_clause) {
        if (iree_any_bit_set(pflags,
                             LOOM_AMDGPU_CLAUSE_PACKET_FLAG_PRE_INSERTION)) {
          suppress_after_explicit_clause = false;
        } else {
          continue;
        }
      }

      const uint32_t max_clause_len =
          (run_class == LOOM_AMDGPU_CLAUSE_CLASS_LDS_LOAD ||
           run_class == LOOM_AMDGPU_CLAUSE_CLASS_LDS_STORE)
              ? 8u
              : LOOM_AMDGPU_CLAUSE_MAX_INSTRUCTIONS;
      const bool can_extend =
          run_count > 0 && run_class == cls &&
          run_count < max_clause_len &&
          !run_last_has_post_insertion &&
          !iree_any_bit_set(pflags,
                            LOOM_AMDGPU_CLAUSE_PACKET_FLAG_PRE_INSERTION) &&
          !loom_amdgpu_clause_packet_has_reg_hazard(&tracker, &packet);

      if (can_extend) {
        loom_amdgpu_clause_packet_record_regs(&tracker, &packet);
        run_last_packet_index = packet_index;
        run_last_has_post_insertion = iree_any_bit_set(
            pflags, LOOM_AMDGPU_CLAUSE_PACKET_FLAG_POST_INSERTION);
        ++run_count;
      } else {
        FLUSH_CLAUSE();
        run_class = cls;
        run_first_ordinal = ordinal;
        run_first_packet_index = packet_index;
        run_last_packet_index = packet_index;
        run_count = 1;
        run_last_has_post_insertion = iree_any_bit_set(
            pflags, LOOM_AMDGPU_CLAUSE_PACKET_FLAG_POST_INSERTION);
        loom_amdgpu_clause_packet_record_regs(&tracker, &packet);
      }
    }
    FLUSH_CLAUSE();
#undef FLUSH_CLAUSE
  }

  if (clause_count != 0) {
    loom_amdgpu_clause_t* final_clauses = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, clause_count, sizeof(*final_clauses), (void**)&final_clauses));
    memcpy(final_clauses, scratch_clauses,
           clause_count * sizeof(*final_clauses));
    out_plan->clauses = final_clauses;
    out_plan->clause_count = clause_count;
  }
  return iree_ok_status();
}

bool loom_amdgpu_clause_plan_allows_island(
    const loom_amdgpu_clause_plan_t* plan, uint32_t packet_index,
    iree_host_size_t* span_cursor) {
  if (plan == NULL) {
    return true;
  }
  while (*span_cursor < plan->clause_count &&
         packet_index > plan->clauses[*span_cursor].last_packet_index) {
    ++*span_cursor;
  }
  return *span_cursor == plan->clause_count ||
         packet_index <= plan->clauses[*span_cursor].first_packet_index;
}
